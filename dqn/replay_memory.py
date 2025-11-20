import torch
from collections import deque
import random
import numpy as np

class ReplayMemory:
    def __init__(self,capacity=1000000, device="cpu"):
        self.capacity = capacity
        self.device = device

        self.frames = torch.zeros((capacity, 84, 84), dtype=torch.uint8, device=device)
        self.actions = torch.zeros((capacity,), dtype=torch.int, device=device)
        self.rewards = torch.zeros((capacity,), dtype=torch.float32, device=device)
        self.dones = torch.zeros((capacity,), dtype=torch.bool, device=device)
        self.episode_dones = torch.zeros((capacity,), dtype=torch.bool, device=device)

        self.previous_offsets = torch.tensor([1, 2, 3], device=self.device, dtype=torch.int)
        self.next_state_offsets = torch.tensor([-2,-1,0,1], device=self.device, dtype=torch.int)
        self.state_offsets = torch.tensor([-3,-2,-1,0], device=self.device,dtype=torch.int)
        # Circular buffer state
        self.write_pos = 0  # Current write position
        self.size = 0      # Number of valid entries (up to capacity)


    def __len__(self):
        return self.size


    def _insert_frame(self,frame: torch.Tensor) -> int:
        assert frame.shape == (84,84), f"Game frame not of right shape: got {frame.shape}, expected (84,84)"
        frame_idx = self.write_pos
        self.frames[self.write_pos] = frame
        self.write_pos = (self.write_pos + 1) % self.capacity
        if self.size < self.capacity:
            self.size +=1

        return frame_idx


    def _insert_transition(self, frame_idx, action, reward, done, episode_done):
        self.actions[frame_idx] = action
        self.rewards[frame_idx] = reward
        self.dones[frame_idx] = done
        self.episode_dones[frame_idx] = episode_done


    def push(self, frame_idx: int, action: int, reward: float, done: bool, episode_done: bool, next_frame: torch.Tensor):
        """
        Push a new transition into the replay memory.

        Args:
            frame: Current frame (84, 84) tensor
            action: Action taken
            reward: Reward received
            done: Whether the episode ended after this step
            episode_done: Whether the entire episode is done
            next_frame: Next frame (84, 84) tensor
        """

        self._insert_transition(frame_idx, action, reward, done, episode_done)
        next_frame_idx = self._insert_frame(next_frame)
        return next_frame_idx


    def sample(self, batch_size: int):

        start = 3
        end = self.size - 1
        valid_indices = torch.arange(start, end, device=self.device)
        previous_indices = valid_indices.unsqueeze(1) - self.previous_offsets
        done_mask = self.episode_dones[previous_indices].any(dim=1)
        valid_indices = valid_indices[~done_mask]

        # sampled_indices = valid_indices[torch.randperm(len(valid_indices))[:batch_size]]
        #randperm is inefficient for large tensors, we use torch.randint instead
        sampled_indices = valid_indices[torch.randint(0, len(valid_indices), (batch_size,), device=self.device)]


        state_indices = sampled_indices.unsqueeze(1) + self.state_offsets
        next_state_indices = sampled_indices.unsqueeze(1) + self.next_state_offsets

        states = self.frames[state_indices].float() / 255.0
        next_states = self.frames[next_state_indices].float() / 255.0
        actions = self.actions[sampled_indices]
        rewards = self.rewards[sampled_indices]
        dones = self.dones[sampled_indices]
        return states, actions, rewards, next_states, dones


    def can_sample(self, batch_size: int) -> bool:
        return self.size >= batch_size + 4  # +4 for frame stacking offsets

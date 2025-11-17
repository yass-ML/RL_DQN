import torch
from collections import deque
import random
import numpy as np

class ReplayMemory:
    def __init__(self,capacity=1000000, device="cpu"):
        self.capacity = capacity
        self.device = device

        self.frames = torch.zeros((capacity, 84, 84), dtype=torch.uint8, device=device)

        # Transition data (aligned with frames)
        self.actions = torch.zeros((capacity, ), dtype=torch.int, device=device) #action[i]: action taken to go from frame[i-1] to frame[i]
        self.rewards = torch.zeros((capacity, ), dtype=torch.float32, device=device) #reward[i]: reward received after taking action at frame[i-1]
        self.dones = torch.zeros((capacity, ), dtype=torch.bool, device=device) #done[i]: whether life ended at frame[i] (used for Bellman)
        self.episode_dones = torch.zeros((capacity, ), dtype=torch.bool, device=device) #episode_dones[i]: whether true episode ended at frame[i]

        # Circular buffer state
        self.write_pos = 0  # Current write position
        self.size = 0      # Number of valid entries (up to capacity)    




    def insert_frame(self,frame: torch.Tensor) -> int:
        assert frame.shape == (84,84), f"Game frame not of right shape: got {frame.shape}, expected (84,84)"
        frame_idx = self.write_pos
        self.frames[self.write_pos] = frame
        self.write_pos = (self.write_pos + 1) % self.capacity
        if self.size < self.capacity:
            self.size +=1

        return frame_idx
    

    def insert_transition(self, next_frame_idx, action, reward, done, episode_done):
        assert next_frame_idx < self.capacity, f"index {next_frame_idx} above capacity {self.capacity}"
        self.actions[next_frame_idx] = action
        self.rewards[next_frame_idx] = reward
        self.dones[next_frame_idx] = done
        # self.episode_dones[next_frame_idx] = episode_done
            
        
        

    def get_stacked_state(self, frame_indices: list, stack_size=4) -> torch.Tensor:
        """
        Get a stacked state from a list of frame indices, handling episode boundaries.
        
        Args:
            frame_indices: List of 4 frame indices [idx-3, idx-2, idx-1, idx]
            stack_size: Number of frames to stack (default 4)
        
        Returns:
            Stacked state tensor of shape (1, stack_size, 84, 84) as float32 [0, 1]
        """
        assert len(frame_indices) == stack_size, f"Expected {stack_size} indices, got {len(frame_indices)}"

        return self.frames[frame_indices].unsqueeze(0).float() / 255.0

        
        # # Check for episode boundaries in the list
        # # Find if any of the first 3 frames are terminal
        # num_to_pad = 0
        # for i in range(stack_size - 1):  # Don't check the last frame
        #     if self.episode_dones[frame_indices[i]]:  # True episode ended at this frame
        #         num_to_pad = i + 1  # Pad all frames up to and including this one
        #         break
        
        # # Get the valid frames (after episode boundary)
        # if num_to_pad > 0:
        #     valid_indices = frame_indices[num_to_pad:]  # Frames from current episode
        #     valid_frames = self.frames[valid_indices]  # Shape: (stack_size - num_to_pad, 1, 84, 84)
            
        #     # Create zero padding
        #     padding = torch.zeros((num_to_pad, 1, 84, 84), dtype=torch.uint8, device=self.device)
            
        #     # Concatenate: padding first, then valid frames
        #     stacked = torch.cat([padding, valid_frames], dim=0)  # Shape: (stack_size, 1, 84, 84)
        # else:
        #     # No padding needed, use all frames
        #     stacked = self.frames[frame_indices]  # Shape: (stack_size, 1, 84, 84)
        
        # # Reshape and convert to float32 [0, 1]
        # stacked = stacked.squeeze(1).unsqueeze(0)  # Shape: (1, stack_size, 84, 84)
        # stacked = stacked.float() / 255.0
        
        # return stacked

    def __len__(self) -> int:
        return self.size

    def sample(self, batch_size=32):
        """
        Sample batch from replay memory with proper frame stacking.
        
        Returns:
            states: (batch_size, 4, 84, 84) float32 [0, 1]
            actions: (batch_size, 1) int
            rewards: (batch_size, 1) float32
            dones: (batch_size, 1) bool
            next_states: (batch_size, 4, 84, 84) float32 [0, 1]
        """
        assert self.can_sample(batch_size)
     
        valid_start = 3
        valid_end = self.size - 1
        
        # Get all indices in valid range where episode_dones is False
        candidate_indices = torch.arange(valid_start, valid_end, device=self.device)
        non_terminal_mask = ~self.episode_dones[candidate_indices]
        #non_terminal_mask = ~self.dones[candidate_indices]
        non_terminal_indices = candidate_indices[non_terminal_mask]
        
        # Vectorized check: for each index, check if any of the 3 previous frames have episode_dones
        # Create indices for all 3 previous frames at once: (N, 3) where N = len(non_terminal_indices)
        offsets = torch.tensor([1, 2, 3], device=self.device)  # Check idx-1, idx-2, idx-3
        prev_indices = non_terminal_indices.unsqueeze(1) - offsets  # (N, 3)
        
        # Get episode_dones for all previous frames: (N, 3)
        #prev_episode_dones = self.episode_dones[prev_indices]
        prev_episode_dones = self.dones[prev_indices]
        
        # Valid if DONE of the 3 previous frames are episode terminals
        # Use .any(dim=1) to check if any of the 3 frames are True
        valid_mask = ~prev_episode_dones.any(dim=1)  # (N,)
        
        valid_indices = non_terminal_indices[valid_mask]
        
        # Sample batch_size indices
        sampled_positions = torch.randint(0, len(valid_indices), (batch_size,), device=self.device)
        sampled_indices = valid_indices[sampled_positions]
        
        # Gather states: frames at [idx-3, idx-2, idx-1, idx]
        state_indices = sampled_indices.unsqueeze(1) + torch.arange(-3, 1, device=self.device)  # (batch_size, 4)
        states = self.frames[state_indices].float() / 255.0  # (batch_size, 4, 84, 84)
        
        # Gather next_states: frames at [idx-2, idx-1, idx, idx+1]
        next_state_indices = sampled_indices.unsqueeze(1) + torch.arange(-2, 2, device=self.device)  # (batch_size, 4)
        next_states = self.frames[next_state_indices].float() / 255.0  # (batch_size, 4, 84, 84)
        
        # Gather transition data
        transition_indices = sampled_indices + 1
        actions = self.actions[transition_indices].unsqueeze(1)  # (batch_size, 1)
        rewards = self.rewards[transition_indices].unsqueeze(1)  # (batch_size, 1)
        dones = self.dones[transition_indices].unsqueeze(1)  # (batch_size, 1)
        
        return states, actions, rewards, dones, next_states

    

    def can_sample(self,batch_size, factor=5):
        return self.size >= batch_size * factor
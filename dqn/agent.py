from collections import deque
import torch
import torch.nn.functional as F

from dqn.model import DQN
from dqn.replay_memory import ReplayMemory
from dqn.environment import AtariWrapper as Atari

import random


from torch.optim import RMSprop
from tqdm import tqdm

MODEL_SAVE_PATH="models/"

class Agent:
    def __init__(self,
                 n_actions: int = 4,
                 hidden_size: int = 32*9*9,
                 start_eps: float = 1.0,
                 min_eps: float = 0.1,
                 gamma: float = 0.9,
                 nb_warmup: int = 50_000,
                 nb_annealing: int = 1_000_000,
                 memory_capacity: int = 1_000_000,
                 batch_size: int = 32,
                 learning_rate: float = 0.00025,
                 optimizer: torch.optim.Optimizer = RMSprop,
                 device: str = "cpu",
                 use_target_network: bool = False,
                 target_net_update_freq: int = 10_000,
                 ):

        self.policy_net = DQN(n_actions=n_actions, dense_hidden_size=hidden_size,device=device)
        self.policy_net = self.policy_net.to(device)
        self.device = device
        self.memory = ReplayMemory(capacity=memory_capacity, device=device)

        # Target network setup
        self.use_target_network = use_target_network
        self.target_net_update_freq = target_net_update_freq
        if self.use_target_network:
            self.target_net = DQN(n_actions=n_actions, dense_hidden_size=hidden_size, device=device)
            self.target_net = self.target_net.to(device)
            self.update_target_network()
            self.target_net.eval()
        else:
            self.target_net = None

        self.n_actions = n_actions
        self.nb_warmup = nb_warmup
        self.nb_annealing = nb_annealing
        self.batch_size = batch_size
        self.lr = learning_rate

        self.start_eps, self.eps, self.min_eps = start_eps, start_eps ,min_eps
        self.eps_decay = (min_eps - start_eps) / self.nb_annealing


        self.gamma = gamma
        self.optimizer = optimizer(self.policy_net.parameters(), lr = self.lr)


    def select_action(self, state: torch.Tensor) -> int:
        """
        Select an action using epsilon-greedy policy.

        Args:
            state: Current state tensor of shape (4, 84, 84)

        Returns:
            action: Selected action (int)
        """
        if random.random() < self.eps:
            return random.randint(0, self.n_actions - 1)
        else:
            self.policy_net.eval()
            with torch.no_grad():
                state = state.unsqueeze(0).float().to(self.device) / 255.0 # Add batch dimension
                q_values = self.policy_net(state)
            self.policy_net.train()
            return q_values.argmax(dim=1).item()

    def step(self):
        if not self.memory.can_sample(self.batch_size): #self.memory.size < self.nb_warmup:
            return 0, 0

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Use target network if enabled, otherwise use policy network
            if self.use_target_network and self.target_net is not None:
                next_q_values = self.target_net(next_states).max(1)[0]
            else:
                next_q_values = self.policy_net(next_states).max(1)[0]
            target_q_values = rewards + self.gamma * next_q_values * (~dones).float()

        loss = F.mse_loss(q_values, target_q_values)
        # loss = F.smooth_l1_loss(q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 10)
        self.optimizer.step()

        return loss.item(), q_values.mean().item()

    def update_target_network(self):
        """Copy weights from policy network to target network."""
        if self.target_net is not None:
            self.target_net.load_state_dict(self.policy_net.state_dict())


    def anneal_epsilon(self):
        if self.eps > self.min_eps:
            self.eps += self.eps_decay
            if self.eps < self.min_eps:
                self.eps = self.min_eps

    def save_model(self, path: str = MODEL_SAVE_PATH + "dqn_model.pth"):
        self.policy_net.save(save_path=path)

    def load_model(self, path: str = MODEL_SAVE_PATH + "dqn_model.pth"):
        self.policy_net.load(load_path=path)

    def reset_epsilon(self):
        self.eps = self.start_eps

    def play(self, env: Atari, num_episodes: int = 5, verbose: bool = False) -> float:
        eps = self.eps
        self.eps = 0.05
        self.policy_net.eval()
        total_reward = 0.0
        rewards = []
        with torch.no_grad():
            for episode in range(num_episodes):
                frame, info = env.reset()
                done = False
                episode_reward = 0.0
                frame_stack = deque(maxlen=4)
                frame_stack.append(frame)
                while len(frame_stack) < 4:
                    frame_stack.append(frame)

                while not done:
                    state = torch.stack(list(frame_stack), dim=0).to(self.device)
                    action = self.select_action(state)
                    next_frame, reward, done, info = env.step(action)
                    episode_reward += reward

                    frame_stack.append(next_frame)
                if verbose:
                    print(f"Episode {episode + 1}: Total Reward: {episode_reward}")
                total_reward += episode_reward
                rewards.append(episode_reward)
        self.eps = eps
        self.policy_net.train()
        avg_reward = total_reward / num_episodes
        return avg_reward, rewards

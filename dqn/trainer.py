from dqn.environment import AtariWrapper
from dqn.agent import Agent

from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from collections import deque
import torch
import numpy as np

class Trainer:
    def __init__(self, env: AtariWrapper,
                 agent: Agent,
                 training_steps: int = 10_000_000,
                 log_dir: str = "runs/experiment",
                 save_path: str = "models/"):
        self.env = env
        self.agent = agent
        self.training_steps = training_steps if training_steps > 0 else 10 * agent.nb_annealing
        self.writer = SummaryWriter(log_dir=log_dir)
        self.frame_stack = deque(maxlen=4)
        self.save_path = save_path

    def _get_state(self, frame: torch.Tensor) -> torch.Tensor:
        self.frame_stack.append(frame)
        while len(self.frame_stack) < 4:
            self.frame_stack.append(frame)

        state = torch.stack(list(self.frame_stack), dim=0)  # Shape: (4, 84, 84)
        return state

    def train(self):
        pbar = tqdm(total=self.training_steps)
        step = 0
        episode = 0
        best_avg_reward = -float("inf")
        while step < self.training_steps:
            frame, info = self.env.reset()
            self.frame_stack.clear()
            frame_idx = self.agent.memory._insert_frame(frame)
            episode_done = False
            episode_reward, episode_length = 0.0, 0
            episode_lives = info.get("lives", 5)
            episode += 1
            while not episode_done and step < self.training_steps:
                state = self._get_state(frame)
                action = self.agent.select_action(state)
                next_frame, reward, episode_done, info = self.env.step(action)
                episode_reward += reward

                done = episode_done
                if info["lives"] < episode_lives:
                    episode_lives = info["lives"]
                    done = True

                reward_clipped = np.sign(reward)
                next_frame_idx = self.agent.memory.push(frame_idx, action, reward_clipped, done, episode_done, next_frame)

                frame = next_frame
                frame_idx = next_frame_idx

                if self.agent.memory.can_sample(self.agent.batch_size):
                    loss, mean_q = self.agent.step()
                    self.agent.anneal_epsilon()

                    # Update target network at specified frequency
                    if self.agent.use_target_network and step % self.agent.target_net_update_freq == 0:
                        self.agent.update_target_network()

                    if loss is not None:
                        self.writer.add_scalar("Loss", loss, step)
                        self.writer.add_scalar("Mean_Q", mean_q, step)
                        #tqdm postfix
                        pbar.set_postfix({"Loss": f"{loss:.4f}", "Mean_Q": f"{mean_q:.4f}", "Epsilon": f"{self.agent.eps:.4f}"})

                step += 1
                episode_length += 1
                pbar.update(1)

            self.writer.add_scalar("Episode_Reward", episode_reward, episode)
            self.writer.add_scalar("Episode_Length", episode_length, episode)

            if episode % 10 == 0:
                self.agent.save_model(f"{self.save_path}/latest.pth")


            if episode % 100 == 0:
                num_episodes = 10
                avg_reward, _ = self.agent.play(self.env, num_episodes=num_episodes)
                #tqdm write
                pbar.write(f"Episode {episode}: Average Reward over {num_episodes} eval episodes: {avg_reward:.2f}, Best Average Reward: {best_avg_reward:.2f}")

                if avg_reward > best_avg_reward:
                    best_avg_reward = avg_reward
                    self.agent.save_model(f"{self.save_path}/best.pth")
                    pbar.write(f"New best model saved with average reward {best_avg_reward:.2f}")

                self.writer.add_scalar(f"Eval_Avg_Reward_{num_episodes}", avg_reward, episode)


        pbar.close()
        self.writer.close()

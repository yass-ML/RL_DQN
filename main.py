import ale_py
import torch
import gymnasium as gym

from datetime import datetime
from dqn.agent import Agent
from dqn.model import DQN
from dqn.environment import BreakoutWrapper
from dqn.train import Trainer

from gymnasium.wrappers import RecordVideo


gym.register_envs(ale_py)

device = "cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu"
game_id = "ALE/Breakout-v5"

print(f"Using device: {device}")

hyperparameters = {
    "learning_rate": 0.00025,
    "gamma": 0.95,
    "batch_size": 32,
    "memory_capacity": 1_000_000,
    "start_eps": 1.0,
    "min_eps": 0.1,
    "nb_warmup": 0,
    "nb_annealing": 1_000_000
}

experiment_name = f"Breakout_{datetime.now().strftime('%Y%m%d_%H%M%S')}_λ{hyperparameters['learning_rate']}_γ{hyperparameters['gamma']}_B{hyperparameters['batch_size']}"
log_dir = f"runs/{experiment_name}"
save_path = f"models/{experiment_name}"

if __name__ == "__main__":
    env = BreakoutWrapper(game=game_id, device=device)
    # env = RecordVideo(env, video_folder=f"videos/{experiment_name}", episode_trigger=lambda x: x % 50 == 0)

    agent = Agent(
        n_actions=env.action_space.n,
        learning_rate=hyperparameters["learning_rate"],
        gamma=hyperparameters["gamma"],
        batch_size=hyperparameters["batch_size"],
        memory_capacity=hyperparameters["memory_capacity"],
        start_eps=hyperparameters["start_eps"],
        min_eps=hyperparameters["min_eps"],
        nb_warmup=hyperparameters["nb_warmup"],
        nb_annealing=hyperparameters["nb_annealing"],
        device=device
    )

    trainer = Trainer(env=env, agent=agent, training_steps=10_000_000, log_dir=log_dir, save_path=save_path)
    trainer.train()

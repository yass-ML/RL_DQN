import ale_py
import torch
import gymnasium as gym
import argparse

from datetime import datetime
from dqn.agent import Agent
from dqn.model import DQN
from dqn.environment import AtariWrapper
from dqn.trainer import Trainer

def main():
    gym.register_envs(ale_py)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="Train a DQN agent on Breakout.")
    parser.add_argument("--device", type=str,default=device, help="Device to use (overrides automatic detection)")
    parser.add_argument("--game", default="ALE/Breakout-v5", help="Gym game id to train on")
    parser.add_argument("--lr", type=float, default=0.00025, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.95, help="Discount factor")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--memory_capacity", type=int, default=1_000_000, help="Replay memory capacity")
    parser.add_argument("--target_model", type=bool, default=False, help="Whether to use a target model")
    parser.add_argument("--elementwise_max", type=bool, default=False, help="Whether to use pointwise max of the most two recent frames at environment step")
    args = parser.parse_args()

    use_target_model = args.target_model
    elementwise_max = args.elementwise_max


    game_id = args.game
    device = args.device
    print(f"Using device: {device}")

    hyperparameters = {
        "learning_rate": args.lr,
        "gamma": args.gamma,
        "batch_size": args.batch_size,
        "memory_capacity": args.memory_capacity,
        "start_eps": 1.0,
        "min_eps": 0.1,
        "nb_warmup": 0,
        "nb_annealing": 1_000_000
    }

    experiment_name = f"target_Breakout_{datetime.now().strftime('%Y%m%d_%H%M%S')}_λ{hyperparameters['learning_rate']}_γ{hyperparameters['gamma']}_B{hyperparameters['batch_size']}"
    log_dir = f"runs/{experiment_name}"
    save_path = f"models/{experiment_name}"

    env = AtariWrapper(game=game_id,
                       device=device,
                       elemnentwise_max=elementwise_max)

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
        device=device,
        use_target_model=use_target_model
    )

    trainer = Trainer(env=env, agent=agent, training_steps=10_000_000, log_dir=log_dir, save_path=save_path)
    trainer.train()

if __name__ == "__main__":
    main()

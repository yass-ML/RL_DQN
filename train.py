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
    parser.add_argument("--use_target_network", action="store_true", help="Use a separate target network for computing target Q-values")
    parser.add_argument("--target_net_update_freq", type=int, default=10_000, help="Frequency (in steps) to update the target network")
    args = parser.parse_args()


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
        "nb_annealing": 1_000_000,
        "use_target_network": args.use_target_network,
        "target_net_update_freq": args.target_net_update_freq
    }

    experiment_name = f"Breakout_{datetime.now().strftime('%Y%m%d_%H%M%S')}_λ{hyperparameters['learning_rate']}_γ{hyperparameters['gamma']}_B{hyperparameters['batch_size']}"

    if hyperparameters['use_target_network']:
        experiment_name += "_target_net"
    log_dir = f"runs/{experiment_name}"
    save_path = f"models/{experiment_name}"

    env = AtariWrapper(game=game_id, device=device)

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
        use_target_network=hyperparameters["use_target_network"],
        target_net_update_freq=hyperparameters["target_net_update_freq"]
    )

    trainer = Trainer(env=env, agent=agent, training_steps=10_000_000, log_dir=log_dir, save_path=save_path)
    trainer.train()

if __name__ == "__main__":
    main()

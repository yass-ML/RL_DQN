import ale_py
import torch
import gymnasium as gym
import argparse

from dqn.agent import Agent
from dqn.environment import AtariWrapper


def get_device(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    return "cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser(description="Load a trained DQN model and play episodes.")
    parser.add_argument("--model", "-m", default="models/latest.pth", help="Path to the model file to load")
    parser.add_argument("--episodes", "-n", type=int, default=5, help="Number of episodes to play")
    parser.add_argument("--game", default="ALE/Breakout-v5", help="Gym game id to play")
    parser.add_argument("--device", default=None, help="Device to use (overrides automatic detection)")
    parser.add_argument("--render", default=None, type=str, help="Render the environment during play")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose output")
    args = parser.parse_args()

    device = get_device(args.device)
    torch.manual_seed(args.seed)
    verbose = args.verbose


    env = AtariWrapper(game=args.game, device=device, render_mode=args.render)

    agent = Agent(n_actions=env.action_space.n, device=device)

    print(f"Loading model from: {args.model}")
    agent.load_model(args.model)

    print(f"Playing {args.episodes} episodes on device={device}...")
    avg_reward = agent.play(env, num_episodes=args.episodes, verbose=verbose)

    print(f"Average reward over {args.episodes} episodes: {avg_reward}")

    try:
        env.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()

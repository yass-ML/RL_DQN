import ale_py
import torch
import gymnasium as gym
import argparse
import os
from datetime import datetime

from dqn.agent import Agent
from dqn.environment import AtariWrapper
from gymnasium.wrappers import RecordVideo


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
    parser.add_argument("--n_videos", type=int, default=0, help="Number of best episodes to record as videos")
    args = parser.parse_args()

    device = get_device(args.device)
    torch.manual_seed(args.seed)
    verbose = args.verbose

    video_folder = None
    if args.n_videos > 0:
        model_name = os.path.splitext(os.path.basename(args.model))[0]
        parent_folder = os.path.basename(os.path.dirname(args.model))
        video_folder = f"videos/{parent_folder}_{model_name}"
        render_mode = "rgb_array"
    else:
        render_mode = args.render

    base_env = gym.make(id=args.game, render_mode=render_mode, frameskip=1, repeat_action_probability=0.0)

    if args.n_videos > 0:
        base_env = RecordVideo(
            env=base_env,
            video_folder=video_folder,
            episode_trigger=lambda x: True,
            disable_logger=True,
            name_prefix="breakout",
            fps=60
        )

    env = AtariWrapper(game=base_env, device=device)

    agent = Agent(n_actions=env.action_space.n, device=device)

    print(f"Loading model from: {args.model}")
    agent.load_model(args.model)

    print(f"Playing {args.episodes} episodes on device={device}...")
    avg_reward, rewards = agent.play(env, num_episodes=args.episodes, verbose=verbose)

    print(f"Average reward over {args.episodes} episodes: {avg_reward}")

    try:
        env.close()
    except Exception:
        pass

    if args.n_videos > 0 and args.n_videos < args.episodes:
        top_indices = sorted(range(len(rewards)),
                             key=lambda i: rewards[i],
                             reverse=True)[:args.n_videos]
        top_indices_set = set(top_indices)

        print(f"Keeping {args.n_videos} best episodes (indices: {sorted(top_indices)})")

        # Get video files sorted by creation time (episode order)
        video_files = [f for f in os.listdir(video_folder) if f.endswith(".mp4")]
        video_files.sort(key=lambda f: os.path.getctime(os.path.join(video_folder, f)))

        for i, filename in enumerate(video_files):
            if i not in top_indices_set:
                filepath = os.path.join(video_folder, filename)
                os.remove(filepath)
                if verbose:
                    print(f"Deleted: {filename} (reward: {rewards[i]})")

        print(f"Videos saved to: {video_folder}/")


if __name__ == "__main__":
    main()

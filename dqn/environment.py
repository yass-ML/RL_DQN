import gymnasium as gym
import numpy as np
import torch
from collections import deque
import torch.nn.functional as F
import cv2

class AtariWrapper(gym.Wrapper):
    def __init__(self,game: str | gym.Env = "ALE/Breakout-v5",
                 render_mode: str | None = None,
                 frame_skip: int = 4,
                 device: str = "cpu",
                 crop_region: tuple | None = (18,102)):

        if isinstance(game, gym.Env):
            env = game
            env.frameskip = 1
            env.repeat_action_probability = 0.0
        else:
            env = gym.make(id=game, render_mode=render_mode, frameskip=1, repeat_action_probability=0.0)
        super().__init__(env)

        self.frame_skip = frame_skip
        self.device = device
        self.crop_region = crop_region


    def step(self,action):
        total_reward = 0.0
        for _ in range(self.frame_skip):
            obs, reward, terminated,truncated, info = self.env.step(action=action)
            total_reward+=reward

            if terminated or truncated:
                break

        observation = self._preprocess(np.array(obs))  # Shape: (84, 84) as uint8
        return observation, total_reward, terminated or truncated, info




    def _preprocess(self, frame):
        frame = cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(frame, (84, 110))
        if self.crop_region is not None:
            frame = frame[self.crop_region[0]: self.crop_region[1], :]
        else:
            frame = frame[-84:, :]

        return torch.tensor(frame, dtype=torch.uint8, device=self.device)




    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        # Preprocess and return SINGLE frame (no stacking here)
        obs = self._preprocess(obs)  # Shape: (84, 84) as uint8

        return obs, info

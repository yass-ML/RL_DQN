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
                 crop_region: tuple | None = (18,102),
                 elemnentwise_max: bool = False):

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
        self.elementwise_max = elemnentwise_max


    def step(self,action):
        total_reward = 0.0
        observations = deque(maxlen=2)
        for _ in range(self.frame_skip):
            obs, reward, terminated,truncated, info = self.env.step(action=action)
            total_reward+=reward
            observations.append(obs)

            if terminated or truncated:
                break

        if self.elementwise_max:
            # observations is a deque(maxlen=2). If we have two frames, take
            # elementwise max to reduce flicker; otherwise use the single frame.
            if len(observations) == 2:
                obs = np.maximum(observations[0], observations[1])
            else:
                obs = observations[0]
        observation = self._preprocess(np.array(obs))  # Shape: (84, 84) as uint8
        return observation, total_reward, terminated or truncated, info




    def _preprocess(self, frame):
        frame = cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(frame, (84, 110))
        frame = frame[self.crop_region[0]: self.crop_region[1], :]
        return torch.tensor(frame, dtype=torch.uint8, device=self.device)




    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        # Preprocess and return SINGLE frame (no stacking here)
        obs = self._preprocess(obs)  # Shape: (84, 84) as uint8

        return obs, info

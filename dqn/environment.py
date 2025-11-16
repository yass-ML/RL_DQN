import gymnasium as gym
import numpy as np
import torch
from collections import deque
import torch.nn.functional as F
import cv2

class BreakoutWrapper(gym.Wrapper):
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
        frame = frame[self.crop_region[0]: self.crop_region[1], :]
        return torch.tensor(frame, dtype=torch.uint8, device=self.device)
   
        # # Convert numpy array to torch tensor on device (H, W, C)
        # img = torch.from_numpy(obs).to(self.device, non_blocking=True)
        
        # # Convert to float for interpolation, then permute to (C, H, W)
        # img = img.float().permute(2, 0, 1)  # (3, 210, 160)
        
        # # Convert RGB to grayscale using ITU-R 601-2 luma transform (GPU-accelerated)
        # if img.shape[0] == 3:
        #     img = 0.299 * img[0:1] + 0.587 * img[1:2] + 0.114 * img[2:3]  # (1, 210, 160)
        
        # # Resize using bilinear interpolation (GPU-accelerated)
        # img = F.interpolate(img.unsqueeze(0), size=(110, 84), mode='bilinear', align_corners=False).squeeze(0)  # (1, 110, 84)
        
        # # Remove channel dimension
        # img = img.squeeze(0)  # (110, 84)
        
        # # Convert back to uint8 and crop into pre-allocated buffer
        # img = img.clamp(0, 255).to(torch.uint8)
        
        # if self.crop_region:
        #     lower_bound, upper_bound = self.crop_region
        #     self._output_buffer.copy_(img[lower_bound:upper_bound, :])
        # else:
        #     cropped = img.shape[0] - 84
        #     self._output_buffer.copy_(img[cropped:, :])
        
        # return self._output_buffer  # Shape: (84, 84) uint8



    

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        # Preprocess and return SINGLE frame (no stacking here)
        obs = self._preprocess(obs)  # Shape: (84, 84) as uint8

        return obs, info



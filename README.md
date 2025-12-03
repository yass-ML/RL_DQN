# DQN Implementation on Atari Breakout

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)

A strict reproduction of the Deep Q-Network (DQN) algorithm as originally proposed in the paper **"Playing Atari with Deep Reinforcement Learning"** (Mnih et al., 2013), applied to the Atari Breakout environment.

![Breakout Gameplay](breakout.gif)

## ⚠️ Strict Implementation Disclaimer

This project is a **vanilla implementation** of the original 2013 paper. It deliberately **excludes** modern improvements found in later works (such as the 2015 Nature paper) to serve as a faithful baseline for historical analysis.

**NOT Included:**
*   ❌ Target Networks (Mnih et al., 2015)
*   ❌ Double DQN (Van Hasselt et al., 2016)
*   ❌ Dueling DQN (Wang et al., 2015)
*   ❌ Prioritized Experience Replay (Schaul et al., 2015)

This implementation highlights the instability issues inherent in the original algorithm, particularly when using high discount factors without a fixed target network.

## 📖 Theoretical Background

The Deep Q-Network (DQN) combines Reinforcement Learning with Deep Neural Networks. The agent learns to play Atari games directly from raw pixel inputs.

### Architecture
The model uses a Convolutional Neural Network (CNN) that processes a stack of 4 preprocessed frames ($84 \times 84 \times 4$) and outputs Q-values for each possible action.

| Layer | Type | Configuration | Activation |
|-------|------|---------------|------------|
| 1 | Convolutional | 16 filters, $8 \times 8$, stride 4 | ReLU |
| 2 | Convolutional | 32 filters, $4 \times 4$, stride 2 | ReLU |
| 3 | Fully Connected | 256 units | ReLU |
| Output | Fully Connected | 4 units (Action Space) | Linear |

### Key Mechanisms
*   **Preprocessing:** Frames are converted to grayscale, resized to $84 \times 110$, and cropped to $84 \times 84$.
*   **Frame Skipping:** The agent operates every 4th frame to reduce computational cost.
*   **Replay Buffer:** Stores up to 1,000,000 transitions to break correlations between consecutive samples.
*   **$\epsilon$-Greedy Exploration:** $\epsilon$ anneals linearly from 1.0 to 0.1 over the first 1 million steps.

## 🛠️ Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yass-ML/RL_DQN.git
    cd RL_DQN
    ```

2.  **Install dependencies:**

    You can install the project using standard `pip` or the faster `uv` package manager.

    **Option A: Using pip**
    ```bash
    # Create virtual environment (optional but recommended)
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate

    # Install dependencies
    pip install .

    # Or for development (editable mode):
    # pip install -e .
    ```

    **Option B: Using uv (Recommended for speed)**
    ```bash
    # Install uv if needed
    pip install uv

    # Create venv and install dependencies
    uv venv
    source .venv/bin/activate
    uv pip install .
    ```

## 📂 Project Structure

*   `dqn/`: Source code for the DQN implementation (Agent, Model, Replay Memory, etc.).
*   `models/`: Directory where trained model checkpoints (`.pth` files) are saved.
*   `runs/`: TensorBoard logs for monitoring training progress.
*   `videos/`: Saved videos of the agent playing the game.
*   `analyses/`: Jupyter notebooks used for analyzing results.
*   `report/`: LaTeX project report.
*   `train.py`: Main script for training the DQN agent.
*   `test.py`: Script for evaluating trained models and recording videos.

## 🚀 Usage

### Training the Agent
To train the agent from scratch, use the `train.py` script.

```bash
python train.py --game ALE/Breakout-v5 --lr 0.00025 --gamma 0.95
```

**Arguments:**
*   `--game`: Gym environment ID (default: `ALE/Breakout-v5`)
*   `--lr`: Learning rate (default: `0.00025`)
*   `--gamma`: Discount factor (default: `0.95`)
*   `--batch_size`: Batch size (default: `32`)
*   `--memory_capacity`: Replay memory size (default: `1000000`)
*   `--device`: Device to use (`cuda`, `mps`, or `cpu`)

### Watching a Pre-trained Agent
To watch a trained agent play or record videos:

```bash
python test.py --model MODEL_PATH --render human
```

**Arguments:**
*   `--model`: Path to the `.pth` model file.
*   `--episodes`: Number of episodes to play.
*   `--render`: Render mode (`human` to watch, `rgb_array` for background).
*   `--n_videos`: Number of best episodes to save as video files (saved to `videos/`).

## 📊 Results

We compared the performance of the agent with two different discount factors ($\gamma$) over 1000 evaluation episodes.

| Metric | Run A ($\gamma = 0.95$) | Run B ($\gamma = 0.90$) |
|--------|-------------------------|-------------------------|
| **Average Score** | **164.15** | 142.32 |
| **Best Score** | **375** | 321 |

**Key Findings:**
*   **Higher $\gamma$ is better:** A discount factor of 0.95 outperformed 0.90, as Breakout requires long-term planning (clearing lower bricks to reach upper ones).
*   **Tunneling Strategy:** The agent trained with $\gamma=0.95$ successfully learned the "tunneling" strategy. It learned to dig a tunnel through the side of the wall of bricks to send the ball to the top, where it bounces rapidly between the wall and the bricks, accumulating a large number of points with minimal effort.
*   **Instability:** Without a target network, training with $\gamma=0.99$ diverged. Even with $\gamma=0.95$, the agent occasionally exhibited "catastrophic forgetting," where performance sharply declined after peaking.

## 📚 References

*   **Mnih, V., Kavukcuoglu, K., Silver, D., Graves, A., Antonoglou, I., Wierstra, D., & Riedmiller, M. (2013).** [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602). arXiv preprint arXiv:1312.5602.

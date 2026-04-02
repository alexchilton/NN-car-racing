# CarRacing DQN — Teaching AI to Race

A Deep Q-Network (DQN) agent with a CNN backbone that learns to play CarRacing-v2 from pixel input. Built for a 4-day AI/ML apprentice training course.

![Demo](video/race.gif)

## Quick Start

### Prerequisites (macOS / Apple Silicon)

```bash
# Install swig first — required for box2d compilation
brew install swig
```

### Setup

```bash
cd racing
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Train

```bash
python train.py
```

Training saves:
- Best model → `models/model_best.pth`
- Checkpoints every 100 episodes → `models/model_ep100.pth`, etc.
- Final model → `models/model_last.pth`
- TensorBoard logs → `logs/`

Monitor training with TensorBoard:
```bash
tensorboard --logdir=logs
```

### Watch the Agent Race

```bash
# Use best model (default)
python run.py

# Use a specific model
python run.py models/model_ep400.pth

# Use one of the original training runs
python run.py runs/model4.pth
```

### Evaluate

```bash
# Run 100 episodes (default)
python test.py

# Custom model and episode count
python test.py models/model_best.pth --episodes 50
```

Saves a reward histogram to `results/reward_histogram.png`.

## M4 Mac Notes

- Uses **MPS** (Metal Performance Shaders) automatically — no CUDA needed
- Falls back to CPU if MPS is unavailable
- Some PyTorch operations may fall back to CPU internally on MPS — this is normal
- Expected training time: **~2-3 hours for 600 episodes** on M4 Mac
- MPS gives roughly 3-5x speedup over CPU for this workload

## Project Structure

```
├── network.py          # CNN architecture (DQN class)
├── train.py            # Full DQN training loop
├── run.py              # Watch a trained agent play (rendered)
├── test.py             # Evaluate over N episodes + histogram
├── record.py           # Record video of agent playing
├── requirements.txt    # Python dependencies
├── models/             # Saved model checkpoints
├── logs/               # TensorBoard logs
├── results/            # Evaluation plots
├── runs/               # Pre-trained models from original experiments
└── video/              # Recorded videos
```

## Network Architecture

CNN processing 96x96 grayscale frames → 5 discrete actions:

```
Input (1, 96, 96)
  → Conv1: 6 filters, 4x4, stride 4, ReLU
  → Conv2: 24 filters, 4x4, stride 1, ReLU
  → MaxPool: 2x2
  → Flatten
  → FC1: 1000 neurons, ReLU
  → FC2: 256 neurons, ReLU
  → Output: 5 actions (do nothing, left, right, gas, brake)
```

## Action Space

| Index | Action      |
|-------|-------------|
| 0     | Do nothing  |
| 1     | Steer left  |
| 2     | Steer right |
| 3     | Gas         |
| 4     | Brake       |

## Reward Shaping

The default environment reward is sparse. We add:
- **+0.1** for choosing gas (action 3) — encourages forward movement
- **-0.05** for doing nothing (action 0) — discourages idling
- **-0.1** for braking (action 4) — discourages unnecessary braking

Random exploration is also biased: 50% chance of selecting gas during random actions.

## Training Runs (Original Experiments)

| Run | Episodes | Epsilon        | Reward Shaping           | Model File     |
|-----|----------|----------------|--------------------------|----------------|
| 1   | 600      | 1→0.01, 0.99   | Standard                 | runs/model.pth |
| 2   | 600      | 0.5→0.01, 0.995| +0.1 forward, 50% bias   | runs/model2.pth|
| 3   | 600      | 0.5→0.01, 0.995| +forward, -idle, -brake  | runs/model3.pth|
| 4   | ~5000    | 0.2→0.01, 0.997| Same as run 3            | runs/model4.pth|

Best results (Run 4, last model): **avg 723.7**, max 932.3

## Acknowledgments

- [DQN for Car Racing](https://towardsdatascience.com/applying-a-deep-q-network-for-openais-car-racing-game-a642daf58fc9) — CNN architecture reference
- [PyTorch RL Tutorial](https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html) — DQN implementation reference
- Original repo: [KianAnd19/NN-car-racing](https://github.com/KianAnd19/NN-car-racing)

## License

MIT License — see [LICENSE](LICENSE) for details.

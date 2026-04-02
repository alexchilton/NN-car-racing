import gymnasium as gym
import torch
import numpy as np
import cv2
import argparse
from network import DQN

# --- Device setup ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")


def preprocess_state(state):
    """Convert RGB (96,96,3) to grayscale tensor (1,96,96), normalized to [0,1]."""
    if isinstance(state, np.ndarray) and state.shape == (96, 96, 3):
        state = cv2.cvtColor(state, cv2.COLOR_RGB2GRAY)
        state = state / 255.0
        state = np.expand_dims(state, axis=0)
    elif not isinstance(state, torch.Tensor) or state.shape != (1, 96, 96):
        raise ValueError(f"Unexpected state shape: {state.shape}")

    if not isinstance(state, torch.Tensor):
        state = torch.FloatTensor(state)

    return state.to(device)


def select_action(model, state):
    with torch.no_grad():
        q_values = model(state.unsqueeze(0)).squeeze()
        return q_values.cpu().numpy().argmax()


def main():
    parser = argparse.ArgumentParser(description="Watch a trained DQN agent race")
    parser.add_argument("model_path", nargs="?", default="models/model_best.pth",
                        help="Path to saved model (default: models/model_best.pth)")
    parser.add_argument("--episodes", type=int, default=5,
                        help="Number of episodes to run (default: 5)")
    args = parser.parse_args()

    # Load model
    model = DQN().to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device, weights_only=True))
    model.eval()
    print(f"Loaded model: {args.model_path}")

    # Create environment with rendering
    env = gym.make("CarRacing-v3", render_mode="human", continuous=False)

    try:
        for ep in range(args.episodes):
            state, _ = env.reset()
            state = preprocess_state(state)
            total_reward = 0

            for step in range(1000):
                action = select_action(model, state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                state = preprocess_state(next_state)

                if terminated or truncated:
                    break

            print(f"Episode {ep + 1}/{args.episodes} | Reward: {total_reward:.1f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

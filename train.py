import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from network import DQN
from collections import deque
import random
import matplotlib
import matplotlib.pyplot as plt
import cv2
import os
from torch.utils.tensorboard import SummaryWriter

# --- Device setup (MPS for Apple Silicon, CUDA, or CPU) ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")

# Create directories
os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# Create the CarRacing environment
env = gym.make("CarRacing-v3", continuous=False)

# TensorBoard writer
writer = SummaryWriter("logs")


def preprocess_state(state):
    """Convert RGB (96,96,3) to grayscale tensor (1,96,96), normalized to [0,1]."""
    if isinstance(state, torch.Tensor):
        if state.shape == (1, 96, 96):
            return state
        state = state.cpu().numpy()

    if state.shape == (96, 96, 3):
        state = cv2.cvtColor(state, cv2.COLOR_RGB2GRAY)
        state = state / 255.0
        state = np.expand_dims(state, axis=0)
    elif state.shape != (1, 96, 96):
        raise ValueError(f"Unexpected state shape: {state.shape}")

    return torch.FloatTensor(state).to(device)


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        # Store as CPU tensors to save GPU memory
        state = preprocess_state(state).cpu()
        next_state = preprocess_state(next_state).cpu()
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


def shape_reward(reward, action):
    """Apply reward shaping to encourage forward movement."""
    if action == 3:      # Gas — encourage forward driving
        reward += 0.1
    elif action == 0:    # Do nothing — mild penalty
        reward -= 0.05
    elif action == 4:    # Brake — stronger penalty for unnecessary braking
        reward -= 0.1
    return reward


# --- Hyperparameters ---
learning_rate = 1e-4
gamma = 0.99
epsilon_start = 0.5
epsilon_end = 0.01
epsilon_decay = 0.995
#epochs = 600
epochs = 600
batch_size = 64
buffer_size = 10000
target_sync_steps = 1000  # Sync target network every N steps

# --- Initialize networks ---
q_network = DQN().to(device)
target_network = DQN().to(device)
target_network.load_state_dict(q_network.state_dict())
target_network.eval()

optimizer = optim.Adam(q_network.parameters(), lr=learning_rate)
replay_buffer = ReplayBuffer(buffer_size)

# --- Tracking ---
best_reward = float("-inf")
episode_rewards = []
epsilon = epsilon_start
global_step = 0

# Matplotlib live plot setup
is_ipython = "inline" in matplotlib.get_backend()
if is_ipython:
    from IPython import display
plt.ion()


def plot_rewards(show_result=False):
    plt.figure(1)
    rewards_t = torch.tensor(episode_rewards, dtype=torch.float)
    if show_result:
        plt.title("Result")
    else:
        plt.clf()
        plt.title("Training...")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.plot(rewards_t.numpy())
    if len(rewards_t) >= 100:
        means = rewards_t.unfold(0, 100, 1).mean(1).view(-1)
        means = torch.cat((torch.zeros(99), means))
        plt.plot(means.numpy())
    plt.pause(0.001)
    if is_ipython:
        if not show_result:
            display.display(plt.gcf())
            display.clear_output(wait=True)
        else:
            display.display(plt.gcf())


# --- Training loop ---
print(f"Starting training for {epochs} episodes...")
print(f"Hyperparameters: lr={learning_rate}, gamma={gamma}, eps={epsilon_start}→{epsilon_end}, "
      f"decay={epsilon_decay}, batch={batch_size}, buffer={buffer_size}")

for epoch in range(epochs):
    state = env.reset()[0]
    state = preprocess_state(state)
    done = False
    total_reward = 0

    while not done:
        # Epsilon-greedy action selection
        if np.random.random() < epsilon:
            # Random action with 50% bias towards gas (action 3)
            if random.random() > 0.5:
                action = 3
            else:
                action = env.action_space.sample()
        else:
            with torch.no_grad():
                q_values = q_network(state.unsqueeze(0)).squeeze()
                action = q_values.cpu().numpy().argmax()

        next_state, reward, done, truncated, _ = env.step(action)

        # Apply reward shaping
        shaped_reward = shape_reward(reward, action)
        total_reward += reward  # Track raw reward for reporting

        replay_buffer.push(state, action, shaped_reward, next_state, done)

        # Train on a batch if we have enough samples
        if len(replay_buffer) >= batch_size:
            batch = replay_buffer.sample(batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)

            states = torch.stack(states).to(device)
            actions = torch.LongTensor(np.array(actions)).to(device)
            rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
            next_states = torch.stack(next_states).to(device)
            dones = torch.FloatTensor(dones).unsqueeze(1).to(device)

            # Current Q-values: gather the Q-value for the action taken
            current_q = q_network(states).gather(1, actions.unsqueeze(1))

            # Target Q-values
            with torch.no_grad():
                next_q = target_network(next_states).max(1, keepdim=True)[0]
                target_q = rewards + (1 - dones) * gamma * next_q

            loss = nn.MSELoss()(current_q, target_q)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_network.parameters(), max_norm=1.0)
            optimizer.step()

            # Log loss to TensorBoard
            writer.add_scalar("Loss/train", loss.item(), global_step)

        state = preprocess_state(next_state)
        done = done or truncated
        global_step += 1

        # Sync target network
        if global_step % target_sync_steps == 0:
            target_network.load_state_dict(q_network.state_dict())

    # Episode complete
    episode_rewards.append(total_reward)
    epsilon = max(epsilon_end, epsilon * epsilon_decay)

    # TensorBoard logging
    writer.add_scalar("Reward/episode", total_reward, epoch)
    writer.add_scalar("Epsilon", epsilon, epoch)

    # Live plot
    plot_rewards()

    print(f"Episode {epoch + 1}/{epochs} | Reward: {total_reward:.1f} | "
          f"Epsilon: {epsilon:.4f} | Best: {best_reward:.1f}")

    # Save best model
    if total_reward > best_reward:
        best_reward = total_reward
        torch.save(q_network.state_dict(), "models/model_best.pth")

    # Save checkpoint every 100 episodes
    if (epoch + 1) % 100 == 0:
        torch.save(q_network.state_dict(), f"models/model_ep{epoch + 1}.pth")
        print(f"  → Checkpoint saved: models/model_ep{epoch + 1}.pth")

# Save final model
torch.save(q_network.state_dict(), "models/model_last.pth")
writer.close()
env.close()

# Final plot
plot_rewards(show_result=True)
plt.figure(2)
plt.title("Training Results")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.plot(episode_rewards)
plt.savefig("results/training_result.png")
plt.show()

print(f"\nTraining complete! Best reward: {best_reward:.1f}")
print(f"Models saved to ./models/")
print(f"TensorBoard logs: tensorboard --logdir=logs")

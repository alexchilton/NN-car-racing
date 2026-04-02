import gymnasium as gym
import pygame
import numpy as np  # Add this
from pygame.locals import *

env = gym.make("CarRacing-v3", render_mode="human", continuous=True)
obs, info = env.reset()

pygame.init()
clock = pygame.time.Clock()
print("Controls: [←/→] Steer | [↑] Gas | [↓] Brake | [ESC] Quit")
print("Tip: Don't hold gas + turn together - you'll spin out!")

running = True
while running:
    action = [0.0, 0.0, 0.0]  # [steer, gas, brake]

    for event in pygame.event.get():
        if event.type == QUIT or (event.type == KEYDOWN and event.key == K_ESCAPE):
            running = False

    keys = pygame.key.get_pressed()

    # Steering
    if keys[K_LEFT]:
        action[0] = -1.0
    elif keys[K_RIGHT]:
        action[0] = 1.0

    # Gas/Brake
    if keys[K_UP]:
        action[1] = 1.0
    elif keys[K_DOWN]:
        action[2] = 0.8

    # Convert list to numpy array - THIS WAS MISSING
    action = np.array(action, dtype=np.float32)

    obs, reward, done, truncated, info = env.step(action)

    if done or truncated:
        print("Crashed or finished!")
        obs, info = env.reset()

    clock.tick(30)

env.close()
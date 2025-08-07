import gymnasium as gym
from stable_baselines3 import DDPG
import time

model = DDPG.load("ddpg_humanoid_v5")
env = gym.make("Humanoid-v5", render_mode="human")
obs, info = env.reset()
for _ in range(10000):
    # action = env.action_space.sample()
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)
    print(f"Reward: {reward:.2f}")
    env.render()
    time.sleep(0.02)
    
    if done or truncated:
        obs, info = env.reset()
env.close()

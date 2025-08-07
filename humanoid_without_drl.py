import gymnasium as gym
env = gym.make("Humanoid-v5", render_mode="human")
obs, info = env.reset()
for _ in range(10000):
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    env.render()
    if done or truncated:
        obs, info = env.reset()
env.close()

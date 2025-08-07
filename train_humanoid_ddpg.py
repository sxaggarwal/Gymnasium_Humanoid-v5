import gymnasium as gym
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import matplotlib.pyplot as plt

# Callback to track rewards
class RewardCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rewards = []
        self.timesteps = []

    def _on_step(self) -> bool:
        if len(self.model.ep_info_buffer) > 0:
            self.rewards.append(self.model.ep_info_buffer[-1]["r"])
            self.timesteps.append(self.model.num_timesteps)
        return True

# Create environment
env = gym.make("Humanoid-v5")

# Set up action noise
n_actions = env.action_space.shape[0]
action_noise = NormalActionNoise(
    mean=np.zeros(n_actions),
    sigma=0.1 * np.ones(n_actions)
)

# Initialize DDPG model
ddpg_model = DDPG(
    "MlpPolicy",
    env,
    learning_rate=0.0003,
    learning_starts=10000,
    device='cuda',
    gradient_steps=1,
    batch_size=256,
    action_noise=action_noise,
    verbose=1,
)

# Callback for reward logging
ddpg_callback = RewardCallback()

# Train the model
print("Training DDPG...")
ddpg_model.learn(total_timesteps=200_000, callback=ddpg_callback)

# Save the model
ddpg_model.save("ddpg_humanoid_v5")

# Plot the reward curve
plt.figure(figsize=(10, 6))
plt.plot(ddpg_callback.timesteps, ddpg_callback.rewards, label='DDPG')
plt.xlabel('Timesteps')
plt.ylabel('Episode Reward')
plt.title('DDPG Performance on Humanoid-v5 (Standing Task)')
plt.legend()
plt.grid(True)
plt.savefig('ddpg_humanoid_rewards.png')
plt.show()

# Test the trained model
env = gym.make("Humanoid-v5", render_mode="human")
obs, _ = env.reset()
for _ in range(1000):
    action, _ = ddpg_model.predict(obs, deterministic=True)
    obs, _, done, truncated, _ = env.step(action)
    if done or truncated:
        obs, _ = env.reset()

env.close()

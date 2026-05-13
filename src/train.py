import gymnasium as gym
from stable_baselines3 import PPO
import os

def main():
    # 1. Define model and log directories
    models_dir = "logs/models"
    log_dir = "logs/tb_logs"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # 2. Create the environment
    # Note: No 'render_mode' here because we want training to be fast (no GUI)
    env = gym.make("CartPole-v1")

    # 3. Initialize the PPO agent
    # "MlpPolicy" stands for Multi-Layer Perceptron (a standard Neural Network)
    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=log_dir)

    # 4. Train the agent
    print("Training started... Please wait.")
    TIMESTEPS = 25000  # 25,000 steps is usually enough for CartPole
    model.learn(total_timesteps=TIMESTEPS, tb_log_name="PPO_CartPole")
    
    # 5. Save the trained model
    model_path = os.path.join(models_dir, "ppo_cartpole_model")
    model.save(model_path)
    print(f"Model successfully saved at: {model_path}.zip")

    # 6. Close the environment
    env.close()

if __name__ == "__main__":
    main()
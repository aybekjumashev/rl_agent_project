import gymnasium as gym
from stable_baselines3 import PPO

def main():
    # 1. Create the environment with GUI (render_mode="human")
    env = gym.make("CartPole-v1", render_mode="human")
    
    # 2. Load the trained model
    model_path = "logs/models/ppo_cartpole_model"
    print(f"Loading model from {model_path}...")
    model = PPO.load(model_path)
    
    episodes = 5
    for episode in range(1, episodes + 1):
        # Reset environment for a new episode
        state, info = env.reset()
        done = False
        truncated = False
        score = 0
        
        while not (done or truncated):
            # 3. Predict the best action using the trained model
            # deterministic=True ensures the agent uses its best learned strategy
            action, _states = model.predict(state, deterministic=True)
            
            # 4. Apply the predicted action
            state, reward, done, truncated, info = env.step(action)
            score += reward
            
            # Render the game window
            env.render()
            
        print(f"Episode: {episode} | Score: {score}")
        
    # 5. Close the environment
    env.close()

if __name__ == "__main__":
    main()
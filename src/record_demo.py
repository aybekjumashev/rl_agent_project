import gymnasium as gym
from stable_baselines3 import PPO
import imageio
import os

def main():
    # 1. Create the environment
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    
    # 2. Load the trained model
    model_path = "logs/models/ppo_cartpole_model"
    print(f"Loading model from {model_path}...")
    model = PPO.load(model_path)
    
    # 3. Prepare for recording
    frames = []
    
    state, info = env.reset()
    done = False
    truncated = False
    
    # Run one episode to collect frames
    while not (done or truncated):
        action, _states = model.predict(state, deterministic=True)
        state, reward, done, truncated, info = env.step(action)
        
        # Render the environment to an image array
        img = env.render()
        frames.append(img)
        
    env.close()
    
    # 4. Save the frames as a GIF
    os.makedirs("logs/demos", exist_ok=True)
    gif_path = "logs/demos/cartpole_demo.gif"
    
    print(f"Saving GIF to {gif_path}...")
    # Generate the GIF with 30 frames per second
    imageio.mimsave(gif_path, frames, fps=30)
    print("GIF saved successfully!")

if __name__ == "__main__":
    main()
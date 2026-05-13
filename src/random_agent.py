import gymnasium as gym

def main():
    # 1. Initialize the environment
    # render_mode="human" allows us to see the game window
    env = gym.make("CartPole-v1", render_mode="human")
    
    # 2. Reset the environment to get the initial state
    state, info = env.reset()
    
    episodes = 5
    for episode in range(1, episodes + 1):
        state, info = env.reset()
        done = False
        truncated = False
        score = 0
        
        while not (done or truncated):
            # 3. Take a random action from the action space (0 or 1)
            # 0: Push cart to the left, 1: Push cart to the right
            action = env.action_space.sample()
            
            # 4. Apply the action to the environment
            state, reward, done, truncated, info = env.step(action)
            score += reward
            
            # Render the environment
            env.render()
            
        print(f"Episode: {episode} | Score: {score}")
        
    # 5. Close the environment
    env.close()

if __name__ == "__main__":
    main()
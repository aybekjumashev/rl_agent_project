# Reinforcement Learning Agent: CartPole using PPO

## 📌 Project Overview
This project focuses on building, training, and evaluating a Reinforcement Learning (RL) agent to solve the classic `CartPole-v1` environment. The agent is trained from scratch using the **Proximal Policy Optimization (PPO)** algorithm, a state-of-the-art policy gradient method known for its stability and reliability.

![CartPole Demo](logs/demos/cartpole_demo.gif)

## 🎯 Learning Goals & Key Concepts
* **Fundamentals of RL:** Formulating the environment using States, Actions, and Rewards.
* **Algorithm Implementation:** Utilizing `Stable Baselines3` to implement the PPO algorithm.
* **Exploration vs. Exploitation:** Balancing the agent's learning process.
* **Experiment Logging & Tuning:** Tracking training progress (metrics like `ep_rew_mean` and `ep_len_mean`) using **TensorBoard**.

## 🛠️ Tech Stack
* **Language:** Python
* **Environment:** [Gymnasium](https://gymnasium.farama.org/) (OpenAI Gym successor)
* **RL Framework:** [Stable Baselines3](https://stable-baselines3.readthedocs.io/) (PyTorch backend)
* **Tracking & Visualization:** TensorBoard, Matplotlib, Imageio

## 📂 Project Structure
```text
rl_agent_project/
├── logs/
│   ├── demos/                  # Saved GIF animations of the trained agent
│   ├── models/                 # Saved PPO model checkpoints (.zip)
│   └── tb_logs/                # TensorBoard training logs
├── src/
│   ├── random_agent.py         # Baseline script testing random actions
│   ├── train.py                # Script to train the PPO agent
│   ├── evaluate.py             # Script to load and evaluate the model
│   └── record_demo.py          # Script to generate a GIF of the trained agent
├── README.md                   # Project documentation
└── requirements.txt            # Python dependencies
```

## 🚀 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <your-github-repo-url>
   cd rl_agent_project
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

## 🎮 Usage

### 1. Train the Agent
Train the PPO model for 25,000 timesteps. The model will be saved in `logs/models/`.
```bash
python src/train.py
```

### 2. Evaluate the Agent
Watch the trained agent balance the pole perfectly in a rendered GUI window.
```bash
python src/evaluate.py
```

### 3. Record a Demo (GIF)
Generate a GIF file of the agent's gameplay (saved in `logs/demos/`).
```bash
python src/record_demo.py
```

### 4. View Training Metrics
Track the reward progression and model loss using TensorBoard.
```bash
tensorboard --logdir logs/tb_logs
```
*Open `http://localhost:6006/` in your browser.*

## 📊 Results & Metrics
* **Baseline:** A random agent drops the pole almost immediately (Score: ~15-25).
* **Trained Agent:** After 25,000 timesteps, the PPO agent achieves the maximum possible score of **500.0** consistently across multiple evaluation episodes.
* The TensorBoard logs show a steady and stable increase in the cumulative reward, showcasing the effectiveness of the PPO algorithm's clipped surrogate objective.

import torch
import torch.optim as optim
import torch.nn as nn
import random
import numpy as np
from collections import deque
from obelix import OBELIX # Uses your uploaded environment file
from agent_huristic import QNetwork # Uses the class from agent.py

# Hyperparameters
BATCH_SIZE = 64
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.1
EPS_DECAY = 0.995
LR = 1e-3
MEMORY_SIZE = 10000

def train():
    env = OBELIX()
    input_dim = 18
    output_dim = 5
    
    online_net = QNetwork(input_dim, output_dim)
    target_net = QNetwork(input_dim, output_dim)
    target_net.load_state_dict(online_net.state_dict())
    
    optimizer = optim.Adam(online_net.parameters(), lr=LR)
    memory = deque(maxlen=MEMORY_SIZE)
    epsilon = EPS_START

    for episode in range(500): # Adjust episodes based on performance
        obs, _ = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            # Epsilon-greedy exploration
            if random.random() < epsilon:
                action_idx = random.randint(0, output_dim - 1)
            else:
                obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                action_idx = torch.argmax(online_net(obs_t)).item()

            action_str = ["L45", "L22", "FW", "R22", "R45"][action_idx]
            next_obs, reward, done, _, _ = env.step(action_str)
            
            # Custom Reward Shaping for "Finding" (per Project PDF)
            # Focus on attachment (bit 17) or finding bits (0-16)
            memory.append((obs, action_idx, reward, next_obs, done))
            obs = next_obs
            total_reward += reward

            # Training step
            if len(memory) > BATCH_SIZE:
                batch = random.sample(memory, BATCH_SIZE)
                states, actions, rewards, next_states, dones = zip(*batch)

                states = torch.tensor(np.array(states), dtype=torch.float32)
                actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
                rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
                next_states = torch.tensor(np.array(next_states), dtype=torch.float32)
                dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1)

                # DDQN Update logic
                current_q = online_net(states).gather(1, actions)
                next_actions = online_net(next_states).argmax(dim=1, keepdim=True)
                next_q = target_net(next_states).gather(1, next_actions).detach()
                
                expected_q = rewards + (GAMMA * next_q * (1 - dones))
                loss = nn.MSELoss()(current_q, expected_q)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        epsilon = max(EPS_END, epsilon * EPS_DECAY)
        if episode % 10 == 0:
            target_net.load_state_dict(online_net.state_dict())
            print(f"Episode {episode}, Reward: {total_reward}, Epsilon: {epsilon:.2f}")

    # Save the final weights
    torch.save(online_net.state_dict(), "weights.pth")
    print("Training complete. weights.pth saved.")

if __name__ == "__main__":
    train()
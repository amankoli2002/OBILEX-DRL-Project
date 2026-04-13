import numpy as np
import time
import os
import cv2
# Import your environment and your submission policy
from obelix import OBELIX 
from agent_PRE_D3QN import policy 

def run_hybrid_visualization():
    # 1. Initialize Environment 
    # scaling_factor=5 makes the agent "Big" as requested.
    # difficulty=2 activates the Blinking Box (Phase 2).
    # wall_obstacles=True tests your sequential unwedging logic.
    env = OBELIX(scaling_factor=5, difficulty=2, wall_obstacles=False)
    env.forward_step_unit = 10 
    
    # Use the generator required by the policy template
    rng = np.random.default_rng()
    
    obs = env.reset()
    total_reward = 0
    done = False
    steps = 0

    print("--- OBELIX Hybrid Policy Visualization ---")
    print("Layer 1: Hardcoded Unwedging (Reduces -200 penalties)")
    print("Layer 2: D3QN Policy (Learns optimal centering/pushing)")
    print("Layer 3: Hardcoded Search (Handles Zero-Observation states)")

    while not done:
        # 2. Call your Hybrid Policy
        # It internally decides whether to use the Neural Net or the Hardcoded Logic
        action_str = policy(obs, rng)
        
        # 3. Step the environment
        # render=True opens the visualization window
        obs, reward, done = env.step(action_str, render=True)
        
        total_reward += reward
        steps += 1

        # 4. On-Screen Feedback
        # Check if sensors are active to see which layer is in control
        obs_sum = np.sum(obs[0:17])
        is_stuck = bool(obs[17])
        
        mode = "SEARCH (Hardcoded)"
        if is_stuck:
            mode = "RECOVERY (Hardcoded)"
        elif obs_sum > 0:
            mode = "PURSUE (D3QN RL)"

        if steps % 5 == 0:
            print(f"Step: {steps} | Mode: {mode:20} | Action: {action_str:4} | Reward: {total_reward:.1f}")

        # Limit to 2000 steps per project guidelines
        if steps >= 2000:
            print("Max steps reached.")
            break

    print("\n--- Episode Finished ---")
    print(f"Final Score: {total_reward}")
    print(f"Total Steps: {steps}")
    
    # Keep the window open for a moment after finishing
    cv2.waitKey(2000)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_hybrid_visualization()
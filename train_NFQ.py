import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import time
from obelix import OBELIX

actions = ["L45", "L22", "FW", "R22", "R45"]
total_acts = len(actions)

check_stuck = 0
prev_act_idx = 0
current_goal_dir = None
timer_val = 0
HOLD_TIME = 5

def init_model(input_dim, output_dim, hidden_layers=[128, 128]):
    net_stack = []
    d_in = input_dim
    for h_size in hidden_layers:
        net_stack.append(nn.Linear(d_in, h_size))
        net_stack.append(nn.ReLU())
        d_in = h_size
    net_stack.append(nn.Linear(d_in, output_dim))
    return nn.Sequential(*net_stack)

def pick_move(brain, observation, epsilon):
    global current_goal_dir, timer_val

    obs_sum = np.sum(observation)

    if obs_sum > 0:
        if np.any(observation[12:16]):
            current_goal_dir = "R"
        elif np.any(observation[0:4]):
            current_goal_dir = "L"
        elif np.any(observation[4:12]):
            current_goal_dir = "F"
        timer_val = HOLD_TIME

    elif current_goal_dir is not None and timer_val > 0:
        timer_val -= 1
        if current_goal_dir == "R": return actions.index("R22")
        if current_goal_dir == "L": return actions.index("L22")
        if current_goal_dir == "F": return actions.index("FW")

    if obs_sum == 0:
        p_weights = [0.1, 0.15, 0.5, 0.15, 0.1]
        return np.random.choice(len(actions), p=p_weights)

    if random.random() < epsilon:
        return random.randint(0, total_acts - 1)

    with torch.no_grad():
        st_tensor = torch.FloatTensor(observation).unsqueeze(0)
        return brain(st_tensor).argmax().item()

def get_greedy(brain, observation):
    with torch.no_grad():
        st_t = torch.FloatTensor(observation).unsqueeze(0)
        return brain(st_t).argmax().item()

def adjust_eps(initial, target, current_ep, total_eps):
    decay = (target / initial) ** (1 / total_eps)
    return max(target, initial * (decay ** current_ep))

class MemoryBank:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data_list = []
        self.idx = 0
        self.score_tracker = 0
        self.eps_now = 0

    def push(self, transition):
        if len(self.data_list) < self.capacity:
            self.data_list.append(transition)
        else:
            self.data_list[self.idx] = transition
            self.idx = (self.idx + 1) % self.capacity

    def gather(self, world, start_st, strategy, step_limit, brain):
        global prev_act_idx, check_stuck
        curr_st = start_st
        self.score_tracker = 0

        for _ in range(step_limit):
            act_i = strategy(brain, curr_st, self.eps_now)
            next_st, rew, is_done = world.step(actions[act_i], render=False)

            check_stuck = (rew <= -200)
            prev_act_idx = act_i

            self.score_tracker += rew
            self.push((curr_st, act_i, rew, next_st, is_done))
            curr_st = next_st

            if is_done:
                break

    def get_batch(self):
        return self.data_list

    def unpack_data(self, samples):
        s_arr, a_arr, r_arr, s2_arr, d_arr = zip(*samples)
        return np.array(s_arr), np.array(a_arr), np.array(r_arr), np.array(s2_arr), np.array(d_arr)

class NfqTrainer:
    def __init__(self, my_env):
        self.env = my_env

        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

        self.q_net = init_model(18, total_acts)
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=0.0005)

        self.memory = MemoryBank(100000)
        self.gamma_val = 0.99
        self.train_epochs = 50
        self.total_episodes = 2000

    def update_brain(self, raw_samples):
        s, a, r, s2, d = self.memory.unpack_data(raw_samples)

        s_t = torch.FloatTensor(s)
        a_t = torch.LongTensor(a).unsqueeze(1)
        r_t = torch.FloatTensor(r)
        s2_t = torch.FloatTensor(s2)
        d_t = torch.FloatTensor(d)

        with torch.no_grad():
            next_best_q = self.q_net(s2_t).max(1)[0]
            y_target = r_t + self.gamma_val * next_best_q * (1 - d_t)

        for _ in range(self.train_epochs):
            q_values = self.q_net(s_t).gather(1, a_t).squeeze()
            sq_loss = torch.mean((y_target - q_values) ** 2)

            self.optimizer.zero_grad()
            sq_loss.backward()
            self.optimizer.step()

    def run_eval(self):
        running_total = 0
        for _ in range(1):
            s_obs = self.env.reset()
            finished = False
            while not finished:
                best_move = get_greedy(self.q_net, s_obs)
                s_obs, r_val, finished = self.env.step(actions[best_move], render = False)
                running_total += r_val
        return running_total

    def train(self):
        for e in range(self.total_episodes):
            t0 = time.time()
            start_obs = self.env.reset()

            self.memory.eps_now = adjust_eps(1.0, 0.05, e + 1, self.total_episodes)
            self.memory.gather(self.env, start_obs, pick_move, 2000, self.q_net)

            current_data = self.memory.get_batch()
            self.update_brain(current_data)

            training_rew = self.memory.score_tracker
            evaluation_rew = self.run_eval()

            t1 = time.time()

            print(f"ep: {e+1} | train: {round(training_rew,1)} | eval: {round(evaluation_rew,1)} | eps: {round(self.memory.eps_now,3)} | mem: {len(current_data)} | time: {round(t1-t0,2)}")


arena = OBELIX(scaling_factor=5, difficulty=3, wall_obstacles=True)
agent_bot = NfqTrainer(arena)
agent_bot.train()
torch.save(agent_bot.q_net.state_dict(), "weights4.pth")
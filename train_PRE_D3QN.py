import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
from obelix import OBELIX 

def store_params(m, f_name="weights.pth"):
    torch.save(m.state_dict(), f_name)
    print(f"saved to {f_name}")


class DuelNet(nn.Module):
    def __init__(self, in_sz=18, out_sz=5):
        super(DuelNet, self).__init__()
        
        self.base = nn.Sequential(
            nn.Linear(in_sz, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU()
        )
        
        self.v_head = nn.Linear(64, 1)
        self.a_head = nn.Linear(64, out_sz)

    def forward(self, x):
        h = self.base(x)
        v = self.v_head(h)
        a = self.a_head(h)
        
        out = v + (a - a.mean(dim=1, keepdim=True))
        return out


class PrioBuffer:
    def __init__(self, sz=10000, a=0.6):
        self.sz = sz
        self.a = a
        self.mem = deque(maxlen=sz)
        self.p_list = deque(maxlen=sz)

    def push(self, s, a, r, s2, d):
        best_p = max(self.p_list) if self.mem else 1.0
        self.mem.append((s, a, r, s2, d))
        self.p_list.append(best_p)

    def pull(self, b_sz, beta=0.4):
        if len(self.mem) < b_sz: return None
        
        ps = np.array(self.p_list)
        prob = ps ** self.a
        prob /= prob.sum()
        
        idx = np.random.choice(len(self.mem), b_sz, p=prob)
        data = [self.mem[i] for i in idx]
        
        w = (len(self.mem) * prob[idx]) ** (-beta)
        w /= w.max()
        
        return data, idx, torch.FloatTensor(w)

    def sync_p(self, idx, errs):
        for i, e in zip(idx, errs):
            self.p_list[i] = e + 1e-5


class Agent:
    def __init__(self):
        self.world = OBELIX(scaling_factor=5, difficulty=3, wall_obstacles=True)
        self.s_dim = 18
        self.a_dim = 5
        self.MOVES = ("L45", "L22", "FW", "R22", "R45")

        self.g = 0.95
        self.eps = 1.0
        self.eps_min = 0.01
        self.eps_dec = 0.0005
        self.batch = 32
        self.sync_gap = 10 

        self.storage = PrioBuffer(sz=10000)
        self.hw = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.q1 = DuelNet(self.s_dim, self.a_dim).to(self.hw)
        self.q2 = DuelNet(self.s_dim, self.a_dim).to(self.hw)
        self.q2.load_state_dict(self.q1.state_dict())
        self.opt = optim.RMSprop(self.q1.parameters(), lr=0.00025)

    def choose(self, s):
        if np.random.rand() <= self.eps:
            return random.randrange(self.a_dim)
        
        st_t = torch.FloatTensor(s).unsqueeze(0).to(self.hw)
        with torch.no_grad():
            return torch.argmax(self.q1(st_t)).item()

    def learn(self):
        res = self.storage.pull(self.batch)
        if not res: return
        
        samples, ids, weights = res
        weights = weights.to(self.hw)
        
        s, a, r, s2, d = zip(*samples)
        s = torch.FloatTensor(np.array(s)).to(self.hw)
        a = torch.LongTensor(a).unsqueeze(1).to(self.hw)
        r = torch.FloatTensor(r).unsqueeze(1).to(self.hw)
        s2 = torch.FloatTensor(np.array(s2)).to(self.hw)
        d = torch.FloatTensor(d).unsqueeze(1).to(self.hw)

        q_now = self.q1(s).gather(1, a)
        n_acts = self.q1(s2).argmax(dim=1, keepdim=True)
        q_next = self.q2(s2).gather(1, n_acts).detach()
        
        q_target = r + (self.g * q_next * (1 - d))
        
        diff = torch.abs(q_target - q_now).detach().cpu().numpy()
        loss = (weights * nn.MSELoss(reduction='none')(q_now, q_target)).mean()

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        
        self.storage.sync_p(ids, diff.flatten())

    def start(self, rounds=400):
        for run in range(rounds):
            curr_s = self.world.reset()
            total_r = 0
            done = False
            
            while not done:
                a_idx = self.choose(curr_s)
                m_str = self.MOVES[a_idx]
                
                next_s, rew, done = self.world.step(m_str, render=False)
                
                self.storage.push(curr_s, a_idx, rew, next_s, done)
                curr_s = next_s
                total_r += rew
                
                self.learn()

            if self.eps > self.eps_min:
                self.eps *= (1 - self.eps_dec)
            
            if run % self.sync_gap == 0:
                self.q2.load_state_dict(self.q1.state_dict())
            
            print(f"Ep: {run}/{rounds}, R: {total_r:.2f}, E: {self.eps:.2f}")
            
            if run % 50 == 0:
                torch.save(self.q1.state_dict(), "weights.pth")


worker = Agent()
worker.start()
store_params(worker.q1)
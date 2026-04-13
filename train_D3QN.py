import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import time
from obelix import OBELIX

acts = ["L45", "L22", "FW", "R22", "R45"]
n_act = len(acts)

BLIND = 10


class Search:
    def __init__(self):
        self.reset()

    def reset(self):
        self.q = []
        self.row = 0

    def fill(self):
        for _ in range(40):
            self.q.append("FW")
        for _ in range(4):
            self.q.append("L45")
        self.row += 1

    def next(self):
        if not self.q:
            self.fill()
        return self.q.pop(0)


def makeNet(inp, out):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = nn.Sequential(
                nn.Linear(inp, 128), nn.ReLU(),
                nn.Linear(128, 128), nn.ReLU()
            )
            self.v = nn.Sequential(
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, 1)
            )
            self.a = nn.Sequential(
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, out)
            )

        def forward(self, x):
            x = self.base(x)
            v = self.v(x)
            a = self.a(x)
            return v + a - a.mean(dim=1, keepdim=True)

    return Net


def add_obs(o, env):
    ang = np.deg2rad(env.facing_angle)
    return np.append(o, [np.sin(ang), np.cos(ang)]).astype(np.float32)


def reward_fix(obs, r):
    if obs[16] == 1:
        r += 2
    if any(obs[4:12]):
        r += 0.5
    if obs[17] == 1:
        r -= 5
    return r


def eps_act(net, obs, eps):
    if random.random() < eps:
        return random.randint(0, n_act - 1)
    with torch.no_grad():
        x = torch.FloatTensor(obs).unsqueeze(0)
        return net(x).argmax().item()


def greedy(net, obs):
    with torch.no_grad():
        x = torch.FloatTensor(obs).unsqueeze(0)
        return net(x).argmax().item()


def decay_eps(start, end, ep, max_ep):
    rate = (end / start) ** (1 / max_ep)
    return max(end, start * (rate ** ep))


def mode_fn(sensor, pursuing, blind):
    if sensor:
        return "P", True, 0
    elif pursuing and blind < BLIND:
        return "P", True, blind + 1
    else:
        return "S", False, 0


class Buffer:
    def __init__(self, size):
        self.size = size
        self.buf = []
        self.pos = 0

    def add(self, x):
        if len(self.buf) < self.size:
            self.buf.append(x)
        else:
            self.buf[self.pos] = x
            self.pos = (self.pos + 1) % self.size

    def sample(self, b):
        return random.sample(self.buf, b)

    def split(self, data):
        s, a, r, s2, d = zip(*data)
        return list(s), list(a), list(r), list(s2), list(d)

    def len(self):
        return len(self.buf)


class Agent:
    def __init__(self, env):
        self.env = env

        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

        self.net = makeNet(20, n_act)()
        self.tgt = makeNet(20, n_act)()

        self.opt = optim.Adam(self.net.parameters(), lr=0.0005)
        self.buf = Buffer(50000)

        self.gamma = 0.99
        self.batch = 256
        self.updateF = 50

        self.train_eps = 2000
        self.eval_eps = 1

    def update(self):
        self.tgt.load_state_dict(self.net.state_dict())

    def train_net(self, data):
        s, a, r, s2, d = self.buf.split(data)

        s = torch.FloatTensor(np.array(s))
        a = torch.LongTensor(a).unsqueeze(1)
        r = torch.FloatTensor(r)
        s2 = torch.FloatTensor(np.array(s2))
        d = torch.FloatTensor(d)

        with torch.no_grad():
            act2 = self.net(s2).argmax(1, keepdim=True)
            q2 = self.tgt(s2).gather(1, act2).squeeze(1)
            tgt = r + self.gamma * q2 * (1 - d)

        q = self.net(s).gather(1, a).squeeze(1)
        loss = ((tgt - q) ** 2).mean()

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

    def eval(self):
        tot = 0
        for _ in range(self.eval_eps):
            s = self.env.reset()
            s = add_obs(s, self.env)

            search = Search()
            pursuing = False
            blind = 0
            done = False

            while not done:
                sensor = bool(any(s[:17]))
                m, pursuing, blind = mode_fn(sensor, pursuing, blind)

                if m == "P":
                    a = greedy(self.net, s)
                else:
                    a = acts.index(search.next())

                s, r, done = self.env.step(acts[a], render=False)
                s = add_obs(s, self.env)
                tot += r

        return tot / self.eval_eps

    def train(self):
        self.update()

        for ep in range(self.train_eps):
            t1 = time.time()

            s = self.env.reset()
            s = add_obs(s, self.env)

            search = Search()
            pursuing = False
            blind = 0

            eps = decay_eps(1.0, 0.05, ep+1, self.train_eps)

            done = False
            steps = 0
            tot_r = 0

            while not done:
                sensor = bool(any(s[:17]))
                m, pursuing, blind = mode_fn(sensor, pursuing, blind)

                if m == "P":
                    a = eps_act(self.net, s, eps)
                else:
                    a = acts.index(search.next())

                s2, r, done = self.env.step(acts[a], render=False)
                s2 = add_obs(s2, self.env)

                if m == "P":
                    r2 = reward_fix(s, r)
                    self.buf.add((s, a, r2, s2, done))

                    if self.buf.len() >= self.batch:
                        data = self.buf.sample(self.batch)
                        self.train_net(data)

                if steps % self.updateF == 0:
                    self.update()

                s = s2
                steps += 1
                tot_r += r

            er = self.eval()
            t2 = time.time()

            print("ep:", ep+1,"train:", round(tot_r,1),"eval:", round(er,1),"eps:", round(eps,3),"buf:", self.buf.len(),"time:", round(t2-t1,2))


env = OBELIX(scaling_factor=1, difficulty=3, wall_obstacles=True)

agent = Agent(env)
agent.train()

torch.save(agent.net.state_dict(), "weights3.pth")

print("done, saved weights3.pth")
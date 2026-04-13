import csv
import os
import subprocess
import sys
import traceback
import tempfile
import stat
import shutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from obelix import OBELIX


OBS_DIM = 18
ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
ACT_DIM = len(ACTIONS)
HIDDEN_SIZE = 256

ROLLOUT_STEPS = 512
GAMMA = 0.99
GAE_LAMBDA = 0.95
N_EPOCHS = 4
MINIBATCH_SIZE = 64
LR = 1e-4
CLIP_EPS = 0.2
VALUE_COEF = 0.5
MAX_GRAD_NORM = 5.0

ENTROPY_COEF_START = 0.10
ENTROPY_COEF_MIN = 0.03
ENTROPY_DECAY_EP = 2000

REWARD_CLIP = 10.0

TOTAL_EPISODES = 2000
EVAL_EVERY_EP = 50
EVAL_RUNS = 10

TRAIN_ENV = dict(
    scaling_factor=5,
    arena_size=500,
    max_steps=2000,
    wall_obstacles=True,
    difficulty=3,
)

WEIGHTS_BEST = "weights5.pth"
WEIGHTS_LAST = "ppo_obelix_last.pth"
AGENT_FILE = "ppo_obelix_agent.py"
LOG_CSV = "training_log.csv"
PLOT_PNG = "training_curves.png"


def entropy_coef(ep):
    t = min(ep - 1, ENTROPY_DECAY_EP)
    cos = 0.5 * (1 + np.cos(np.pi * t / ENTROPY_DECAY_EP))
    val = ENTROPY_COEF_MIN + (ENTROPY_COEF_START - ENTROPY_COEF_MIN) * cos
    return max(val, ENTROPY_COEF_MIN)


def _any(obs, sl):
    return bool(np.any(obs[sl].astype(bool)))


def box_detected(obs):
    return _any(obs, slice(0, 17))


def is_stuck(obs):
    return bool(obs[17])


class RunningNormaliser:
    def __init__(self):
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def update(self, x):
        self.count += 1
        d = x - self.mean
        self.mean += d / self.count
        self.var += (d * (x - self.mean) - self.var) / self.count
        std = max(np.sqrt(self.var), 1e-6)
        return float(np.clip((x - self.mean) / std, -REWARD_CLIP, REWARD_CLIP))


class RandomSearchPolicy:
    def __init__(self):
        self.q = []

    def reset(self):
        self.q = []

    def act(self, obs, rng):
        if is_stuck(obs) and not self.q:
            self.q = ["L45", "FW", "FW"]

        if self.q:
            return self.q.pop(0)

        r = rng.random()
        if r < 0.8:
            return "FW"
        elif r < 0.9:
            return "L22"
        else:
            return "R22"


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(OBS_DIM, HIDDEN_SIZE), nn.Tanh(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE), nn.Tanh()
        )
        self.actor = nn.Linear(HIDDEN_SIZE, ACT_DIM)
        self.critic = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x):
        h = self.shared(x)
        logits = torch.clamp(self.actor(h), -20, 20)
        val = self.critic(h).squeeze(-1)
        return logits, val

    def get_action(self, obs):
        x = torch.FloatTensor(obs).unsqueeze(0)
        with torch.no_grad():
            logits, v = self(x)

        dist = Categorical(logits=logits)
        a = dist.sample()
        return a.item(), dist.log_prob(a).item(), v.item()

    def eval_batch(self, obs, act):
        logits, v = self(obs)
        dist = Categorical(logits=logits)
        return dist.log_prob(act), v, dist.entropy()

    def entropy(self, obs):
        with torch.no_grad():
            logits, _ = self(obs)
            return Categorical(logits=logits).entropy().mean().item()


class RolloutBuffer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.obs = []
        self.actions = []
        self.logp = []
        self.values = []
        self.rewards = []
        self.dones = []

    def add(self, o, a, lp, v, r, d):
        self.obs.append(o.copy())
        self.actions.append(a)
        self.logp.append(lp)
        self.values.append(v)
        self.rewards.append(r)
        self.dones.append(d)
        self.dones.append(d)

    def compute(self, last_v):
        T = len(self.rewards)
        adv = np.zeros(T, np.float32)
        vals = np.array(self.values + [last_v], np.float32)

        gae = 0
        for t in reversed(range(T)):
            delta = self.rewards[t] + GAMMA * vals[t+1] * (1-self.dones[t]) - vals[t]
            gae = delta + GAMMA * GAE_LAMBDA * (1-self.dones[t]) * gae
            adv[t] = gae

        return adv, adv + np.array(self.values)

    def tensors(self, adv, ret):
        return (
            torch.FloatTensor(self.obs),
            torch.LongTensor(self.actions),
            torch.FloatTensor(self.logp),
            torch.FloatTensor(adv),
            torch.FloatTensor(ret),
        )


def ppo_update(model, opt, buf, last_v, ent_coef):
    adv, ret = buf.compute(last_v)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    obs, act, old_lp, adv, ret = buf.tensors(adv, ret)

    for _ in range(N_EPOCHS):
        idx = np.random.permutation(len(obs))

        for i in range(0, len(obs), MINIBATCH_SIZE):
            mb = idx[i:i+MINIBATCH_SIZE]

            new_lp, v, ent = model.eval_batch(obs[mb], act[mb])

            ratio = torch.exp(new_lp - old_lp[mb])
            clip = torch.clamp(ratio, 1-CLIP_EPS, 1+CLIP_EPS)

            p_loss = -torch.min(ratio*adv[mb], clip*adv[mb]).mean()
            v_loss = F.mse_loss(v, ret[mb])

            loss = p_loss + VALUE_COEF*v_loss - ent_coef*ent.mean()

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()


def train():
    env = OBELIX(**TRAIN_ENV)
    model = ActorCritic()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    def safe_save(state, path):
        tmp = path + ".tmp"
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
            torch.save(state, tmp)
            with open(tmp, "rb") as f:
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except Exception as e:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except Exception:
                pass
            raise RuntimeError(f"Failed to save checkpoint to {path}: {e}") from e

    buf = RolloutBuffer()
    norm = RunningNormaliser()
    search = RandomSearchPolicy()
    rng = np.random.default_rng(0)

    rewards = []

    for ep in range(1, TOTAL_EPISODES+1):
        obs = env.reset()
        search.reset()

        done = False
        ep_r = 0
        ent_coef = entropy_coef(ep)

        ep_obs = []

        while not done:
            if box_detected(obs):
                a, lp, v = model.get_action(obs)
                act = ACTIONS[a]
                ep_obs.append(obs.copy())
            else:
                act = search.act(obs, rng)
                a = ACTIONS.index(act)
                lp = v = None

            nxt, r, done = env.step(act, render = False)
            r = norm.update(r)

            ep_r += r

            if lp is not None:
                buf.add(obs, a, lp, v, r, done)

            obs = nxt

            if len(buf.rewards) >= ROLLOUT_STEPS:
                _, lv = model(torch.FloatTensor(obs).unsqueeze(0))
                ppo_update(model, opt, buf, lv.item(), ent_coef)
                buf.reset()

        if len(buf.rewards):
            ppo_update(model, opt, buf, 0, ent_coef)
            buf.reset()

        rewards.append(ep_r)

        mean = np.mean(rewards[-100:])
        ent = None

        if ep_obs:
            batch = torch.FloatTensor(ep_obs[:256])
            ent = model.entropy(batch)

        print(f"ep {ep} | r={ep_r:.1f} | mean={mean:.1f} | H={ent} | coef={ent_coef:.3f}")

        try:
            safe_save(model.state_dict(), WEIGHTS_LAST)
        except Exception as e:
            print(f"[save error] {e}", flush=True)
            print("Check disk space (df -h) and write permissions.", flush=True)


train()
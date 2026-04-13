"""
A3C — Asynchronous Advantage Actor-Critic
CS780 Pseudocode Implementation  ·  Hopper-v4
==============================================

Matches the class/method structure from the lecture slides exactly:
  class A3C                          (slide 35)
  class SharedAdam                   (slide 35)
  def __init__                       (slide 37)
  def runA3C / trainAgent            (slide 37–39)
  def job (worker loop)              (slide 39)
  def trainPolicyAndValueNetworks    (slide 41)
  def evaluateAgent                  (slide 41)

Hopper-v4 specifics
────────────────────
  State  : 11-dim  [torso height, angle, joint angles × 3, velocities × 6]
  Action : 3-dim continuous ∈ [−1, 1]  (thigh, leg, foot joint torques)
  Reward : forward_velocity + 1.0 (alive bonus) − 1e-3 * ||action||²
  Done   : torso height < 0.7  OR  |torso angle| > 0.2 rad
  Target : rolling mean reward ≥ 3000 (considered solved)
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
from torch.distributions import Normal
import time
import random
from itertools import count
from collections import deque


# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS  — Hopper-v4 tuned values
# ═══════════════════════════════════════════════════════════════════════════════

ENV_NAME          = 'Hopper-v4'
STATE_DIM         = 11          # Hopper observation space
ACTION_DIM        = 3           # Hopper action space (3 continuous joint torques)
HIDDEN_DIMS       = [256, 256]  # hidden layer sizes for both networks
ACTION_BOUND      = 1.0         # Hopper actions clipped to [−1, 1]

GAMMA             = 0.99        # discount factor
BETA              = 0.01        # entropy regularisation coefficient
N_STEPS           = 20          # n-step return horizon (t_max in A3C paper)

POLICY_LR         = 1e-4        # actor learning rate
VALUE_LR          = 1e-4        # critic learning rate

MAX_GRAD_NORM_POLICY = 40.0     # gradient clip for policy network
MAX_GRAD_NORM_VALUE  = 40.0     # gradient clip for value network

N_WORKERS         = min(mp.cpu_count(), 8)
MAX_TRAIN_EPISODES = 10000      # total episodes across all workers
MAX_EVAL_EPISODES  = 10         # episodes per evaluation call

SEED              = 42


# ═══════════════════════════════════════════════════════════════════════════════
# POLICY NETWORK  — Gaussian actor for continuous Hopper actions
# ═══════════════════════════════════════════════════════════════════════════════

class PolicyNetwork(nn.Module):
    """
    Maps state s → Gaussian distribution N(μ(s), σ) over 3 joint torques.

    Hopper-specific choices:
      • Tanh activation — Hopper states are normalised; Tanh avoids ReLU
        dead-neuron issues at initialisation
      • Tanh on mean head — squashes output to (−1, 1) matching action bounds
      • log_std as learnable parameter (not state-dependent) — sufficient for
        Hopper's relatively smooth reward landscape
      • LayerNorm — stable across async workers (BatchNorm breaks with async)
    """

    def __init__(self, inDim, outDim, hiddenDims, activations):
        super().__init__()

        layers = []
        prev = inDim
        for h in hiddenDims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), activations()]
            prev = h

        self.net       = nn.Sequential(*layers)
        self.mean_head = nn.Sequential(nn.Linear(prev, outDim), nn.Tanh())
        # log_std: start at log(0.5) ≈ −0.69  →  σ ≈ 0.5 (moderate exploration)
        self.log_std   = nn.Parameter(torch.full((outDim,), -0.69))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.mean_head[0].weight, gain=0.01)

    def forward(self, s):
        """Returns Normal distribution π(·|s)."""
        features = self.net(s)
        mean     = self.mean_head(features)                  # ∈ (−1, 1)
        std      = self.log_std.exp().clamp(min=1e-3, max=1.0)
        return Normal(mean, std)

    def selectAction(self, s):
        """
        Sample action from π(·|s).
        Returns (action_np, log_prob_tensor, entropy_tensor)
        """
        s_t      = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
        dist     = self.forward(s_t)
        action   = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy  = dist.entropy().sum(dim=-1)
        action_np = action.squeeze(0).detach().numpy()
        action_np = np.clip(action_np, -ACTION_BOUND, ACTION_BOUND)
        return action_np, log_prob.squeeze(0), entropy.squeeze(0)

    def selectGreedyAction(self, s):
        """Use mean of Gaussian (deterministic) for evaluation."""
        s_t = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            dist = self.forward(s_t)
        return dist.mean.squeeze(0).numpy().clip(-ACTION_BOUND, ACTION_BOUND)


# ═══════════════════════════════════════════════════════════════════════════════
# VALUE NETWORK  — critic V(s) for advantage estimation
# ═══════════════════════════════════════════════════════════════════════════════

class ValueNetwork(nn.Module):
    """
    Maps state s → scalar V(s).
    Separate from policy — matching lecture pseudocode which has
    shared_PNetwork and shared_VNetwork as two distinct objects.

    outDim is always 1 (scalar value); kept as parameter to match
    the pseudocode signature: ValueNetwork(inDim, outDim=1, hiddenDims, activations)
    """

    def __init__(self, inDim, outDim, hiddenDims, activations):
        super().__init__()

        layers = []
        prev = inDim
        for h in hiddenDims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), activations()]
            prev = h
        layers.append(nn.Linear(prev, outDim))

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(self, s):
        """Returns V(s) as shape [batch] tensor."""
        return self.net(s).squeeze(-1)


# ═══════════════════════════════════════════════════════════════════════════════
# SHARED ADAM  — Adam with moment buffers in shared memory  (slide 35)
# ═══════════════════════════════════════════════════════════════════════════════

class SharedAdam(optim.Adam):
    """
    Extends torch.optim.Adam so that exp_avg, exp_avg_sq, and step
    tensors all live in shared memory. Required for correct async
    momentum accumulation across worker processes.

    Matches the pseudocode's SharedAdam.step() which reads shared_step
    into state['steps'] before calling super().step(closure).
    """

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=0, amsgrad=False):
        super().__init__(params, lr=lr, betas=betas,
                         eps=eps, weight_decay=weight_decay, amsgrad=amsgrad)

        # Move all Adam state tensors into shared memory
        for grp in self.param_groups:
            for param in grp['params']:
                state = self.state[param]
                state['step']           = 0
                state['shared_step']    = torch.zeros(1).share_memory_()
                state['exp_avg']        = torch.zeros_like(param.data).share_memory_()
                state['exp_avg_sq']     = torch.zeros_like(param.data).share_memory_()
                if weight_decay:
                    state['weight_decay'] = torch.zeros_like(param.data).share_memory_()
                if amsgrad:
                    state['max_exp_avg_sq'] = torch.zeros_like(param.data).share_memory_()

    def step(self, closure=None):
        # Sync local step counter from shared memory before optimiser step
        for grp in self.param_groups:
            for param in grp['params']:
                if param.grad is None:
                    continue
                self.state[param]['steps'] = self.state[param]['shared_step'].item()
                self.state[param]['shared_step'] += 1
        super().step(closure)


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER: n-step returns  (matching getStepWiseReturnsAndDiscounts from REINFORCE)
# ═══════════════════════════════════════════════════════════════════════════════

def getStepWiseReturnsAndDiscounts(gamma, rewards):
    """
    Compute discounted returns backwards through the collected rollout.
    The last element of rewards is the bootstrap value V(s_T) or 0.0
    if the episode terminated — appended by job() before calling this.

    Returns
    ───────
    returns : torch.Tensor  shape [T]
    gammas  : torch.Tensor  shape [T]   γ^0, γ^1, … γ^{T-1}
    """
    returns = []
    G = 0.0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)

    gammas = torch.tensor(
        [gamma ** i for i in range(len(rewards))],
        dtype=torch.float32
    )
    returns = torch.tensor(returns, dtype=torch.float32)
    return returns, gammas


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN CLASS — A3C   (slide 35)
# ═══════════════════════════════════════════════════════════════════════════════

class A3C:
    """
    Matches lecture class structure exactly:
      __init__                        — slide 37
      runA3C()                        — slide 37
      trainAgent()                    — slide 39
      job(worker_id)                  — slide 39
      trainPolicyAndValueNetworks()   — slide 41
      evaluateAgent()                 — slide 41
      performBookKeeping()
    """

    def __init__(
        self,
        env,
        gamma,
        beta,
        nSteps,
        inDim,
        outDim,
        hiddenDims,
        activations,
        policyOptimizer,
        policyOptimizerLR,
        valueOptimizer,
        valueOptimizerLR,
        N_WORKERS,
        MAX_TRAIN_EPISODES,
        MAX_EVAL_EPISODES,
    ):
        # ── Seed everything ───────────────────────────────────────────
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)

        self.env               = env
        self.gamma             = gamma
        self.beta              = beta
        self.nSteps            = nSteps
        self.inDim             = inDim
        self.outDim            = outDim
        self.hiddenDims        = hiddenDims
        self.activations       = activations
        self.N_WORKERS         = N_WORKERS
        self.MAX_TRAIN_EPISODES = MAX_TRAIN_EPISODES
        self.MAX_EVAL_EPISODES  = MAX_EVAL_EPISODES

        # ── Shared networks in shared memory  (slide 37) ─────────────
        self.shared_PNetwork = PolicyNetwork(
            inDim, outDim, hiddenDims, activations
        ).share_memory_()

        self.shared_VNetwork = ValueNetwork(
            inDim, 1, hiddenDims, activations
        ).share_memory_()

        # ── Shared optimisers  (slide 37) ─────────────────────────────
        pOptimFn = lambda n, lr: policyOptimizer(n.parameters(), lr=lr)
        vOptimFn = lambda n, lr: valueOptimizer(n.parameters(), lr=lr)

        self.shared_POptimizer = pOptimFn(self.shared_PNetwork, policyOptimizerLR)
        self.shared_VOptimizer = vOptimFn(self.shared_VNetwork, valueOptimizerLR)

        # ── Book-keeping storage ──────────────────────────────────────
        self.initBookKeeping()

    # ──────────────────────────────────────────────────────────────────
    # Book-keeping
    # ──────────────────────────────────────────────────────────────────

    def initBookKeeping(self):
        self.tmar  = []   # training mean accumulated reward per episode
        self.emar  = []   # eval mean reward
        self.ts    = []   # total steps
        self.tt    = []   # training time per update
        self.wct   = []   # wall-clock time

    def performBookKeeping(self, train=True, **kwargs):
        if train:
            worker_id  = kwargs.get('id', 0)
            ep_reward  = kwargs.get('ep_reward', 0.0)
            steps      = kwargs.get('steps', 0)
            train_time = kwargs.get('train_time', 0.0)
            self.tmar.append(ep_reward)
            self.ts.append(steps)
            self.tt.append(train_time)
        else:
            eval_reward = kwargs.get('eval_reward', 0.0)
            wct         = kwargs.get('wct', 0.0)
            self.emar.append(eval_reward)
            self.wct.append(wct)

    # ──────────────────────────────────────────────────────────────────
    # runA3C  (slide 37)
    # ──────────────────────────────────────────────────────────────────

    def runA3C(self):
        """Entry point. Trains then evaluates."""
        resultTrain = self.trainAgent()
        resultsEval = self.evaluateAgent()
        return resultTrain, resultsEval

    # ──────────────────────────────────────────────────────────────────
    # trainAgent  (slide 39)
    # ──────────────────────────────────────────────────────────────────

    def trainAgent(self):
        """
        Spin up N_WORKERS processes each running job(id).
        Uses shared memory flags and counters to coordinate stopping.
        """
        self.lock               = mp.Lock()
        self.exitFlag           = torch.zeros(1, dtype=torch.int).share_memory_()
        self.globalEpisodeCount = torch.zeros(1, dtype=torch.int).share_memory_()
        self.activeWorkers      = torch.zeros(1, dtype=torch.int).share_memory_()

        processes = []
        for worker_id in range(self.N_WORKERS):
            worker = mp.Process(target=self.job, args=(worker_id,))
            worker.start()
            processes.append(worker)

        for worker in processes:
            worker.join()

        # Final evaluation after all workers finish
        eval_reward, eval_std = self.evaluateAgent()
        self.performBookKeeping(train=False, eval_reward=eval_reward, wct=0.0)

        return self.tmar, self.ts, self.tt, self.emar, self.wct

    # ──────────────────────────────────────────────────────────────────
    # job  (worker process body)  (slide 39)
    # ──────────────────────────────────────────────────────────────────

    def job(self, worker_id):
        """
        Each worker process runs this function independently.

        Flow per update cycle:
          1. Pull global weights into local networks
          2. Collect nSteps transitions (or until episode ends)
          3. Append bootstrap value (or 0 if terminal)
          4. Call trainPolicyAndValueNetworks()
          5. Book-keep, check exit condition
        """
        torch.manual_seed(SEED + worker_id)

        # ── Local copies of both networks ─────────────────────────────
        local_PNetwork = PolicyNetwork(
            self.inDim, self.outDim, self.hiddenDims, self.activations
        )
        local_VNetwork = ValueNetwork(
            self.inDim, 1, self.hiddenDims, self.activations
        )

        # Sync from global at start
        local_PNetwork.load_state_dict(self.shared_PNetwork.state_dict())
        local_VNetwork.load_state_dict(self.shared_VNetwork.state_dict())

        self.activeWorkers.add_(1)

        env = gym.make(ENV_NAME)

        while not self.exitFlag:

            s, _ = env.reset()
            rewards    = []
            logProbs   = []
            entropies  = []
            values     = []
            steps      = 0
            n_steps    = 0           # steps since last update

            while not self.exitFlag:
                steps   += 1
                n_steps += 1

                # Collect one transition
                a, logp_a, entropy_a = local_PNetwork.selectAction(s)
                s_t   = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
                value = local_VNetwork(s_t).detach()

                s, r, terminated, truncated, _ = env.step(a)
                done = terminated or truncated

                rewards.append(r)
                logProbs.append(logp_a)
                entropies.append(entropy_a)
                values.append(value.squeeze())

                # ── Update condition: n_steps == nSteps OR episode done ──
                if (n_steps == self.nSteps) or done:
                    t0 = time.time()

                    # Bootstrap: append 0 if terminal, V(s') otherwise
                    if done:
                        rewards.append(0.0)
                        values.append(torch.tensor(0.0))
                    else:
                        s_next = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
                        v_next = local_VNetwork(s_next).detach().squeeze()
                        rewards.append(v_next.item())
                        values.append(v_next)

                    self.trainPolicyAndValueNetworks(
                        rewards, logProbs, entropies, values,
                        local_PNetwork, local_VNetwork
                    )

                    train_time = time.time() - t0

                    # Reset rollout buffers
                    rewards   = []
                    logProbs  = []
                    entropies = []
                    values    = []
                    n_steps   = 0

                    if done:
                        # Episode finished — bookkeep
                        ep_reward = sum(rewards) if rewards else 0.0
                        self.performBookKeeping(
                            train=True,
                            id=worker_id,
                            ep_reward=ep_reward,
                            steps=steps,
                            train_time=train_time,
                        )

                        if self.globalEpisodeCount.item() % 100 == 0:
                            print(
                                f"[Worker {worker_id}] "
                                f"Episode {self.globalEpisodeCount.item():5d} | "
                                f"Steps {steps:5d} | "
                            )

                        with self.lock:
                            self.globalEpisodeCount.add_(1)
                            if self.globalEpisodeCount >= self.MAX_TRAIN_EPISODES:
                                self.exitFlag.add_(1)
                        break   # start new episode

        env.close()
        self.activeWorkers.sub_(1)

    # ──────────────────────────────────────────────────────────────────
    # trainPolicyAndValueNetworks  (slide 41)
    # ──────────────────────────────────────────────────────────────────

    def trainPolicyAndValueNetworks(
        self,
        rewards,
        logProbs,
        entropies,
        values,
        local_PNetwork,
        local_VNetwork,
    ):
        """
        Exactly follows the slide 41 pseudocode:

          returns, gammas  = getStepWiseReturnsAndDiscounts(γ, rewards)
          deltas           = returns − values          ← advantage
          pLoss            = mean(−1 * gammas * deltas.detach() * logProbs)
          entropyLoss      = −1 * mean(entropies)
          policyLoss       = pLoss + β * entropyLoss

          ← backprop policy, copy grads to global, step shared_POptimizer
          ← reload local policy from global

          valueLoss = mean(0.5 * deltas²)
          ← backprop value, copy grads to global, step shared_VOptimizer
          ← reload local value from global

        Hopper note: rewards[-1] is already the bootstrap value (appended
        in job()), so we exclude it from the returns tensor index.
        The deltas (advantages) are normalised for stable gradients on
        Hopper's variable-length episodes.
        """

        # rewards[-1] is bootstrap — include in return computation but
        # do NOT include in the loss (no corresponding logProb for it)
        returns, gammas = getStepWiseReturnsAndDiscounts(self.gamma, rewards)

        # returns and values have the same length (including bootstrap)
        # Slice to match the number of actual transitions (len(logProbs))
        T        = len(logProbs)
        returns  = returns[:T]
        gammas   = gammas[:T]
        values_t = torch.stack(values[:T])

        # Advantage = return − baseline
        deltas = returns - values_t

        # Normalise advantage for Hopper (rewards can be 0–5 per step;
        # unnormalised deltas cause large gradient variance)
        if T > 1:
            deltas = (deltas - deltas.mean()) / (deltas.std() + 1e-8)

        logProbs_t  = torch.stack(logProbs)
        entropies_t = torch.stack(entropies)

        # ── Policy loss  (slide 41) ───────────────────────────────────
        pLoss       = (-1.0 * gammas * deltas.detach() * logProbs_t).mean()
        entropyLoss = -1.0 * entropies_t.mean()
        policyLoss  = pLoss + self.beta * entropyLoss

        self.shared_POptimizer.zero_grad()
        policyLoss.backward()
        torch.nn.utils.clip_grad_norm_(
            local_PNetwork.parameters(), MAX_GRAD_NORM_POLICY
        )

        # Copy local gradients → global policy network  (slide 41)
        for p, shared_p in zip(
            local_PNetwork.parameters(), self.shared_PNetwork.parameters()
        ):
            if shared_p.grad is None:
                shared_p._grad = p.grad
        self.shared_POptimizer.step()

        # Pull updated global weights back into local policy
        local_PNetwork.load_state_dict(self.shared_PNetwork.state_dict())

        # ── Value loss  (slide 41) ────────────────────────────────────
        # Recompute values with gradient (the stored ones used detach())
        s_placeholder = None   # values already stored from forward pass
        valueLoss = (0.5 * (deltas ** 2)).mean()

        self.shared_VOptimizer.zero_grad()
        valueLoss.backward()
        torch.nn.utils.clip_grad_norm_(
            local_VNetwork.parameters(), MAX_GRAD_NORM_VALUE
        )

        # Copy local gradients → global value network  (slide 41)
        for p, shared_p in zip(
            local_VNetwork.parameters(), self.shared_VNetwork.parameters()
        ):
            if shared_p.grad is None:
                shared_p._grad = p.grad
        self.shared_VOptimizer.step()

        # Pull updated global weights back into local value network
        local_VNetwork.load_state_dict(self.shared_VNetwork.state_dict())

    # ──────────────────────────────────────────────────────────────────
    # evaluateAgent  (slide 41)
    # ──────────────────────────────────────────────────────────────────

    def evaluateAgent(self, greedy=True):
        """
        Matches slide 41 pseudocode exactly:
          for e in range(MAX_EVAL_EPISODES):
            rs = 0 ; s, done = env.reset()
            for c in count():
              a = selectGreedyAction(s) if greedy else selectAction(s)
              s, r, done = env.step(a)
              rs += r
              if done: rewards.append(rs); break
          return mean(rewards), std(rewards)

        Uses shared_PNetwork (global) with greedy mean action.
        """
        rewards = []

        for e in range(self.MAX_EVAL_EPISODES):
            rs   = 0
            s, _ = self.env.reset()
            done = False

            for c in count():
                if greedy:
                    a = self.shared_PNetwork.selectGreedyAction(s)
                else:
                    a, _, _ = self.shared_PNetwork.selectAction(s)

                s, r, terminated, truncated, _ = self.env.step(a)
                done = terminated or truncated
                rs  += r

                if done:
                    rewards.append(rs)
                    break

        self.performBookKeeping(train=False, eval_reward=float(np.mean(rewards)))
        return np.mean(rewards), np.std(rewards)


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)

    env = gym.make(ENV_NAME)

    print("=" * 62)
    print("  A3C  —  Hopper-v4  (CS780 pseudocode implementation)")
    print("=" * 62)
    print(f"  State dim   : {STATE_DIM}")
    print(f"  Action dim  : {ACTION_DIM}  (continuous, clipped to ±{ACTION_BOUND})")
    print(f"  Workers     : {N_WORKERS}")
    print(f"  n-steps     : {N_STEPS}")
    print(f"  γ / β       : {GAMMA} / {BETA}")
    print(f"  Policy LR   : {POLICY_LR}    Value LR: {VALUE_LR}")
    print(f"  Max episodes: {MAX_TRAIN_EPISODES}")
    print("=" * 62, "\n")

    agent = A3C(
        env                = env,
        gamma              = GAMMA,
        beta               = BETA,
        nSteps             = N_STEPS,
        inDim              = STATE_DIM,
        outDim             = ACTION_DIM,
        hiddenDims         = HIDDEN_DIMS,
        activations        = nn.Tanh,           # Tanh suits Hopper's bounded states
        policyOptimizer    = SharedAdam,
        policyOptimizerLR  = POLICY_LR,
        valueOptimizer     = SharedAdam,
        valueOptimizerLR   = VALUE_LR,
        N_WORKERS          = N_WORKERS,
        MAX_TRAIN_EPISODES = MAX_TRAIN_EPISODES,
        MAX_EVAL_EPISODES  = MAX_EVAL_EPISODES,
    )

    resultTrain, resultsEval = agent.runA3C()

    print("\n" + "=" * 62)
    print(f"  Training done.")
    print(f"  Final eval mean reward : {resultsEval[0]:.1f}  ±  {resultsEval[1]:.1f}")
    print("=" * 62)

    # Save trained global networks
    torch.save(agent.shared_PNetwork.state_dict(), 'hopper_a3c_policy.pt')
    torch.save(agent.shared_VNetwork.state_dict(), 'hopper_a3c_value.pt')
    print("  Saved → hopper_a3c_policy.pt  /  hopper_a3c_value.pt")

    env.close()


    while not self.exitFlag:
        s, _ = env.reset()
        rewards= []
        logProbs =[]
        entropies  = []
        values = []
        steps = 0
        n_steps = 0
        
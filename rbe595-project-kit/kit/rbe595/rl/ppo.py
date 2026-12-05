"""PPO on the pendulum, for one number: how many samples an on-policy method
needs, against SAC's. Instructor reference, not a homework solution.

Schulman et al. 2017, the clipped surrogate, with the paper's MuJoCo settings
as defaults: a Gaussian policy (2 x 64 tanh, a learned log std that does not
depend on the state), a separate value network, 2048 samples per batch, 10
epochs of minibatches of 64, Adam 3e-4, gamma 0.99, GAE lambda 0.95, clip 0.2.

One environment, one sample at a time, as in train.py: a sample count means
what it would mean on a real car. Every batch is thrown away after its update:
that is what on-policy means.
"""

import time

import numpy as np
import torch
import torch.nn as nn

from .envs import Pendulum


def mlp_tanh(n_in, n_out, hidden=64):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden),
                         nn.Tanh(), nn.Linear(hidden, n_out))


class PPO:
    def __init__(self, n_obs, n_act, hidden=64, lr=3e-4, clip=0.2, epochs=10, minibatch=64,
                 gamma=0.99, lam=0.95, log_std0=0.0):
        self.pi = mlp_tanh(n_obs, n_act, hidden)
        self.log_std = nn.Parameter(torch.full((n_act,), float(log_std0)))
        self.v = mlp_tanh(n_obs, 1, hidden)
        self.opt = torch.optim.Adam(list(self.pi.parameters()) + [self.log_std]
                                    + list(self.v.parameters()), lr)
        self.clip, self.epochs, self.minibatch = clip, epochs, minibatch
        self.gamma, self.lam = gamma, lam

    def act(self, s):
        """The mean action: what is evaluated, as for every other agent."""
        with torch.no_grad():
            return self.pi(torch.as_tensor(s, dtype=torch.float32)).clamp(-1, 1).numpy()

    def sample(self, s):
        """An unclipped Gaussian sample and its log probability; the
        environment clips it to [-1, 1]."""
        with torch.no_grad():
            mu = self.pi(torch.as_tensor(s, dtype=torch.float32))
            a = mu + self.log_std.exp() * torch.randn_like(mu)
            return a.numpy(), self.logp(mu, a).numpy()

    def logp(self, mu, a):
        std = self.log_std.exp()
        return (-0.5 * ((a - mu) / std) ** 2 - self.log_std - 0.5 * np.log(2 * np.pi)).sum(-1)

    def value(self, s):
        with torch.no_grad():
            return self.v(torch.as_tensor(s, dtype=torch.float32)).squeeze(-1).numpy()

    def update(self, obs, act, logp_old, adv, ret):
        """The clipped surrogate: ratio rho = pi(a|s) / pi_old(a|s);
        maximize E[min(rho A, clip(rho, 1 - eps, 1 + eps) A)]."""
        t = lambda x: torch.as_tensor(x, dtype=torch.float32)
        obs, act, logp_old, ret = t(obs), t(act), t(logp_old), t(ret)
        adv = t((adv - adv.mean()) / (adv.std() + 1e-8))
        n = len(obs)
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, self.minibatch):
                j = perm[i:i + self.minibatch]
                rho = (self.logp(self.pi(obs[j]), act[j]) - logp_old[j]).exp()
                surr = torch.min(rho * adv[j], rho.clamp(1 - self.clip, 1 + self.clip) * adv[j])
                v_loss = (self.v(obs[j]).squeeze(-1) - ret[j]).pow(2).mean()
                loss = -surr.mean() + 0.5 * v_loss
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.pi.parameters()) + list(self.v.parameters()), 0.5)
                self.opt.step()


def train_pendulum_ppo(seed, steps=1_000_000, horizon=2048, every=10000, **agent_kw):
    """Same evaluation as train_pendulum: the mean policy's 200-step return,
    averaged over the same 64 fixed starts."""
    env = Pendulum
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    fixed = Pendulum.reset(np.random.default_rng(12345), 64)
    ag = PPO(env.n_obs, env.n_act, **agent_kw)
    x, ep_t = env.reset(rng), 0
    log, t0, k = [], time.time(), 0
    while k < steps:
        O, A, L, R, V, D, Vnext = [], [], [], [], [], [], []
        for _ in range(horizon):
            o = env.obs(x).astype(np.float32)
            a, lp = ag.sample(o)
            x2, r = env.step(x, np.clip(a, -1, 1))
            ep_t += 1
            k += 1
            o2 = env.obs(x2).astype(np.float32)
            O.append(o); A.append(a); L.append(lp); R.append(r); V.append(ag.value(o))
            # the pendulum never terminates; at the time limit, bootstrap from V(s')
            end = ep_t == env.T
            D.append(end)
            Vnext.append(ag.value(o2))
            x = x2
            if end:
                x, ep_t = env.reset(rng), 0
            if k % every == 0:
                log.append(dict(step=k, ret=float(env.episode_return(ag.act, fixed).mean()),
                                std=float(ag.log_std.exp().mean()), t=time.time() - t0))
        # generalized advantage estimation, backwards through the batch
        R, V, Vnext, D = map(np.array, (R, V, Vnext, D))
        adv, g = np.zeros(horizon), 0.0
        for i in reversed(range(horizon)):
            delta = R[i] + ag.gamma * Vnext[i] - V[i]
            g = delta + ag.gamma * ag.lam * (0.0 if D[i] else g)
            adv[i] = g
        ag.update(np.array(O), np.array(A), np.array(L), adv, adv + V)
    return ag, log

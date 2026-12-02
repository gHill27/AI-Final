"""Actor-critic and DQN agents for RBE 595 (second half).

Instructor reference: the homework has students write their own.

Notation (bible, sec. 11): actor mu_theta, critic Q_phi, targets with a bar.
Actions are normalized to [-1, 1]; the environment scales them.

make_agent("ddpg" | "twin" | "second" | "delay" | "smooth" | "td3", ...) builds one
ActorCritic: DDPG, TD3, or DDPG plus exactly one of TD3's three fixes.
"""

import copy

import numpy as np
import torch
import torch.nn as nn


def mlp(n_in, n_out, hidden=256):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                         nn.ReLU(), nn.Linear(hidden, n_out))


class Replay:
    """A ring buffer of (s, a, r, s', done). `done` means the episode really
    ended: a time limit is not a terminal state, and its target must still
    bootstrap."""

    def __init__(self, n_obs, n_act, capacity=int(1e6)):
        self.s = np.zeros((capacity, n_obs), np.float32)
        self.a = np.zeros((capacity, n_act), np.float32)
        self.r = np.zeros(capacity, np.float32)
        self.s2 = np.zeros((capacity, n_obs), np.float32)
        self.d = np.zeros(capacity, np.float32)
        self.n, self.i, self.capacity = 0, 0, capacity

    def add(self, s, a, r, s2, done):
        i = self.i
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, done
        self.i = (i + 1) % self.capacity
        self.n = min(self.n + 1, self.capacity)

    def sample(self, rng, batch):
        j = rng.integers(0, self.n, batch)
        t = torch.from_numpy
        return t(self.s[j]), t(self.a[j]), t(self.r[j]), t(self.s2[j]), t(self.d[j])


class ActorCritic:
    """DDPG, with TD3's three fixes as independent switches.

    twin:   two critics, the target takes the smaller (clipped double-Q)
    grade:  with twin, "min" (TD3) or "q2": the second critic alone grades the
            action the actor picked by climbing the first (a second opinion, no min)
    delay:  one actor and target update per `delay` critic updates
    smooth: clipped noise on the target action (target policy smoothing)

    polyak: how fast targets track, target <- (1 - polyak) target + polyak net.
    polyak = 1 is no target network at all.
    """

    def __init__(self, n_obs, n_act, twin=False, delay=1, smooth=False, hidden=256,
                 lr_actor=1e-3, lr_critic=1e-3, gamma=0.99, polyak=0.005, grade="min"):
        self.actor = nn.Sequential(mlp(n_obs, n_act, hidden), nn.Tanh())
        self.q1 = mlp(n_obs + n_act, 1, hidden)
        self.q2 = mlp(n_obs + n_act, 1, hidden) if twin else None
        self.actor_t = copy.deepcopy(self.actor)
        self.q1_t = copy.deepcopy(self.q1)
        self.q2_t = copy.deepcopy(self.q2) if twin else None
        critics = list(self.q1.parameters()) + (list(self.q2.parameters()) if twin else [])
        self.opt_critic = torch.optim.Adam(critics, lr_critic)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr_actor)
        self.twin, self.delay, self.smooth, self.grade = twin, delay, smooth, grade
        self.gamma, self.polyak, self.k = gamma, polyak, 0

    def act(self, s):
        with torch.no_grad():
            return self.actor(torch.as_tensor(s, dtype=torch.float32)).numpy()

    def q(self, s, a):
        with torch.no_grad():
            sa = torch.cat([torch.as_tensor(s, dtype=torch.float32),
                            torch.as_tensor(a, dtype=torch.float32)], -1)
            return self.q1(sa).squeeze(-1).numpy()

    def update(self, batch):
        s, a, r, s2, d = batch
        with torch.no_grad():
            a2 = self.actor_t(s2)
            if self.smooth:
                a2 = (a2 + (0.2 * torch.randn_like(a2)).clamp(-0.5, 0.5)).clamp(-1, 1)
            sa2 = torch.cat([s2, a2], -1)
            q2 = self.q1_t(sa2).squeeze(-1)
            if self.twin and self.grade == "q2":
                q2 = self.q2_t(sa2).squeeze(-1)
            elif self.twin:
                q2 = torch.min(q2, self.q2_t(sa2).squeeze(-1))
            y = r + self.gamma * (1 - d) * q2
        sa = torch.cat([s, a], -1)
        loss = (self.q1(sa).squeeze(-1) - y).pow(2).mean()
        if self.twin:
            loss = loss + (self.q2(sa).squeeze(-1) - y).pow(2).mean()
        self.opt_critic.zero_grad()
        loss.backward()
        self.opt_critic.step()
        self.k += 1
        if self.k % self.delay == 0:
            actor_loss = -self.q1(torch.cat([s, self.actor(s)], -1)).mean()
            self.opt_actor.zero_grad()
            actor_loss.backward()
            self.opt_actor.step()
            with torch.no_grad():
                pairs = [(self.actor, self.actor_t), (self.q1, self.q1_t)]
                if self.twin:
                    pairs.append((self.q2, self.q2_t))
                for net, target in pairs:
                    for p, pt in zip(net.parameters(), target.parameters()):
                        pt.mul_(1 - self.polyak).add_(self.polyak * p)


class DQN:
    """Part 1's DQN: one output per action, a slowly tracking target network.
    double=True picks the action with the online net and evaluates it with
    the target net (Double DQN)."""

    def __init__(self, n_obs, bins, hidden=256, lr=1e-3, gamma=0.99, polyak=0.005, double=False):
        self.net = mlp(n_obs, bins, hidden)
        self.tgt = copy.deepcopy(self.net)
        self.opt = torch.optim.Adam(self.net.parameters(), lr)
        self.gamma, self.polyak, self.bins, self.double = gamma, polyak, bins, double
        self.levels = np.linspace(-1, 1, bins)

    def greedy(self, s):
        with torch.no_grad():
            return self.net(torch.as_tensor(s, dtype=torch.float32)).argmax(-1).numpy()

    def values(self, s):
        with torch.no_grad():
            return self.net(torch.as_tensor(s, dtype=torch.float32)).numpy()

    def v(self, s):
        return self.values(s).max(-1)

    def update(self, batch):
        s, a, r, s2, d = batch
        with torch.no_grad():
            if self.double:
                q2 = self.tgt(s2).gather(1, self.net(s2).argmax(1, keepdim=True)).squeeze(1)
            else:
                q2 = self.tgt(s2).max(1).values
            y = r + self.gamma * (1 - d) * q2
        q = self.net(s).gather(1, a.long()).squeeze(1)
        loss = (q - y).pow(2).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            for p, pt in zip(self.net.parameters(), self.tgt.parameters()):
                pt.mul_(1 - self.polyak).add_(self.polyak * p)


CONFIGS = {
    "ddpg": {},
    "twin": {"twin": True},
    "second": {"twin": True, "grade": "q2"},
    "delay": {"delay": 2},
    "smooth": {"smooth": True},
    "td3": {"twin": True, "delay": 2, "smooth": True},
}


def make_agent(name, n_obs, n_act, **kw):
    return ActorCritic(n_obs, n_act, **CONFIGS[name], **kw)

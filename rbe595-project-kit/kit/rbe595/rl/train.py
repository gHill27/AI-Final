"""Training loops: DDPG/TD3 on both tasks, DQN on the pendulum.

Both return the trained agent and a log, one dict per evaluation. Both are
one environment step, then one gradient step: nothing is parallel, so sample
counts mean what they would mean on a real car.

callback(k, agent), if given, runs at every step; the live demo draws from it.
"""

import time

import numpy as np
import torch

from .agents import DQN, Replay, make_agent
from .envs import Chicane, Pendulum


def train_pendulum(algo, seed, steps=30000, every=1000, noise=0.1, warm=1000, batch=256,
                   capacity=int(1e6), callback=None, fixed_start=False, **agent_kw):
    """algo: a make_agent name, or "dqn<bins>" (extra keyword double=True).
    fixed_start: every episode starts hanging at rest, instead of a random state."""
    env = Pendulum
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    fixed = Pendulum.reset(np.random.default_rng(12345), 64)     # the same in every run
    is_dqn = algo.startswith("dqn")
    if is_dqn:
        ag = DQN(env.n_obs, int(algo[3:]), **agent_kw)
        buf = Replay(env.n_obs, 1, capacity)
        policy = lambda o: ag.levels[ag.greedy(o)][..., None]
    else:
        ag = make_agent(algo, env.n_obs, env.n_act, **agent_kw)
        buf = Replay(env.n_obs, env.n_act, capacity)
        policy = ag.act
    log, t0, t_update = [], time.time(), 0.0
    start = (lambda: np.array([np.pi, 0.0])) if fixed_start else (lambda: env.reset(rng))
    x, ep_t = start(), 0
    for k in range(1, steps + 1):
        o = env.obs(x).astype(np.float32)
        if k <= warm:
            a = rng.uniform(-1, 1, 1)
            idx = np.array([rng.integers(ag.bins)]) if is_dqn else None
        elif is_dqn:
            eps = max(0.05, 1.0 - (k - warm) / (0.3 * steps))
            idx = (np.array([rng.integers(ag.bins)]) if rng.random() < eps
                   else np.array([ag.greedy(o)]))
        else:
            a = np.clip(policy(o) + noise * rng.standard_normal(1), -1, 1)
        if is_dqn:
            a = ag.levels[idx]
        x2, r = env.step(x, a)
        ep_t += 1
        # the pendulum never terminates: the time limit is not a terminal state
        buf.add(o, idx if is_dqn else a, r, env.obs(x2).astype(np.float32), 0.0)
        x = x2
        if ep_t == env.T:
            x, ep_t = start(), 0
        if k > warm:
            ts = time.time()
            ag.update(buf.sample(rng, batch))
            t_update += time.time() - ts
        if callback is not None:
            callback(k, ag, x)
        if k % every == 0:
            o_f = env.obs(fixed).astype(np.float32)
            qhat = ag.v(o_f) if is_dqn else ag.q(o_f, ag.act(o_f))
            log.append(dict(step=k, q=float(qhat.mean()),
                            G=float(env.realized(policy, fixed, ag.gamma).mean()),
                            ret=float(env.episode_return(policy, fixed).mean()),
                            t=time.time() - t0, t_upd=t_update))
    return ag, log


def train_chicane(algo, seed, steps=60000, every=5000, noise=0.3, warm=2000, batch=256,
                  progress=1.0, crash_price=20.0, trunc_done=False, **agent_kw):
    """trunc_done=True counts the time limit as a terminal state, on purpose:
    a test of what anchors the critic."""
    env = Chicane(progress=progress, crash_price=crash_price)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    ag = make_agent(algo, env.n_obs, env.n_act, **agent_kw)
    buf = Replay(env.n_obs, env.n_act)
    x_eval = env.reset(np.random.default_rng(777), 32)
    x = env.reset(rng)
    ep_t, episodes, crashes = 0, 0, 0
    log, t0 = [], time.time()
    for k in range(1, steps + 1):
        o, _, s = env.observe(x)
        o = o.astype(np.float32)
        if k <= warm:
            a = rng.uniform(-1, 1, 2)
        else:
            a = np.clip(ag.act(o) + noise * rng.standard_normal(2), -1, 1)
        x2, r, hit, fin = env.step(x, a, s)
        crashes += int(hit)
        ep_t += 1
        trunc = ep_t >= env.T_LIMIT
        o2 = env.observe(x2)[0].astype(np.float32)
        buf.add(o, a, float(r), o2, float(hit or fin or (trunc and trunc_done)))
        x = x2
        if hit or fin or trunc:
            x, ep_t = env.reset(rng), 0
            episodes += 1
        if k > warm:
            ag.update(buf.sample(rng, batch))
        if k % every == 0:
            stats = env.evaluate(ag.act, x_eval, ag.gamma)
            oe = env.observe(x_eval)[0].astype(np.float32)
            qhat = ag.q(oe, ag.act(oe))
            log.append(dict(step=k, q=float(qhat.mean()), episodes=episodes, crashes=crashes,
                            t=time.time() - t0, **stats))
    return ag, log

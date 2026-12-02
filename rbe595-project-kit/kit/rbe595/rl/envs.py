"""The two tasks of the learning lectures. Both batched, both plain numpy.

Pendulum   gymnasium's Pendulum-v1, copied so that thousands of evaluation
           rollouts cost nothing. check_pendulum() compares them.
Chicane    the optimization lectures' chicane, as an RL task: same car, same
           track, same cost (shared dynamics.py and track.py), so that "same
           problem, no f" is literal.

Actions are normalized to [-1, 1]. An observation is everything a policy gets
to see, and here it is the full state: no sensors yet.
"""

import numpy as np

from rbe595 import track
from rbe595.dynamics import DEEPRACER, kinematic_bicycle, lateral_acceleration, rk4_step


class Pendulum:
    """State (theta, omega), theta = 0 upright. Never terminates; an episode
    is 200 steps long and its end is a time limit, not a terminal state."""

    n_obs, n_act = 3, 1
    u_max, g, dt, v_max, T = 2.0, 10.0, 0.05, 8.0, 200

    @staticmethod
    def obs(x):
        return np.stack([np.cos(x[..., 0]), np.sin(x[..., 0]), x[..., 1]], -1)

    @classmethod
    def step(cls, x, a):
        """Next state and reward, for a in [-1, 1]."""
        th, om = x[..., 0], x[..., 1]
        u = np.clip(a[..., 0], -1, 1) * cls.u_max
        ang = ((th + np.pi) % (2 * np.pi)) - np.pi
        r = -(ang ** 2 + 0.1 * om ** 2 + 0.001 * u ** 2)
        om2 = np.clip(om + (3 * cls.g / 2 * np.sin(th) + 3.0 * u) * cls.dt,
                      -cls.v_max, cls.v_max)
        return np.stack([th + om2 * cls.dt, om2], -1), r

    @classmethod
    def reset(cls, rng, n=None):
        size = (2,) if n is None else (n, 2)
        return rng.uniform([-np.pi, -1.0], [np.pi, 1.0], size=size)

    @classmethod
    def realized(cls, policy, x0, gamma, T=600):
        """Discounted return from each state in x0 (gamma^600 = 0.002)."""
        x = x0.copy()
        G, disc = np.zeros(len(x0)), 1.0
        for _ in range(T):
            x, r = cls.step(x, policy(cls.obs(x)))
            G += disc * r
            disc *= gamma
        return G

    @classmethod
    def episode_return(cls, policy, x0):
        """Undiscounted return over one 200-step episode: the task's own score."""
        x = x0.copy()
        G = np.zeros(len(x0))
        for _ in range(cls.T):
            x, r = cls.step(x, policy(cls.obs(x)))
            G += r
        return G


def check_pendulum():
    """Raises unless this copy matches gymnasium, step by step."""
    import gymnasium
    env = gymnasium.make("Pendulum-v1").unwrapped
    env.reset(seed=0)
    x = env.state.copy()
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = rng.uniform(-1, 1, 1)
        o2, r, *_ = env.step(a * 2)
        x, r2 = Pendulum.step(x, a)
        assert abs(r - r2) < 1e-5 and np.abs(o2 - Pendulum.obs(x)).max() < 1e-5, (r, r2)


class Chicane:
    """The S-chicane, 10 Hz, the planar kinematic bicycle, and the crash cost:
        (v - 3)^2 + 0.5 delta^2 + 0.05 a^2 + 10 [|a_lat| - mu g]_+^2 + 50 [|e_y| > w]
    per second, as in the MPC and MPPI lectures.

    An RL episode has to end, which adds three things no optimizer needed:
        a crash, |e_y| > W_TRACK, ends it, at a price of crash_price;
        passing s = S_FINISH ends it;
        T_LIMIT steps end it too, but that is a time limit and still bootstraps.
    progress: optional reward per meter along the track. Zero is the cost as
    the optimizers saw it.
    """

    n_obs, n_act = 10, 2
    DT, V_REF, A_LAT = 0.1, 3.0, 0.8 * 9.81
    W_TRACK = 0.30
    W = W_TRACK - DEEPRACER.width / 2      # 0.20 m: how far the rear axle may stray
    S_FINISH, T_LIMIT = 5.0, 70            # 7 s
    PREVIEW = np.array([0.0, 0.25, 0.5, 0.75, 1.0])    # curvature this far ahead [m]
    X0 = np.array([0.0, 0.0, 0.0, 2.5])    # the optimizers' start

    def __init__(self, progress=0.0, crash_price=20.0):
        self.progress, self.crash_price = progress, crash_price
        self.path = track.chicane(exit=5.0)
        self.query = track.PathQuery(self.path)
        self.lo = np.array([-DEEPRACER.delta_max, -DEEPRACER.a_max])
        self.hi = np.array([DEEPRACER.delta_max, DEEPRACER.a_max])

    def scale(self, a):
        return self.lo + (np.clip(a, -1, 1) + 1) / 2 * (self.hi - self.lo)

    def model(self, x, u):
        for _ in range(4):
            x = rk4_step(kinematic_bicycle, x, u, self.DT / 4)
        return x

    def cost(self, x, u, ey):
        """The running cost of those lectures, times DT."""
        c = (x[..., 3] - self.V_REF) ** 2 + 0.5 * u[..., 0] ** 2 + 0.05 * u[..., 1] ** 2
        c = c + 10.0 * np.maximum(
            0.0, np.abs(lateral_acceleration(x[..., 3], u[..., 0])) - self.A_LAT) ** 2
        c = c + 50.0 * (np.abs(ey) > self.W)
        return c * self.DT

    def observe(self, x):
        """Observation, and the lateral error and arc length it was built from."""
        ey, s = self.query(x[..., 0], x[..., 1])
        i = np.clip(np.round(s / 0.005).astype(int), 0, len(self.path) - 1)
        epsi = x[..., 2] - self.path[i, 2]
        kappa = np.stack([np.interp(s + d, self.path[:, 4], self.path[:, 3])
                          for d in self.PREVIEW], -1)
        return np.concatenate([np.stack([ey / self.W, np.sin(epsi), np.cos(epsi), x[..., 3] / 3.0,
                                         s / self.S_FINISH], -1), kappa / 2.0], -1), ey, s

    def step(self, x, a, s=None):
        """Next state, reward, crashed?, finished?, for a in [-1, 1]."""
        if s is None:
            _, _, s = self.observe(x)
        u = self.scale(a)
        x2 = self.model(x, u)
        _, ey2, s2 = self.observe(x2)
        hit = np.abs(ey2) > self.W_TRACK
        r = -self.cost(x2, u, ey2) - self.crash_price * hit + self.progress * (s2 - s)
        return x2, r, hit, s2 >= self.S_FINISH

    def reset(self, rng, n=None):
        """A small random start, so that a policy is learned rather than one
        memorized trajectory."""
        size = () if n is None else (n,)
        x = np.tile(self.X0, size + (1,)) if n is not None else self.X0.copy()
        x = x.copy()
        x[..., 0] = rng.uniform(0.0, 0.5, size)
        x[..., 1] = rng.uniform(-0.05, 0.05, size)
        x[..., 2] = rng.uniform(-0.1, 0.1, size)
        x[..., 3] = rng.uniform(2.0, 3.0, size)
        return x

    def evaluate(self, policy, x0, gamma, T_long=400):
        """The deterministic policy from each start in x0.

        finish / touch / time are the optimizers' definitions, within 7 s.
        G keeps going up to T_long steps (gamma^400 = 0.02) with no time
        limit: the fair comparison for a bootstrapped Q."""
        x, n = x0.copy(), len(x0)
        alive = np.ones(n, bool)
        touched = np.zeros(n, bool)
        crashed = np.zeros(n, bool)
        finished = np.full(n, np.nan)
        G, disc = np.zeros(n), 1.0
        for t in range(T_long):
            o, _, s = self.observe(x)
            x2, r, hit, fin = self.step(x, policy(o.astype(np.float32)), s)
            G += disc * r * alive
            disc *= gamma
            if t < self.T_LIMIT:
                touched |= alive & (np.abs(self.observe(x2)[1]) > self.W)
                crashed |= alive & hit
                finished[alive & fin & np.isnan(finished)] = (t + 1) * self.DT
            alive &= ~(hit | fin)
            x = np.where(alive[:, None], x2, x)
            if not alive.any():
                break
        done = np.isfinite(finished)
        return dict(finish=float(done.mean()), touch=float(touched.mean()),
                    crash=float(crashed.mean()),
                    time=float(finished[done].mean()) if done.any() else float("nan"),
                    G=float(G.mean()))

    def trajectory(self, policy, x0=None, T=70):
        """One rollout from x0: rows (t, px, py, s, ey, v, delta, a)."""
        x = (self.X0 if x0 is None else x0).copy()
        rows = []
        for t in range(T):
            o, ey, s = self.observe(x)
            a = policy(o.astype(np.float32))
            u = self.scale(a)
            rows.append((t * self.DT, x[0], x[1], s, ey, x[3], u[0], u[1]))
            x, _, hit, fin = self.step(x, a, s)
            if hit or fin:
                o, ey, s = self.observe(x)
                rows.append(((t + 1) * self.DT, x[0], x[1], s, ey, x[3], u[0], u[1]))
                break
        return np.array(rows)

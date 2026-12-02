"""Shared reference solvers for RBE 595 (second half).

Instructor reference implementations. Homework asks students to write their
own versions of several of these; do not hand them out as starter code.
The one exception is MPC: students get it (HW2-B, the project) and write
the formulation, i.e. the model, costs and constraints they hand to it.
MPPI is the opposite case: students write it (HW3, the project's optimizer
arm) and get only its interface and the cost definition.

Solvers
    grid_value_iteration    Bellman backups on a regular grid over a
                            continuous state space (semi-Lagrangian)
    lqr                     discrete-time LQR: finite-horizon Riccati
                            recursion, or the infinite-horizon DARE
    MPC                     linear time-varying MPC as one sparse QP (OSQP),
                            with a fixed sparsity pattern and warm starts
                            [shipped to students]
    ilqr                    iterative LQR: Riccati sweeps about a trajectory,
                            Levenberg-Marquardt regularization, line search
    mppi                    one iteration of model predictive path integral
                            control: sample, roll out, weight, average
    MPPI                    mppi in a receding horizon: warm start, shift
"""

import time

import numpy as np
import osqp
import scipy.sparse as sp
from scipy.linalg import solve_discrete_are
from scipy.ndimage import map_coordinates


def grid_value_iteration(step, axes, controls, dt, running_cost, target,
                         v_max=None, tol=1e-6, max_iter=10_000):
    """Value iteration on a regular grid, for a deterministic continuous system.

    Repeats the discrete Bellman backup

        V(x) <- min_u { running_cost(x, u) dt + V(step(x, u, dt)) }

    at every grid node, reading V at the successor state by multilinear
    interpolation. Nodes in the target set are held at V = 0.

    step(X, u, dt)      successor states; X is a list of arrays (one per
                        state dimension, each shaped like the grid), returns
                        a list of the same shape
    axes                list of 1D arrays, the grid coordinates per dimension
                        (uniformly spaced)
    controls            iterable of control values to minimize over
    running_cost(X, u)  array shaped like the grid
    target              boolean array shaped like the grid
    v_max               value assigned to successors that leave the grid;
                        default: a generous upper bound on any finite V

    The step dt should move the state roughly one cell: much smaller and the
    interpolation smears V, much larger and trajectories jump over the target.

    Returns (V, policy, n_iter) with policy[i] the minimizing control value.
    """
    axes = [np.asarray(a, dtype=float) for a in axes]
    X = np.meshgrid(*axes, indexing="ij")
    lo = np.array([a[0] for a in axes])
    h = np.array([a[1] - a[0] for a in axes])
    hi = np.array([a[-1] for a in axes])
    controls = list(controls)
    if v_max is None:
        v_max = 10.0 * dt * np.prod([len(a) for a in axes]) ** (1 / len(axes))

    # Successors and stage costs do not depend on V: compute them once.
    succ, stage, outside = [], [], []
    for u in controls:
        Xn = step(X, u, dt)
        succ.append(np.stack([(xn - l) / hh for xn, l, hh in zip(Xn, lo, h)]))
        stage.append(running_cost(X, u) * dt)
        out = np.zeros(X[0].shape, dtype=bool)
        for xn, l, hh in zip(Xn, lo, hi):
            out |= (xn < l) | (xn > hh)
        outside.append(out)

    V = np.full(X[0].shape, v_max)
    V[target] = 0.0
    for it in range(1, max_iter + 1):
        Q = np.stack([
            np.where(out, v_max,
                     c + map_coordinates(V, idx, order=1, mode="nearest"))
            for idx, c, out in zip(succ, stage, outside)])
        V_new = Q.min(axis=0)
        V_new[target] = 0.0
        delta = np.abs(V_new - V).max()
        V = V_new
        if delta < tol:
            break
    policy = np.asarray(controls)[Q.argmin(axis=0)]
    return V, policy, it


def lqr(A, B, Q, R, N=None, P_N=None):
    """Discrete-time LQR for x[k+1] = A x[k] + B u[k], cost sum x'Qx + u'Ru.

    The value function stays quadratic under the Bellman backup,
    V_k(x) = x' P_k x, so value iteration closes on the Riccati recursion

        K_k = (R + B' P_{k+1} B)^{-1} B' P_{k+1} A
        P_k = Q + A' P_{k+1} (A - B K_k)

    and the optimal control is u_k = -K_k x_k.

    N=None      infinite horizon: returns (P, K), the fixed point of the
                recursion (the DARE) and the static gain
    N=int       finite horizon with terminal cost x' P_N x (default 0):
                returns (P, K) as arrays of shape (N+1, n, n) and (N, m, n),
                P[k] and K[k] indexed by time step k, so P[N] = P_N
    """
    A, B = np.atleast_2d(A), np.atleast_2d(B)
    Q, R = np.atleast_2d(Q), np.atleast_2d(R)
    if N is None:
        P = solve_discrete_are(A, B, Q, R)
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        return P, K
    n, m = B.shape
    P = np.zeros((N + 1, n, n))
    K = np.zeros((N, m, n))
    P[N] = np.zeros((n, n)) if P_N is None else P_N
    for k in range(N - 1, -1, -1):
        Pn = P[k + 1]
        K[k] = np.linalg.solve(R + B.T @ Pn @ B, B.T @ Pn @ A)
        Pk = Q + A.T @ Pn @ (A - B @ K[k])
        P[k] = 0.5 * (Pk + Pk.T)
    return P, K


class MPC:
    """Linear time-varying MPC as one sparse QP, solved by OSQP.

    Decision variables x_0..x_N and u_0..u_{N-1}; the problem is

        min   sum_{k<N} (x_k - xr_k)' Q (x_k - xr_k) + (u_k - ur_k)' R (u_k - ur_k)
              + (x_N - xr_N)' P_N (x_N - xr_N)  +  sum of slack penalties
        s.t.  x_0 = x_init
              x_{k+1} = A_k x_k + B_k u_k + c_k            k < N
              u_lo_k <= u_k <= u_hi_k                      k < N   (hard)
              lo_k <= G_k x_k + H_k u_k <= hi_k            k <= N  (H_N unused)

    The general rows (G, H) carry state constraints and linearized nonlinear
    constraints. Rows flagged in `soft` get a slack s >= 0,
    lo - s <= row <= hi + s, priced rho_1 s + rho_2 s^2: with rho_1 large
    enough the slack stays at zero whenever the hard problem is feasible,
    and the QP never becomes infeasible when it is not.

    Q, R, P_N are fixed at construction; references, models, constraint rows
    and bounds change at every call. A_k, B_k, G_k, H_k are stored as dense
    blocks, so the sparsity pattern never changes: a new linearization only
    updates OSQP's matrix data, and each solve warm-starts from the previous
    solution shifted by one step.

    n, m        state and input dimensions;  N  horizon
    n_con       number of general rows per step (0: none)
    soft        boolean per general row: soften it (default: all hard)
    """

    def __init__(self, n, m, N, Q, R, P_N, n_con=0, soft=None,
                 rho=(1e4, 1.0), **osqp_settings):
        self.n, self.m, self.N, self.n_con = n, m, N, n_con
        soft = np.zeros(n_con, bool) if soft is None else np.asarray(soft, bool)
        self.soft = soft
        ns = int(soft.sum())
        nx, nu, nsl = n * (N + 1), m * N, ns * (N + 1)
        self.nz = nx + nu + nsl
        self._iu, self._isl = nx, nx + nu

        # cost: OSQP minimizes z'Pz/2 + q'z, so x'Qx is P = 2Q, q = -2Q xr
        self.Q, self.R, self.P_N = (np.atleast_2d(np.asarray(M, float))
                                    for M in (Q, R, P_N))
        blocks = [self.Q] * N + [self.P_N] + [self.R] * N + [np.eye(nsl) * rho[1]]
        self._P = sp.triu(sp.block_diag([2 * b for b in blocks]), format="csc")
        self._q_slack = np.full(nsl, rho[0])

        # general rows, expanded: a soft row becomes two (upper, lower)
        g_row, g_sign = [], []          # source row, slack coefficient
        for i in range(n_con):
            if soft[i]:
                g_row += [i, i]
                g_sign += [-1.0, +1.0]
            else:
                g_row.append(i)
                g_sign.append(0.0)
        self._g_row = np.array(g_row, int)
        self._g_upper = np.array([s <= 0 for s in g_sign])   # hard or upper
        self._g_lower = np.array([s >= 0 for s in g_sign])   # hard or lower
        slack_of = np.cumsum(soft) - 1                       # slack index per row
        ng = len(g_row)

        # constraint pattern, as (rows, cols) segments; values in the same order
        rows, cols, self._fixed = [], [], []

        def seg(rr, cc, val=None):
            rows.append(np.ravel(rr))
            cols.append(np.ravel(cc))
            self._fixed.append(None if val is None
                               else np.ravel(np.broadcast_to(val, np.shape(rr))))

        seg(np.arange(n), np.arange(n), 1.0)                 # x_0 = x_init
        r = n
        self._r_dyn = r
        kk, ii, jj = np.meshgrid(np.arange(N), np.arange(n), np.arange(n), indexing="ij")
        seg(r + kk * n + ii, kk * n + jj)                    # A_k
        kk, ii, jj = np.meshgrid(np.arange(N), np.arange(n), np.arange(m), indexing="ij")
        seg(r + kk * n + ii, nx + kk * m + jj)               # B_k
        kk, ii = np.meshgrid(np.arange(N), np.arange(n), indexing="ij")
        seg(r + kk * n + ii, (kk + 1) * n + ii, -1.0)        # -x_{k+1}
        r += n * N
        self._r_u = r
        seg(r + np.arange(nu), nx + np.arange(nu), 1.0)      # u bounds
        r += nu
        self._r_gen = r
        if ng:
            kk, ii, jj = np.meshgrid(np.arange(N + 1), np.arange(ng), np.arange(n), indexing="ij")
            seg(r + kk * ng + ii, kk * n + jj)               # G_k
            kk, ii, jj = np.meshgrid(np.arange(N), np.arange(ng), np.arange(m), indexing="ij")
            seg(r + kk * ng + ii, nx + kk * m + jj)          # H_k
            sl = np.flatnonzero(np.array(g_sign) != 0)
            kk, ii = np.meshgrid(np.arange(N + 1), sl, indexing="ij")
            seg(r + kk * ng + ii, self._isl + kk * ns + slack_of[self._g_row[ii]],
                np.array(g_sign)[ii])
        r += ng * (N + 1)
        self._r_sl = r
        seg(r + np.arange(nsl), self._isl + np.arange(nsl), 1.0)   # s >= 0
        r += nsl
        self.n_rows, self._ng = r, ng

        rows, cols = np.concatenate(rows), np.concatenate(cols)
        marker = sp.coo_matrix((np.arange(1, len(rows) + 1, dtype=float), (rows, cols)),
                               shape=(r, self.nz)).tocsc()
        self._perm = marker.data.astype(int) - 1
        self._indices, self._indptr = marker.indices, marker.indptr

        self.settings = dict(verbose=False, eps_abs=1e-5, eps_rel=1e-5,
                             max_iter=20000, polishing=False)
        self.settings.update(osqp_settings)
        self._solver = None
        self._z = None

    def _matrix_data(self, A, B, G, H):
        """Constraint matrix values, in OSQP's (CSC) order."""
        gen = [G[:, self._g_row, :], H[:, self._g_row, :]] if self._ng else []
        src = iter([A, B] + gen)
        vals = [np.ravel(next(src)) if f is None else np.ravel(f) for f in self._fixed]
        return np.concatenate(vals)[self._perm]

    def solve(self, x_init, A, B, c=None, xr=None, ur=None, u_lo=None, u_hi=None,
              G=None, H=None, lo=None, hi=None, shift=True):
        """Solve from x_init with the given model and constraints.

        A (N, n, n), B (N, n, m), c (N, n): the model, one per step (a single
        (n, n) / (n, m) / (n,) is repeated over the horizon).
        xr (N+1, n), ur (N, m): references (default zero).
        u_lo, u_hi: (N, m) or (m,);  G (N+1, n_con, n), H (N, n_con, m),
        lo, hi (N+1, n_con): the general rows, if n_con > 0.

        shift: warm-start from the previous solution shifted by one step (a
        new control step); False re-uses it as is (another iteration at the
        same time step).

        Returns (U, X, info): U (N, m), X (N+1, n) the optimal plan, and info
        with the OSQP status, iterations, the largest slack, and
        solve_time [s], the wall time of the data update (which refactors
        the KKT matrix) plus the solve.
        """
        n, m, N, nc = self.n, self.m, self.N, self.n_con
        rep = lambda M, shape: np.broadcast_to(np.asarray(M, float), shape)
        A, B = rep(A, (N, n, n)), rep(B, (N, n, m))
        c = rep(0.0 if c is None else c, (N, n))
        xr = rep(0.0 if xr is None else xr, (N + 1, n))
        ur = rep(0.0 if ur is None else ur, (N, m))
        u_lo = rep(-np.inf if u_lo is None else u_lo, (N, m))
        u_hi = rep(np.inf if u_hi is None else u_hi, (N, m))
        if nc:
            G, H = rep(G, (N + 1, nc, n)), rep(H, (N, nc, m))
            lo, hi = rep(lo, (N + 1, nc)), rep(hi, (N + 1, nc))

        Wx = np.concatenate([np.repeat(self.Q[None], N, 0), self.P_N[None]])
        q = np.concatenate([-2 * np.einsum("kij,kj->ki", Wx, xr).ravel(),
                            -2 * (ur @ self.R.T).ravel(), self._q_slack])
        l, u = np.empty(self.n_rows), np.empty(self.n_rows)
        l[:n] = u[:n] = x_init
        l[self._r_dyn:self._r_u] = u[self._r_dyn:self._r_u] = -c.ravel()
        l[self._r_u:self._r_gen], u[self._r_u:self._r_gen] = u_lo.ravel(), u_hi.ravel()
        if self._ng:
            lo_e, hi_e = lo[:, self._g_row], hi[:, self._g_row]
            l[self._r_gen:self._r_sl] = np.where(self._g_lower, lo_e, -np.inf).ravel()
            u[self._r_gen:self._r_sl] = np.where(self._g_upper, hi_e, np.inf).ravel()
        l[self._r_sl:], u[self._r_sl:] = 0.0, np.inf
        Ax = self._matrix_data(A, B, G, H)

        t0 = time.perf_counter()
        if self._solver is None:
            self._solver = osqp.OSQP()
            Aqp = sp.csc_matrix((Ax, self._indices, self._indptr),
                                shape=(self.n_rows, self.nz))
            self._solver.setup(self._P, q, Aqp, l, u, **self.settings)
        else:
            self._solver.update(q=q, l=l, u=u, Ax=Ax)
            if shift:
                self._solver.warm_start(x=self._shifted())
        res = self._solver.solve(raise_error=False)
        solve_time = time.perf_counter() - t0

        z = res.x
        if z is None or not np.all(np.isfinite(z)):
            raise RuntimeError(f"OSQP: {res.info.status}")
        self._z = z
        X = z[:n * (N + 1)].reshape(N + 1, n)
        U = z[self._iu:self._isl].reshape(N, m)
        slack = z[self._isl:]
        info = dict(status=res.info.status, iterations=res.info.iter,
                    max_slack=float(slack.max()) if len(slack) else 0.0,
                    solve_time=solve_time)
        return U, X, info

    def _shifted(self):
        """The previous solution, one step later (last step repeated)."""
        n, m, N = self.n, self.m, self.N
        z = self._z
        X = z[:n * (N + 1)].reshape(N + 1, n)
        U = z[self._iu:self._isl].reshape(N, m)
        S = z[self._isl:].reshape(N + 1, -1)
        sh = lambda M: np.concatenate([M[1:], M[-1:]])
        return np.concatenate([sh(X).ravel(), sh(U).ravel(), sh(S).ravel()])


def _fd_jacobian(fun, z, eps=1e-6):
    f0 = np.asarray(fun(z))
    J = np.empty((f0.size, z.size))
    for i in range(z.size):
        dz = np.zeros(z.size)
        dz[i] = eps
        J[:, i] = (np.asarray(fun(z + dz)) - np.asarray(fun(z - dz))) / (2 * eps)
    return J


def ilqr(step, running_cost, x0, U, terminal_cost=None, u_lo=None, u_hi=None,
         max_iter=200, tol=1e-6, mu0=1e-3, mu_max=1e8):
    """Iterative LQR for x_{k+1} = step(x_k, u_k), cost sum l(x_k, u_k) + g(x_N).

    Each iteration linearizes the dynamics and expands the cost to second
    order about the current trajectory (finite differences), runs the
    Riccati recursion backward with the time-varying A_k = df/dx, B_k = df/du
    (Refrain B, along a path instead of at a point), then rolls the new
    policy u_k = u_k + alpha d_k + K_k (x_k - x_k_old) forward on the TRUE
    dynamics. Two safeguards for when the linearization lies:
      - Levenberg-Marquardt: Q_uu + mu I in the gains (mu grows on failure,
        shrinks on success); the value update uses the unregularized terms
      - line search on alpha in (1, 1/2, 1/4, ...): accept only if J drops
    Converges to a LOCAL minimum, the one the initial U leads to.

    Returns (X, U, J, history): history has one entry per iteration,
    (J, X, accepted).
    """
    U = np.array(U, dtype=float)
    N, m = U.shape
    n = len(x0)
    g = terminal_cost if terminal_cost is not None else (lambda x: 0.0)
    clip = (lambda u: u) if u_lo is None else (lambda u: np.clip(u, u_lo, u_hi))

    def roll(U):
        X = [np.asarray(x0, float)]
        for u in U:
            X.append(step(X[-1], u))
        return np.array(X)

    def cost(X, U):
        return sum(running_cost(x, u) for x, u in zip(X[:-1], U)) + g(X[-1])

    X = roll(U)
    J = cost(X, U)
    mu = mu0
    history = [(J, X, True)]
    for _ in range(max_iter):
        # expansions along the trajectory
        F, lz, lzz = [], [], []
        for x, u in zip(X[:-1], U):
            z = np.r_[x, u]
            F.append(_fd_jacobian(lambda zz: step(zz[:n], zz[n:]), z))
            lzf = lambda zz: running_cost(zz[:n], zz[n:])
            lz.append(_fd_jacobian(lambda zz: [lzf(zz)], z, 1e-5)[0])
            H = _fd_jacobian(lambda zz: _fd_jacobian(lambda w: [lzf(w)], zz, 1e-5)[0], z, 1e-4)
            lzz.append(0.5 * (H + H.T))
        gx = _fd_jacobian(lambda xx: [g(xx)], X[-1], 1e-5)[0]
        Hg = _fd_jacobian(lambda xx: _fd_jacobian(lambda w: [g(w)], xx, 1e-5)[0], X[-1], 1e-4)
        gxx = 0.5 * (Hg + Hg.T)

        # backward pass; raise mu until every Q_uu + mu I is positive definite
        while True:
            Vx, Vxx = gx, gxx
            d, K = np.zeros((N, m)), np.zeros((N, m, n))
            ok = True
            for k in range(N - 1, -1, -1):
                Ak, Bk = F[k][:, :n], F[k][:, n:]
                Qx = lz[k][:n] + Ak.T @ Vx
                Qu = lz[k][n:] + Bk.T @ Vx
                Qxx = lzz[k][:n, :n] + Ak.T @ Vxx @ Ak
                Quu = lzz[k][n:, n:] + Bk.T @ Vxx @ Bk
                Qux = lzz[k][n:, :n] + Bk.T @ Vxx @ Ak
                Quu_r = Quu + mu * np.eye(m)
                try:
                    np.linalg.cholesky(Quu_r)
                except np.linalg.LinAlgError:
                    ok = False
                    break
                d[k] = -np.linalg.solve(Quu_r, Qu)
                K[k] = -np.linalg.solve(Quu_r, Qux)
                Vx = Qx + K[k].T @ Quu @ d[k] + K[k].T @ Qu + Qux.T @ d[k]
                Vxx = Qxx + K[k].T @ Quu @ K[k] + K[k].T @ Qux + Qux.T @ K[k]
                Vxx = 0.5 * (Vxx + Vxx.T)
            if ok:
                break
            mu *= 10
            if mu > mu_max:
                return X, U, J, history

        # forward pass on the true dynamics, with a line search
        for alpha in (1.0, 0.5, 0.25, 0.1, 0.05, 0.01):
            Xn, Un = [X[0]], []
            for k in range(N):
                Un.append(clip(U[k] + alpha * d[k] + K[k] @ (Xn[-1] - X[k])))
                Xn.append(step(Xn[-1], Un[-1]))
            Xn, Un = np.array(Xn), np.array(Un)
            Jn = cost(Xn, Un)
            if Jn < J:
                break
        if Jn < J:
            dJ = J - Jn
            X, U, J = Xn, Un, Jn
            mu = max(mu / 3, 1e-6)
            history.append((J, X, True))
            if dJ < tol * max(1.0, abs(J)):
                break
        else:
            history.append((J, X, False))
            mu *= 10
            if mu > mu_max:
                break
    return X, U, J, history


def mppi(step, cost, x0, U, sigma, lam, n_samples, rng, terminal_cost=None,
         u_lo=None, u_hi=None, gamma=0.0, keep_rollouts=False, ess_frac=None):
    """One iteration of MPPI (Williams, Aldrich & Theodorou 2017).

        1. sample eps_k ~ N(0, diag(sigma^2)), k = 1..K, one per step of U
        2. roll out V_k = U + eps_k (clipped to the input limits) on the model
        3. score S_k = sum_t cost(x_t, v_t) + terminal_cost(x_N)
        4. weight w_k = exp(-(S_k - min S) / lam) / sum
        5. average  U <- U + sum_k w_k eps_k

    Only cost VALUES are used: no derivative of the model or of the cost,
    so a cost that is flat with jumps (a crash) is as good as a smooth one.
    The weights are the self-normalized importance weights of the optimal
    path distribution q*(V) ~ p(V) exp(-S(V)/lam) under samples from p, and
    the update is its mean.

    step(X, U)      batched model: X (K, n), U (K, m) -> next X (K, n)
    cost(X, U)      batched running cost per step (include dt): -> (K,)
    terminal_cost   batched g(X): -> (K,), optional
    U               current plan (N, m); sigma (m,): noise per input
    gamma           weight of the term gamma * sum_t U_t' Sigma^-1 eps_t that
                    the theory adds to S_k when sampling around U instead of
                    around zero (gamma = lam). 0: drop it, and put an
                    explicit control cost in `cost` instead.
    ess_frac        if given, lam is ignored and chosen anew at every call
                    (bisection on log lam) so that the effective sample size
                    is ess_frac * K: the temperature set relative to the
                    spread of this call's costs and to K
    Clipping: eps is replaced by the perturbation actually applied.

    Returns (U_new, info), info = dict(S, w, ess, eps, lam, X): rollout costs,
    weights, effective sample size 1 / sum w^2 in [1, K], the perturbations,
    the temperature used, and the rollout states (K, N+1, n) if keep_rollouts.
    """
    U = np.asarray(U, dtype=float)
    N, m = U.shape
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (m,))
    eps = rng.standard_normal((n_samples, N, m)) * sigma
    V = U + eps
    if u_lo is not None:
        V = np.clip(V, u_lo, u_hi)
    eps = V - U
    X = np.repeat(np.asarray(x0, dtype=float)[None], n_samples, axis=0)
    Xs = [X] if keep_rollouts else None
    S = np.zeros(n_samples)
    for t in range(N):
        S += cost(X, V[:, t])
        X = step(X, V[:, t])
        if keep_rollouts:
            Xs.append(X)
    if terminal_cost is not None:
        S += terminal_cost(X)
    if gamma:
        S += gamma * np.einsum("nm,knm->k", U / sigma ** 2, eps)
    S = np.where(np.isfinite(S), S, np.inf)
    dS = S - S.min()

    def weights(lam):
        w = np.exp(-dS / lam)
        return w / w.sum()

    if ess_frac is not None:
        target = max(1.0, ess_frac * n_samples)
        lo, hi = -12.0, 12.0                    # log lam
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            w = weights(np.exp(mid))
            lo, hi = (mid, hi) if 1.0 / np.sum(w ** 2) < target else (lo, mid)
        lam = np.exp(hi)
    w = weights(lam)
    info = dict(S=S, w=w, ess=1.0 / np.sum(w ** 2), eps=eps, lam=lam,
                X=np.stack(Xs, axis=1) if keep_rollouts else None)
    return U + np.einsum("k,knm->nm", w, eps), info


class MPPI:
    """mppi in a receding horizon, one iteration per control step.

        ctrl = MPPI(step, cost, N, m, sigma, lam, K, seed=0)
        u = ctrl(x)            # every control period

    On the first call it iterates n_warm times from the same state before
    returning (the car waits on the grid while the plan converges: a cold
    plan of zeros rarely contains a sample that makes the first turn).
    After each call the plan is shifted one step (the last input repeated):
    that is the warm start of the next call. ess and solve times are logged.
    Remaining keyword arguments go to mppi.
    """

    def __init__(self, step, cost, N, m, sigma, lam, n_samples, seed=0,
                 n_warm=10, U0=None, **kw):
        self.step, self.cost = step, cost
        self.sigma, self.lam, self.K = sigma, lam, n_samples
        self.rng = np.random.default_rng(seed)
        self.U = np.zeros((N, m)) if U0 is None else np.array(U0, dtype=float)
        self.n_warm, self.kw = n_warm, kw
        self.started = False
        self.ess, self.lams, self.solve_times, self.last = [], [], [], None

    def iterate(self, x):
        self.U, self.last = mppi(self.step, self.cost, x, self.U, self.sigma,
                                 self.lam, self.K, self.rng, **self.kw)
        return self.last

    def __call__(self, x):
        if not self.started:
            for _ in range(self.n_warm):
                self.iterate(x)
            self.started = True
        t0 = time.perf_counter()
        info = self.iterate(x)
        u0 = self.U[0].copy()
        self.U = np.r_[self.U[1:], self.U[-1:]]
        self.solve_times.append(time.perf_counter() - t0)
        self.ess.append(info["ess"])
        self.lams.append(info["lam"])
        return u0

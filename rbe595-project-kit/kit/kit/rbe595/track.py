"""Shared track geometry for RBE 595 (second half).

Reference paths are arrays with one row per sample and columns
(x, y, theta, kappa, s): position, heading, curvature, arc length.

Paths
    straight            a straight line along +x
    hairpin             straight, 180-degree left turn of radius R, straight back
    chicane             straight, an S-bend with smooth curvature, straight

Queries
    path_errors         path-frame errors (e_y, e_psi) of a pose, and the
                        reference sample they refer to
    PathQuery           the same for a whole batch of poses at once (the
                        states of a thousand rollouts), by a KD-tree
    PathGrid            the same answers, precomputed once on a 1 cm grid and
                        looked up: about 18 times faster per lookup
    curvature_at        kappa(s), interpolated
    walls               the two boundaries at a lateral offset +-w, for plots

Closed tracks (the project's)
    Loop                a closed centerline and its width, with s wrapping
                        around: the same queries, plus the lap bookkeeping
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree


def _stack(x, y, theta, kappa):
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    return np.column_stack([x, y, theta, kappa, s])


def straight(length, y=0.0, ds=0.005):
    """Straight line from (0, y) along +x."""
    n = int(round(length / ds)) + 1
    x = np.linspace(0.0, length, n)
    return _stack(x, np.full(n, y), np.zeros(n), np.zeros(n))


def hairpin(R, entry=3.0, exit=3.0, ds=0.005):
    """Straight along +x for `entry` m, a left U-turn of radius R, then back.

    The turn is centred at (entry, R); the return straight runs along y = 2R
    towards -x. Curvature jumps 0 -> 1/R -> 0, as on a track built from
    straights and arcs.
    """
    n1 = int(round(entry / ds))
    x1 = np.linspace(0.0, entry, n1, endpoint=False)
    n2 = int(round(np.pi * R / ds))
    a = np.linspace(0.0, np.pi, n2, endpoint=False)
    n3 = int(round(exit / ds)) + 1
    x3 = np.linspace(entry, entry - exit, n3)
    x = np.concatenate([x1, entry + R * np.sin(a), x3])
    y = np.concatenate([np.zeros(n1), R - R * np.cos(a), np.full(n3, 2 * R)])
    theta = np.concatenate([np.zeros(n1), a, np.full(n3, np.pi)])
    kappa = np.concatenate([np.zeros(n1), np.full(n2, 1.0 / R), np.zeros(n3)])
    return _stack(x, y, theta, kappa)


def chicane(entry=1.0, length=3.0, kappa_max=2.0, exit=2.0, ds=0.005):
    """Straight for `entry` m, an S-bend over `length` m, straight for `exit` m.

    In the bend, kappa = kappa_max sin(2 pi u) with u running from 0 to 1:
    left, then right, tightest radius 1 / kappa_max, back on the original
    heading. Unlike hairpin, curvature never jumps. Gradient-based solvers
    differentiate through kappa(s), and a finite difference across a jump
    is enormous.
    """
    s = np.arange(0.0, entry + length + exit + ds / 2, ds)
    u = (s - entry) / length
    kappa = np.where((u > 0) & (u < 1), kappa_max * np.sin(2 * np.pi * u), 0.0)
    theta = np.concatenate([[0.0], np.cumsum(kappa[:-1] * ds)])
    x = np.concatenate([[0.0], np.cumsum(np.cos(theta[:-1]) * ds)])
    y = np.concatenate([[0.0], np.cumsum(np.sin(theta[:-1]) * ds)])
    return _stack(x, y, theta, kappa)


def curvature_at(path, s):
    """Curvature at arc length s (scalar or array), linearly interpolated."""
    return np.interp(s, path[:, 4], path[:, 3])


def walls(path, w):
    """Left and right boundaries at lateral offset +-w, as (n, 2) polylines."""
    nx, ny = -np.sin(path[:, 2]), np.cos(path[:, 2])
    left = np.column_stack([path[:, 0] + w * nx, path[:, 1] + w * ny])
    right = np.column_stack([path[:, 0] - w * nx, path[:, 1] - w * ny])
    return left, right


def path_errors(pose, path, i_prev=None, window=200):
    """Path-frame errors of pose = (px, py, theta, ...) from `path`.

    Returns (e_y, e_psi, i): lateral offset (positive to the left of the
    path), heading error wrapped to (-pi, pi], and the index of the closest
    reference sample.

    With i_prev, the search is restricted to the `window` samples after
    i_prev. Without it, a global nearest-point search can jump across a
    hairpin's spine to the opposite straight.
    """
    lo = 0 if i_prev is None else i_prev
    hi = len(path) if i_prev is None else min(len(path), i_prev + window)
    seg = path[lo:hi]
    i = lo + int(np.argmin(np.hypot(seg[:, 0] - pose[0], seg[:, 1] - pose[1])))
    th = path[i, 2]
    dx, dy = pose[0] - path[i, 0], pose[1] - path[i, 1]
    e_y = -np.sin(th) * dx + np.cos(th) * dy
    e_psi = (pose[2] - th + np.pi) % (2 * np.pi) - np.pi
    return e_y, e_psi, i


class PathQuery:
    """path_errors for a batch of positions: q = PathQuery(path); q(px, py).

    Returns (e_y, s): lateral offset (positive to the left) and the arc
    length of the closest reference sample, shaped like px. Global nearest
    point, exactly as path_errors without i_prev, so it shares its caveat:
    on a track whose parts come close to each other (a hairpin's two
    straights) the nearest point can jump to the wrong part. A cost built
    on it can then be fooled, and a sampling-based controller will find out.
    """

    def __init__(self, path):
        self.path = path
        self.tree = cKDTree(path[:, :2])

    def __call__(self, px, py):
        px, py = np.asarray(px, dtype=float), np.asarray(py, dtype=float)
        _, i = self.tree.query(np.stack([px, py], axis=-1))
        th = self.path[i, 2]
        dx, dy = px - self.path[i, 0], py - self.path[i, 1]
        return -np.sin(th) * dx + np.cos(th) * dy, self.path[i, 4]


class PathGrid:
    """PathQuery's answers, precomputed on a grid: q = PathGrid(path); q(px, py).

    Evaluates (e_y, s) once at every node of a regular grid of spacing h
    covering the path plus a margin `pad`, then answers each query by
    bilinear interpolation between the four surrounding nodes. Measured on the
    lectures' chicane (L12): built in 0.4 s (6 MB at h = 1 cm); 20,000
    lookups in 1.5 ms against 28 ms for the KD-tree search; e_y within
    0.01 cm of PathQuery's near the track. A sampling-based controller spends
    about half of each step in the cost's nearest-point search, so this
    halves its time per step. (AutoRally's MPPI did the same: its cost was a
    precomputed cost map.)

    query    the exact batch query to tabulate, default PathQuery(path); for a
             closed track pass loop.query (and path=loop.path)

    Positions outside the grid are clamped to its border. Where the exact
    answer jumps (the nearest point switching to another part of the track,
    far from the centerline, or s wrapping at a Loop's start line), the
    interpolated value is meaningless within one cell of the jump: use e_y
    near the track, as costs do, not s across a start line.
    """

    def __init__(self, path, h=0.01, pad=1.0, query=None):
        query = PathQuery(path) if query is None else query
        self.h = float(h)
        self.x0, self.y0 = path[:, 0].min() - pad, path[:, 1].min() - pad
        self.nx = int(np.ceil((path[:, 0].max() + pad - self.x0) / h)) + 2
        self.ny = int(np.ceil((path[:, 1].max() + pad - self.y0) / h)) + 2
        gx, gy = np.meshgrid(self.x0 + h * np.arange(self.nx),
                             self.y0 + h * np.arange(self.ny), indexing="ij")
        self.ey, self.s = query(gx, gy)

    def __call__(self, px, py):
        fx = np.clip((np.asarray(px, dtype=float) - self.x0) / self.h, 0.0, self.nx - 1.001)
        fy = np.clip((np.asarray(py, dtype=float) - self.y0) / self.h, 0.0, self.ny - 1.001)
        i, j = fx.astype(int), fy.astype(int)
        ax, ay = fx - i, fy - j

        def lerp(g):
            return ((1 - ax) * (1 - ay) * g[i, j] + ax * (1 - ay) * g[i + 1, j]
                    + (1 - ax) * ay * g[i, j + 1] + ax * ay * g[i + 1, j + 1])
        return lerp(self.ey), lerp(self.s)


class Loop:
    """A closed track: the centerline of a loop, and the track's width.

        loop = Loop(points, width)

    fits a periodic cubic spline through the points (x, y), in order, and
    resamples it every ~ds meters of arc length. The car drives in the order
    of the points. s = 0 at the first point (the start line) and s grows to
    `length`, where the loop closes: s and s + length are the same place, and
    every query below accepts any s. e_y is positive to the left, as for the
    open paths.

    path     one lap, columns (x, y, theta, kappa, s), s in [0, length);
             theta is continuous along the lap
    length   one lap [m];  width  wall to wall [m]

    Loop.smoothed(points, width, harmonics) first keeps only the lowest
    Fourier harmonics of the points: the way to smooth a centerline traced
    from a map.
    """

    def __init__(self, points, width, ds=0.01):
        p = np.asarray(points, dtype=float)
        if np.hypot(*(p[0] - p[-1])) < 1e-9:
            p = p[:-1]
        closed = np.vstack([p, p[:1]])
        t = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))])
        spl = CubicSpline(t, closed, bc_type="periodic")
        tt = np.linspace(0.0, t[-1], int(t[-1] / (ds / 20)) + 2)
        speed = np.hypot(*spl(tt, 1).T)
        arc = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(tt))])
        self.length = float(arc[-1])
        n = int(round(self.length / ds))
        s = np.arange(n) * (self.length / n)
        tu = np.interp(s, arc, tt)
        xy, d1, d2 = spl(tu), spl(tu, 1), spl(tu, 2)
        theta = np.unwrap(np.arctan2(d1[:, 1], d1[:, 0]))
        kappa = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(*d1.T) ** 3
        self.path = np.column_stack([xy, theta, kappa, s])
        self.width, self.ds, self.n = float(width), self.length / n, n
        self.turns = int(round((theta[-1] - theta[0]) / (2 * np.pi)))
        # the same tables with the closing sample appended, for interpolation
        self._s = np.append(s, self.length)
        self._tab = np.vstack([self.path[:, :4],
                               [*xy[0], theta[0] + 2 * np.pi * self.turns, kappa[0]]])
        self._tree = cKDTree(xy)

    @classmethod
    def smoothed(cls, points, width, harmonics, ds=0.01):
        """A Loop through `points` low-passed to `harmonics` Fourier harmonics."""
        raw = cls(points, width, ds)
        z = np.fft.fft(raw.path[:, 0] + 1j * raw.path[:, 1])
        k = np.fft.fftfreq(raw.n, 1.0 / raw.n)
        z[np.abs(k) > harmonics] = 0.0
        z = np.fft.ifft(z)
        step = max(1, raw.n // (8 * harmonics + 16))
        return cls(np.column_stack([z.real, z.imag])[::step], width, ds)

    # -- lookups along the loop ---------------------------------------------

    def wrap(self, s):
        """s folded into [0, length)."""
        return np.mod(s, self.length)

    def kappa(self, s):
        """Curvature at arc length s (any s, scalar or array)."""
        return np.interp(self.wrap(s), self._s, self._tab[:, 3])

    def pose(self, s):
        """(x, y, theta) of the centerline at arc length s (any s)."""
        sw = self.wrap(s)
        x, y, th = (np.interp(sw, self._s, self._tab[:, j]) for j in range(3))
        return x, y, th + 2 * np.pi * self.turns * np.floor_divide(s, self.length)

    def walls(self):
        """Left and right walls, as closed (n + 1, 2) polylines."""
        left, right = walls(self.path, self.width / 2)
        return np.vstack([left, left[:1]]), np.vstack([right, right[:1]])

    def unrolled(self, laps):
        """`laps` laps end to end as one open path (x, y, theta, kappa, s):
        for code written for open paths, such as Homework 8's LateralMPC."""
        k = np.repeat(np.arange(laps), self.n)
        p = np.tile(self.path, (laps, 1))
        p[:, 2] += 2 * np.pi * self.turns * k
        p[:, 4] += self.length * k
        end = np.append(self._tab[-1], laps * self.length)
        end[2] += 2 * np.pi * self.turns * (laps - 1)
        return np.vstack([p, end])

    # -- where is a car? ------------------------------------------------------

    def nearest(self, px, py, i=None, ahead=150, behind=50):
        """Index of the centerline sample closest to (px, py).

        With a previous index i, only the samples from `behind` before it to
        `ahead` after it are searched (wrapping around the start line), so the
        answer cannot jump to a neighboring part of the track. If even the best
        of those is more than one track width away, the car has been moved:
        search the whole loop."""
        if i is not None:
            idx = np.arange(i - behind, i + ahead + 1) % self.n
            d = np.hypot(self.path[idx, 0] - px, self.path[idx, 1] - py)
            j = int(np.argmin(d))
            if d[j] <= self.width:
                return int(idx[j])
        return int(self._tree.query([px, py])[1])

    def errors(self, pose, i=None):
        """Path-frame errors of pose = (px, py, theta, ...).

        Returns (e_y, e_psi, s, i): lateral offset (positive to the left),
        heading error in (-pi, pi], the arc length of the car's projection on
        the centerline (in [0, length)), and the sample index to pass back as
        i at the next call."""
        i = self.nearest(pose[0], pose[1], i)
        x, y, th = self.path[i, :3]
        dx, dy = pose[0] - x, pose[1] - y
        e_y = -np.sin(th) * dx + np.cos(th) * dy
        e_psi = (pose[2] - th + np.pi) % (2 * np.pi) - np.pi
        s = self.wrap(self.path[i, 4] + np.cos(th) * dx + np.sin(th) * dy)
        return float(e_y), float(e_psi), float(s), i

    def query(self, px, py):
        """(e_y, s) for a batch of positions: global nearest sample, as
        PathQuery, with PathQuery's caveat where parts of the track come close."""
        px, py = np.asarray(px, dtype=float), np.asarray(py, dtype=float)
        _, i = self._tree.query(np.stack([px, py], axis=-1))
        th = self.path[i, 2]
        dx, dy = px - self.path[i, 0], py - self.path[i, 1]
        return -np.sin(th) * dx + np.cos(th) * dy, self.path[i, 4]


class LapCounter:
    """Turns the loop's s, which wraps at the start line, into the distance
    driven since the start, which does not: s_total = laps * length + s.

    update(s) takes the wrapped s of each new estimate. A jump of more than
    half a lap is read as crossing the start line (forward or backward)."""

    def __init__(self, loop, s0=0.0):
        self.loop, self.laps, self.s = loop, 0, float(s0)

    def update(self, s):
        half = self.loop.length / 2
        if s - self.s < -half:
            self.laps += 1
        elif s - self.s > half:
            self.laps -= 1
        self.s = float(s)
        return self.laps * self.loop.length + self.s

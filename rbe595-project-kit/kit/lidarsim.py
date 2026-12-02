"""A simulated LiDAR in a simulated room: the test bench for the mapping.
Provided; you do not need it for the project.

    room = demo_room()
    lidar = SimLidar(car.lidar)
    scans, truth = simulate_drive(track, room, car, lidar, laps=3, speed=0.5)

The LiDAR is the Evo's, as measured on racer-1-1: 360 beams 1 deg apart,
about 7.3 scans per second, 0.15 to 12 m, a few mm of noise, some beams with
no return, and a sector behind-left of the car that the car itself blocks.
A scan takes about 0.135 s, and the car keeps moving meanwhile: each beam is
cast from where the LiDAR was when that beam was measured, as on the car.

The scans are link.Scan objects, exactly what the car sends, so the mapping
cannot tell them from real ones; but here the truth is known.
"""

import numpy as np

from link import Scan
from worlds import SimWorld


class Room:
    """Walls and furniture as line segments (m, 4): x0, y0, x1, y1."""

    def __init__(self, segments):
        self.seg = np.asarray(segments, float).reshape(-1, 4)

    @staticmethod
    def rect(x0, y0, x1, y1):
        return [[x0, y0, x1, y0], [x1, y0, x1, y1], [x1, y1, x0, y1], [x0, y1, x0, y0]]

    def cast(self, ox, oy, angles):
        """Range along each ray from (ox, oy) (arrays like angles); inf if none."""
        dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]
        ox, oy = np.broadcast_to(ox, angles.shape)[:, None], np.broadcast_to(oy, angles.shape)[:, None]
        x0, y0, x1, y1 = (self.seg[:, k][None, :] for k in range(4))
        ex, ey = x1 - x0, y1 - y0
        den = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((x0 - ox) * ey - (y0 - oy) * ex) / den      # along the ray
            u = ((x0 - ox) * dy - (y0 - oy) * dx) / den      # along the segment
        hit = (np.abs(den) > 1e-12) & (t > 1e-6) & (u >= 0) & (u <= 1)
        return np.where(hit, t, np.inf).min(axis=1)

    def distance(self, p):
        """Distance from each point (n, 2) to the nearest segment."""
        p = np.atleast_2d(p)[:, None, :]
        a, b = self.seg[None, :, :2], self.seg[None, :, 2:]
        ab = b - a
        u = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
        return np.hypot(*(a + u[..., None] * ab - p).transpose(2, 0, 1)).min(axis=1)


def demo_room(track=None, margin=1.3, seed=1):
    """A furnished room around a track: four walls, a sofa, cabinets, a table
    with legs, chair legs. Not symmetric, like a real room."""
    rng = np.random.default_rng(seed)
    if track is None:
        lo, hi = np.array([-2.5, -1.5]), np.array([5.5, 4.5])
    else:
        xy = track.path[:, :2]
        lo, hi = xy.min(0) - margin - track.width / 2, xy.max(0) + margin + track.width / 2
    (x0, y0), (x1, y1) = lo, hi
    seg = []
    seg += Room.rect(x0, y0, x1, y1)                                   # the walls
    seg += [[x0 + 1.0, y0, x0 + 1.0, y0 + 0.3], [x0 + 1.9, y0, x0 + 1.9, y0 + 0.3]]  # door frame
    seg += Room.rect(x1 - 0.9, y0 + 0.6, x1 - 0.05, y0 + 2.4)          # sofa
    seg += Room.rect(x0 + 0.05, y1 - 0.5, x0 + 1.6, y1 - 0.05)         # cabinet
    seg += Room.rect(x1 - 2.6, y1 - 0.45, x1 - 1.2, y1 - 0.05)         # dresser
    for cx, cy in [(x0 + 0.4, y0 + 1.2), (x0 + 0.4, y0 + 2.0)]:        # chair legs
        seg += Room.rect(cx - 0.02, cy - 0.02, cx + 0.02, cy + 0.02)
    for cx, cy in [(x0 + 0.3, y1 - 1.0), (x0 + 0.3, y1 - 1.8),         # table legs
                   (x0 + 1.1, y1 - 1.0), (x0 + 1.1, y1 - 1.8)]:
        seg += Room.rect(cx - 0.03, cy - 0.03, cx + 0.03, cy + 0.03)
    seg += Room.rect(x1 - 0.35, y1 - 1.3, x1 - 0.05, y1 - 1.0)         # bin
    room = Room(seg)
    room.bounds = (lo, hi)
    room.rng = rng
    return room


class SimLidar:
    """The LiDAR, mounted on the car as `mount` says (the car file's lidar
    entry: x, y, yaw_deg). Angles in its own frame are those the car sends."""

    def __init__(self, mount, rate=7.3, beams=360, sigma=0.004, dropout=0.04,
                 range_min=0.15, range_max=12.0, blind_deg=(105.0, 202.0), order=+1,
                 seed=0):
        self.mount = mount
        self.rate, self.n = rate, beams
        self.scan_time = 0.135
        self.sigma, self.dropout = sigma, dropout
        self.range_min, self.range_max = range_min, range_max
        self.blind = np.radians(blind_deg)            # in the CAR's frame, counterclockwise
        self.order = order                            # +1: beams measured in index order
        self.rng = np.random.default_rng(seed)
        inc = 2 * np.pi / beams
        self.angles = -np.pi + inc * np.arange(1, beams + 1)
        self.room = None                              # set by simulate_drive

    def scan(self, seq, t_end, pose_at):
        """The scan that ends at t_end. pose_at(t) -> (px, py, theta) of the
        rear axle at time t."""
        m = self.mount
        frac = np.arange(self.n) / (self.n - 1)
        if self.order < 0:
            frac = frac[::-1]
        tb = t_end - self.scan_time + frac * self.scan_time
        px, py, th = pose_at(tb)
        yaw = np.radians(m["yaw_deg"])
        lx = px + m["x"] * np.cos(th) - m["y"] * np.sin(th)
        ly = py + m["x"] * np.sin(th) + m["y"] * np.cos(th)
        world = th + yaw + self.angles
        r = self.room.cast(lx, ly, world)
        car_angle = (yaw + self.angles - self.blind[0]) % (2 * np.pi)
        blocked = car_angle < (self.blind[1] - self.blind[0])
        r = r + self.rng.normal(0, self.sigma, self.n)
        bad = (blocked | (r < self.range_min) | (r > self.range_max)
               | (self.rng.random(self.n) < self.dropout) | ~np.isfinite(r))
        r[bad] = np.nan
        return Scan(seq, t_end, self.scan_time, self.angles.copy(), r, t_end)


def simulate_drive(track, room, car, lidar, laps=3, speed=0.5, seed=0, controller=None,
                   rest=1.0):
    """Park for `rest` seconds in the start box (as a student does before
    pressing Enter), then drive `laps` laps of `track` with pure pursuit in
    the sim world, scanning `room` all along. Returns (scans, truth): truth is
    an (n, 4) array of (t, px, py, theta) of the rear axle, every 5 ms."""
    import importlib.util
    import pathlib
    lidar.room = room
    world = SimWorld(track, car, gray=False, seed=seed)
    if controller is None:
        spec = importlib.util.spec_from_file_location(
            "pure_pursuit", pathlib.Path(__file__).resolve().parent / "controllers" / "pure_pursuit.py")
        pp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pp)
        controller = pp.make(track, car, {"speed": speed, "dt": 0.1})
    from actuation import Actuation
    act = Actuation(car, 0.1, v_max=speed * 1.5)
    world.reset()
    ts, xs = [0.0], [world.truth()[:3]]
    while world.t < rest - 1e-9:                      # parked in the start box
        world.act(0.0, 0.0)
        ts.append(world.t)
        xs.append(world.truth()[:3])
    s, x_prev = 0.0, world.truth()
    t_stop = None
    while True:
        x = world.truth()
        s += float(np.hypot(*(x[:2] - x_prev[:2])))
        x_prev = x
        if s >= laps * track.length and t_stop is None:
            t_stop = world.t
        if t_stop is not None and world.t > t_stop + 1.0:
            break
        delta, a = controller.act(x[:4], s)
        if t_stop is not None:
            a = -car.a_max
        steer, throttle = act(delta, a, x[3])
        world.act(steer, throttle)
        n = int(round(0.1 / 0.005))
        ts.extend(world.hist_t[-n:])
        xs.extend(np.array(world.hist_x[-n:])[:, :3])
    ts, xs = np.array(ts), np.array(xs)
    keep = np.r_[True, np.diff(ts) > 1e-9]
    ts, xs = ts[keep], xs[keep]
    xs[:, 2] = np.unwrap(xs[:, 2])

    def pose_at(t):
        return tuple(np.interp(t, ts, xs[:, k]) for k in range(3))

    scans = []
    t_end = 0.4
    while t_end < ts[-1]:
        scans.append(lidar.scan(len(scans) + 1, t_end, pose_at))
        t_end += 1.0 / lidar.rate
    return scans, np.column_stack([ts, xs])

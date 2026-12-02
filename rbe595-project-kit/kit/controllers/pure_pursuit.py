"""Pure pursuit: the "is everything wired?" controller. Provided.

Aim at the centerline point `lookahead` meters ahead, and steer onto the
circle through it:  delta = atan(2 L sin(alpha) / d),  alpha the angle to the
point from the car's heading, d its distance. Speed: a proportional loop
towards --speed.

Two additions make it safe on a car nobody has identified yet:
- the lookahead grows with speed, LOOKAHEAD_0 + LOOKAHEAD_T x speed;
- a slow integral of the lateral error trims the steering, so a steering
  offset (the wheels pointing a few degrees off at steer = 0) does not leave
  the car running beside the centerline.

    python3 run.py controllers/pure_pursuit.py --speed 1.0 --opt lookahead=0.8
"""

import numpy as np

KIND = "full"
LOOKAHEAD_0, LOOKAHEAD_T = 0.3, 0.3    # [m], [s]
K_TRIM, TRIM_MAX = 0.5, np.deg2rad(6)  # [rad / (m s)], [rad]


class PurePursuit:
    def __init__(self, track, car, speed, lookahead, dt):
        self.track, self.car, self.dt = track, car, dt
        self.speed, self.lookahead = speed, lookahead
        self.trim, self.i = 0.0, None
        self.debug = {}

    def act(self, x, s):
        px, py, th, v = x
        tx, ty, _ = self.track.pose(s + self.lookahead)
        dx, dy = tx - px, ty - py
        alpha = np.arctan2(dy, dx) - th
        delta = np.arctan2(2 * self.car.L * np.sin(alpha), np.hypot(dx, dy))
        if v > 0.2:
            e_y, _, _, self.i = self.track.errors(x, self.i)
            self.trim = np.clip(self.trim - K_TRIM * e_y * self.dt, -TRIM_MAX, TRIM_MAX)
        a = np.clip((self.speed - v) / 0.5, -self.car.a_max, self.car.a_max)
        self.debug = {"target": (tx, ty)}
        return float(delta + self.trim), float(a)


def make(track, car, opts):
    la = opts.get("lookahead", LOOKAHEAD_0 + LOOKAHEAD_T * opts["speed"])
    return PurePursuit(track, car, opts["speed"], la, opts["dt"])

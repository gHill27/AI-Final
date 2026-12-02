"""Your Homework 8 LateralMPC, unchanged, on the project's track. Provided.

    python3 run.py controllers/hw08_mpc.py --opt hw08=PATH/TO/YOUR/HW08/code
    python3 run.py controllers/hw08_mpc.py --opt hw08=... --speed 2.0 --world gray

PATH is your Homework 8 code folder: it must hold your p2_mpc.py, riccati.py
and dynamics.py, plus the provided lanesim.py, mpc.py and track.py. Nothing
in it is modified.

The controller is the one from Problem 2: Bryson's weights, the terminal cost
P_inf from your Riccati solver, horizon N (--opt N=10). Its model is the lane
linearized at Homework 8's V = 1.5 m/s and 10 Hz. Run it at another --speed
and it still believes 1.5 m/s: that is one of the experiments.

The track is a loop, and LateralMPC was written for an open path: it gets the
loop unrolled into enough laps end to end, and s keeps growing lap after lap,
so its curvature preview works across the start line.
"""

import pathlib
import sys

KIND = "lane"


def make(track, car, opts):
    folder = pathlib.Path(str(opts.get("hw08", ""))).expanduser().resolve()
    if "hw08" not in opts or not (folder / "p2_mpc.py").exists():
        raise SystemExit("hw08_mpc: pass your Homework 8 code folder, which holds p2_mpc.py: "
                         "--opt hw08=PATH")
    sys.path.insert(0, str(folder))
    # p2_mpc.py selects matplotlib's file-only backend when imported, which
    # would close the live view: import it with that switch disabled
    import matplotlib
    use = matplotlib.use
    matplotlib.use = lambda *args, **kwargs: None
    try:
        import p2_mpc
        import riccati
    finally:
        matplotlib.use = use

    Ad, Bd = riccati.lane_model(p2_mpc.V, p2_mpc.DT)
    Q, R = p2_mpc.Q_BRYSON, p2_mpc.R_BRYSON
    P_inf, _ = riccati.lqr(Ad, Bd, Q, R)
    laps = int(opts.get("laps", 3)) + 2
    return p2_mpc.LateralMPC(int(opts.get("N", 10)), P_inf, Q, R, track.unrolled(laps),
                             delta_max=car.delta_max)

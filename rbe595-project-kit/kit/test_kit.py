"""Tests for the kit: the loop track, the car model, the worlds, the predictor,
and whole runs. No car, no window.

    python3 test_kit.py
"""

import contextlib
import io
import json
import os
import pathlib
import tempfile

import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")

import run  # noqa: E402  (puts the kit on the path)
from actuation import Actuation, CarModel, Predictor  # noqa: E402
from rbe595.track import LapCounter, Loop  # noqa: E402
from worlds import DT, SimWorld, load_track  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
HW08 = HERE / ".." / ".." / "Homework" / "HW08" / "solution"
NOMINAL = json.loads((HERE / "cars" / "nominal.json").read_text())


def car_with(**changes):
    return CarModel.from_dict({**NOMINAL, **changes})


def test_loop():
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    loop = Loop(np.column_stack([np.cos(a), np.sin(a)]), 0.8)
    assert abs(loop.length - 2 * np.pi) < 1e-3 and loop.turns == 1
    assert np.allclose(loop.path[:, 3], 1.0, atol=5e-3)
    # s wraps: the same place, the heading one turn on
    p0, p1 = np.array(loop.pose(0.3)), np.array(loop.pose(0.3 + loop.length))
    assert np.allclose(p0[:2], p1[:2]) and abs(p1[2] - p0[2] - 2 * np.pi) < 1e-9
    # errors across the start line: 10 cm outside, just before s = 0
    e_y, e_psi, s, _ = loop.errors((1.1 * np.cos(-0.05), 1.1 * np.sin(-0.05), np.pi / 2 - 0.05))
    assert abs(e_y + 0.1) < 1e-3 and abs(e_psi) < 1e-3 and abs(s - (loop.length - 0.05)) < 2e-3
    # an unrolled path keeps s and theta growing
    u = loop.unrolled(3)
    assert np.all(np.diff(u[:, 4]) > 0) and abs(u[-1, 4] - 3 * loop.length) < 1e-9
    lc = LapCounter(loop)                # forward over the line, then back over it
    got = [round(lc.update(x), 6) for x in (1.0, 3.5, 6.2, 0.1, 6.1)]
    assert got == [1.0, 3.5, 6.2, round(loop.length + 0.1, 6), 6.1], got


def test_maps():
    car = CarModel.load("nominal")
    for steer in (-1.0, -0.3, 0.0, 0.7):
        assert abs(car.steer_for(car.delta_of(steer)) - steer) < 1e-12
    assert car.throttle_for(0.0) == 0.0
    assert abs(car.throttle_for(1e-6) - 0.40) < 1e-6           # just past the deadband
    for v in (0.5, 1.5, 3.0):
        assert abs(car.speed_of(car.throttle_for(v)) - v) < 1e-9
    capped = car_with(throttle_cap=0.7)
    assert capped.throttle_for(3.9) == 0.7 and abs(capped.v_top - 4 * 0.3 / 0.6) < 1e-9
    assert car.throttle_start == 0.40
    off = car_with(steer=dict(command=[-1, 0, 1], delta_deg=[-28, 2, 32]))
    assert abs(off.delta_max - np.deg2rad(28)) < 1e-12        # the weaker side
    assert abs(off.steer_for(0.0) + 2 / 30) < 1e-12            # steer to cancel the offset


def test_actuation_gives_the_acceleration():
    """sim world, true car = the actuation's car: the speed follows a exactly."""
    track, car = load_track("draft"), CarModel.load("nominal")
    world, act = SimWorld(track, car), Actuation(car, DT, v_max=4.0)
    for _ in range(10):                                        # a = 1 for 1 s
        world.act(*act(0.0, 1.0, world.truth()[3]))
    assert abs(world.truth()[3] - 1.0) < 0.06, world.truth()
    for _ in range(20):                                        # then hold
        world.act(*act(0.0, 0.0, world.truth()[3]))
    assert abs(world.truth()[3] - 1.0) < 0.01


def test_steady_circle():
    """Constant steer: the circle the kinematic bicycle predicts."""
    track, car = load_track("draft"), CarModel.load("nominal")
    world = SimWorld(track, car)
    v_cmd = 1.0
    for _ in range(40):
        world.act(0.5, car.throttle_for(v_cmd))
    x0 = world.truth()
    world.act(0.5, car.throttle_for(v_cmd))
    x1 = world.truth()
    yaw_rate = (x1[2] - x0[2]) / DT
    want = v_cmd * np.tan(car.delta_of(0.5)) / car.L
    assert abs(yaw_rate - want) < 0.01 * want, (yaw_rate, want)


def test_gray_estimate():
    track = load_track("draft")
    car = car_with(estimate=dict(rate_hz=6.9, latency=0.1, sigma_xy=0.02,
                                 sigma_theta_deg=1.0, sigma_v=0.05))
    world = SimWorld(track, car, gray=True, seed=3)
    ages, errs = [], []
    for _ in range(300):
        world.act(0.0, 0.3)
        est = world.observe()
        ages.append(est.age)
        errs.append(est.x[0] - world._state_at(world.t - est.age)[0])
    ages = np.array(ages)
    assert ages.min() >= 0.1 - 1e-9 and ages.max() <= 0.1 + 1 / 6.9 + 1e-9
    assert 0.012 < np.std(errs) < 0.03


def test_predictor():
    """No noise: the predicted pose is where the car is when the command acts."""
    track = load_track("draft")
    car = car_with(estimate=dict(rate_hz=6.9, latency=0.1, sigma_xy=0, sigma_theta_deg=0,
                                 sigma_v=0), uncertainty={}, delay=0.05)
    world = SimWorld(track, car, gray=True, seed=0)
    pred = Predictor(car, car.delay)
    worst = 0.0
    for k in range(40):
        steer = 0.4 * np.sin(k / 6)
        if k >= 10:
            est = world.observe()
            x_pred = pred(est.x, world.t - est.age, world.t)
            future = world.t + car.delay
        world.act(steer, 0.35)
        pred.sent(world.t - DT, steer, 0.35)
        if k >= 10:
            truth = world._state_at(future) if future <= world.t else None
            if truth is not None:
                worst = max(worst, np.hypot(*(x_pred[:2] - truth[:2])))
    assert worst < 0.01, worst


def quiet_run(*args):
    with tempfile.TemporaryDirectory() as logs, contextlib.redirect_stdout(io.StringIO()):
        return run.main([*args, "--no-view", "--logs", logs])


def test_runs():
    s = quiet_run(str(HERE / "controllers" / "pure_pursuit.py"), "--laps", "2", "--speed", "1.5")
    track = load_track("draft")
    assert s["laps"] == 2 and s["crashes"] == 0, s
    assert abs(s["lap_times"][1] - track.length / 1.5) < 0.2, s
    s = quiet_run(str(HERE / "controllers" / "pure_pursuit.py"), "--world", "gray",
                  "--laps", "1", "--speed", "1.0", "--seed", "3")
    assert s["laps"] == 1 and s["crashes"] == 0, s


def test_hw08_adapter():
    try:
        import osqp  # noqa: F401
    except ImportError:
        print("     (skipped: osqp is not installed)")
        return
    if not (HW08 / "p2_mpc.py").exists():
        print("     (skipped: no Homework 8 solution next to the kit)")
        return
    s = quiet_run(str(HERE / "controllers" / "hw08_mpc.py"), "--opt", f"hw08={HW08}",
                  "--laps", "1", "--speed", "1.5")
    assert s["laps"] == 1 and s["crashes"] == 0 and s["max_abs_e_y"] < 0.05, s


def test_bad_controller():
    with tempfile.TemporaryDirectory() as d:
        f = pathlib.Path(d) / "nokind.py"
        f.write_text("def make(track, car, opts):\n    return lambda e, s: 0.0\n")
        try:
            quiet_run(str(f))
        except SystemExit as e:
            assert "KIND" in str(e)
        else:
            raise AssertionError("a controller without KIND was accepted")


def test_clock_sync():
    """Offset within 2 ms of the truth with lopsided, jittery delays: the
    shortest round trip wins."""
    from link import ClockSync
    rng = np.random.default_rng(0)
    c, offset = ClockSync(), 1234.5678
    for i in range(200):
        t_send = 100.0 + 0.05 * i
        up, down = 0.003 + rng.exponential(0.02), 0.003 + rng.exponential(0.02)
        c.add(t_send, t_send + up + offset, t_send + up + down)
    assert abs(c.offset - offset) < 0.002, c.offset - offset
    c.add(200.0, 0.0, 199.0)                     # nonsense (negative trip): ignored
    assert abs(c.offset - offset) < 0.002


def test_recorder_replay():
    """What the link writes, replay() reads back: scans in the laptop's clock,
    commands, events, and a file cut short by a crash."""
    from link import Recorder, read_log, replay
    from protocol import pack_cmd, pack_scan, pack_sync
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "x.rbelog"
        rec = Recorder(path, {"kind": "test", "car": "racer-0"})
        off = 50.0                                   # the car's clock is 50 s ahead
        rec.sent(pack_cmd(1, 10.0, 0.1, 0.2, True), t=10.0)
        rec.received(pack_sync(1, 10.0, 10.005 + off), t=10.01)
        rec.received(pack_scan(1, 10.02 + off, 0.135, -3.0, 0.5, [1000, 0, 1500]), t=10.03)
        rec.event("key", key="m")
        rec.close()
        meta, scans, cmds, events = replay(path)
        assert meta["car"] == "racer-0" and len(scans) == 1 and cmds.shape == (1, 4)
        assert abs(scans[0].t - 10.02) < 1e-6
        assert np.isnan(scans[0].ranges[1]) and scans[0].ranges[2] == 1.5
        assert events[-1][1]["key"] == "m"
        data = path.read_bytes()
        path.write_bytes(data[:-5])                  # killed mid-record
        assert len(read_log(path)[1]) == 3


def test_mapping_sim():
    """A simulated mapping drive (lidarsim): MAP COMPLETE during lap 2, poses
    within a few cm of the truth, and the LiDAR's mount recovered from a
    wrong guess (5 deg, 5 cm off)."""
    from lidarsim import SimLidar, demo_room, simulate_drive
    from map_track import build, calibrate_mount, make_track
    from mapping import relative
    track, car = load_track("draft"), CarModel.load("nominal")
    true = dict(car.lidar)
    scans, truth = simulate_drive(track, demo_room(track), car, SimLidar(true, order=true["beam_order"]),
                                  laps=2.2, speed=0.7)
    wrong = dict(true, yaw_deg=true["yaw_deg"] + 5, x=true["x"] - 0.05)
    mount, _ = calibrate_mount(build(scans, wrong), wrong)
    assert abs(mount["yaw_deg"] - true["yaw_deg"]) < 0.5 and abs(mount["x"] - true["x"]) < 0.015
    m = build(scans, mount)
    assert m.complete and m.laps == 2, m.status
    t = np.array([sc.t for sc in scans])
    tr = np.column_stack([np.interp(t, truth[:, 0], truth[:, k]) for k in (1, 2, 3)])
    rel = np.array([relative(tr[0], x) for x in tr])
    err = np.hypot(*(np.array(m.poses)[:, :2] - rel[:, :2]).T)
    assert np.median(err) < 0.03 and err.max() < 0.08, (np.median(err), err.max())
    trk = make_track(m, 0.8)
    assert abs(trk["length"] - track.length) < 0.2


def test_real_world_replay():
    """The whole real path without a car: a simulated mapping drive written
    as a recording, mapped and saved as a track, then replayed into
    run.py --world real at 6x. Localization must hold all the way, and the
    lap count and times must match the drive's."""
    from lidarsim import SimLidar, demo_room, simulate_drive
    from link import Recorder
    from map_track import build, make_track, save_map, save_track
    from protocol import pack_scan, pack_sync
    track, car = load_track("draft"), CarModel.load("nominal")
    scans, truth = simulate_drive(track, demo_room(track), car, SimLidar(car.lidar, order=-1),
                                  laps=2.4, speed=0.8)
    name = "_test_replay"
    with tempfile.TemporaryDirectory() as d:
        log_path = pathlib.Path(d) / "drive.rbelog"
        rec = Recorder(log_path, {"kind": "drive", "car": "nominal"})
        for sc in scans:            # the car's clock = the laptop's; ranges in mm
            mm = [0 if not np.isfinite(r) else int(r * 1000 + 0.5) for r in sc.ranges]
            rec.received(pack_sync(1, sc.t, sc.t), t=sc.t)
            rec.received(pack_scan(sc.seq, sc.t, sc.scan_time, float(sc.angles[0]),
                                   float(sc.angles[1] - sc.angles[0]), mm), t=sc.t + 0.005)
        rec.close()
        m = build(scans, dict(car.lidar))
        assert m.complete
        try:
            save_map(name, m, dict(car.lidar), {})
            save_track(name, make_track(m, 0.8), "test")
            out = quiet_run(str(HERE / "controllers" / "pure_pursuit.py"), "--world", "real",
                            "--track", name,
                            "--laps", "2", "--replay", str(log_path), "--replay-speed", "6",
                            "--no-predict")   # the recording ignores our commands: no replay
        finally:
            for f in (HERE / "maps" / f"{name}.npz", HERE / "maps" / f"{name}.png",
                      HERE / "tracks" / f"{name}.json"):
                f.unlink(missing_ok=True)
    assert out["stopped_by"] == "laps", out
    assert out["laps"] == 2 and out["crashes"] == 0 and out["mean_abs_e_y"] < 0.05, out
    true_lap = track.length / 0.8                  # the real world's clock is the wall's: 6x
    assert abs(out["lap_times"][1] * 6 - true_lap) < 0.15 * true_lap, out["lap_times"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(f"ok  {name}")

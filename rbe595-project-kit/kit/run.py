"""Run a controller on the track: in simulation, or on your car.

    python3 run.py controllers/pure_pursuit.py                 # sim, 3 laps
    python3 run.py controllers/pure_pursuit.py --world gray    # sim, as the car sees it
    python3 run.py my_controller.py --world gray --car racer-1-1 --laps 5
    python3 run.py controllers/hw08_mpc.py --opt hw08=../HW08/code --speed 1.5
    python3 run.py controllers/pure_pursuit.py --world real --car racer-3-7 --track home

On the car (--world real): park in the start box, click the window, Enter to
GO; Space stops the car and ends the run. The car also stops by itself if its
localization is lost or it leaves the lane by more than 30 cm.

A controller is a Python file that sets KIND and defines make():

    KIND = "lane"     make(track, car, opts) returns ctrl, called as
                      delta = ctrl(e, s): e = (e_y, e_psi), as in Homework 8;
                      run.py's speed loop holds the speed --speed
    KIND = "full"     make(track, car, opts) returns ctrl, called as
                      delta, a = ctrl.act(x, s): x = (px, py, theta, v)

s is the distance driven since the start line: it keeps growing lap after
lap (track.wrap(s) folds it back into one lap). `opts` holds speed, dt, laps,
and every --opt key=value. The view shows the run live; close it to stop.
At the end, run.py prints the lap times, crashes and compute time, and logs
everything to logs/.
"""

import argparse
import ast
import importlib.util
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from actuation import Actuation, CarModel, Predictor  # noqa: E402
from runlog import Referee, RunLog, format_summary  # noqa: E402
from worlds import DT, load_track, make_world, wall_clock_pacer  # noqa: E402


def load_controller(path, track, car, opts):
    """Import a controller file and build it: (kind, ctrl, name)."""
    path = pathlib.Path(path).resolve()
    if not path.exists():
        raise SystemExit(f"no controller file {path}")
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kind = getattr(mod, "KIND", None)
    if kind not in ("lane", "full") or not hasattr(mod, "make"):
        raise SystemExit(f"{path.name}: a controller file sets KIND = 'lane' or 'full' "
                         f"and defines make(track, car, opts)")
    ctrl = mod.make(track, car, opts)
    if kind == "full" and not hasattr(ctrl, "act"):
        raise SystemExit(f"{path.name}: KIND = 'full', so make() must return an object "
                         f"with act(x, s) -> (delta, a)")
    if kind == "lane" and not callable(ctrl):
        raise SystemExit(f"{path.name}: KIND = 'lane', so make() must return a callable "
                         f"ctrl(e, s) -> delta")
    return kind, ctrl, path.stem


def parse_opts(items):
    opts = {}
    for item in items:
        key, sep, val = item.partition("=")
        if not sep:
            raise SystemExit(f"--opt {item}: expected key=value")
        try:
            opts[key] = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            opts[key] = val
    return opts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("controller", help="the controller's .py file")
    ap.add_argument("--world", default="sim", choices=("sim", "gray", "real"))
    ap.add_argument("--car", default="nominal", help="car file: cars/<name>.json")
    ap.add_argument("--uncalibrated", action="store_true",
                    help="actuate with the nominal maps, not the car's identified ones")
    ap.add_argument("--track", default="draft", help="track file: tracks/<name>.json")
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--time", type=float, default=300.0, help="stop after this long [s]")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="lane-keepers: the speed held [m/s]; others may use it")
    ap.add_argument("--vmax", type=float, default=None,
                    help="speed cap of the actuation layer [m/s] (default: the car's top "
                         "speed at its throttle cap)")
    ap.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE",
                    help="passed to the controller's make() in opts")
    ap.add_argument("--no-predict", action="store_true",
                    help="hand the controller the raw estimate, as old as it is")
    ap.add_argument("--seed", type=int, default=0, help="gray world: which draw")
    ap.add_argument("--no-view", action="store_true", help="no window: run as fast as possible")
    ap.add_argument("--fast", action="store_true", help="with the view, do not wait for real time")
    ap.add_argument("--png", help="save the final view to this file")
    ap.add_argument("--logs", default=str(HERE / "logs"), help="log folder")
    ap.add_argument("--host", help="real: the car's SSH alias (default: --car)")
    ap.add_argument("--cap", type=float, help="real: max throttle (default: 0.2 above where "
                    "the car starts to move)")
    ap.add_argument("--replay", help=argparse.SUPPRESS)   # real, from a recording: tests
    ap.add_argument("--replay-speed", type=float, default=1.0, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    track = load_track(a.track)
    car = CarModel.load(a.car)
    believed = CarModel.load("nominal") if a.uncalibrated else car
    v_max = a.vmax if a.vmax is not None else believed.v_top
    opts = dict(speed=a.speed, dt=DT, laps=a.laps, **parse_opts(a.opt))
    kind, ctrl, name = load_controller(a.controller, track, believed, opts)
    real, rec = {}, None
    if a.world == "real":
        from link import Recorder, ReplayLink
        cap = a.cap if a.cap else round(min(1.0, car.throttle_start + 0.2), 2)
        if a.vmax is None:
            v_max = min(v_max, float(believed.speed_of(cap)))
        if a.replay:
            from link import replay as read_replay
            ev = read_replay(a.replay)[3]
            enter = [t for t, e in ev if e.get("event") == "key" and e.get("key") == "enter"]
            real = dict(link=ReplayLink(a.replay, speed=a.replay_speed,
                                        start_at=enter[0] if enter else None), cap=cap)
        else:
            rec = Recorder(pathlib.Path(a.logs) / f"run-{time.strftime('%Y%m%d-%H%M%S')}-"
                           f"{pathlib.Path(a.controller).stem}.rbelog",
                           dict(kind="run", car=a.host or a.car, car_file=car.as_dict(),
                                controller=str(a.controller), track=a.track, cap=cap))
            real = dict(host=a.host or a.car, cap=cap, recorder=rec)
    world = make_world(a.world, track, car, seed=a.seed, **real)
    actuation = Actuation(believed, DT, v_max)
    # the sim world applies commands at once; elsewhere they arrive `delay` late
    predictor = Predictor(believed, 0.0 if a.world == "sim" else believed.delay)
    ct_avg = 0.0
    referee = Referee(track, car)
    meta = dict(controller=str(a.controller), kind=kind, opts=opts, world=a.world,
                predict=not a.no_predict, predict_delay=predictor.delay,
                car=car.as_dict(), actuation_car=believed.name, v_max=v_max,
                track=track.name, track_length=track.length, track_width=track.width,
                dt=DT, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    if hasattr(world, "describe"):
        meta.update(world.describe())
    log = RunLog(a.logs, a.world, name, meta)
    title = f"{name} | {a.world} | car {car.name}" + (" (uncalibrated)" if a.uncalibrated else "")
    viewer = None if a.no_view else _viewer(track, car, title, keys=a.world == "real")
    pace = wall_clock_pacer(DT) if viewer and not a.fast and a.world != "real" else None
    print(f"{title}: track {track.name} ({track.length:.1f} m), {a.laps} laps, "
          f"v_max {v_max:.2f} m/s")

    if a.world == "real":
        _wait_for_go(world, viewer, track, car)
    world.reset()
    i_est = None
    stopped_by = "laps"
    lost, out = 0, False
    try:
        while True:
            t, event = world.t, ""
            truth = world.truth()
            e_true = np.nan
            if truth is not None:
                e_true, crashed, s_true = referee.check(truth)
                if crashed:                      # a marshal puts it back, stopped
                    referee.crash(t, s_true)
                    world.place(s_true)
                    actuation.reset(0.0)
                    predictor.reset()
                    truth = world.truth()
                    e_true = referee.check(truth)[0]
                    event = "crash"
            est = world.observe()
            if a.no_predict:
                x = est.x
            else:       # where the car will be when this period's command acts
                lead = 0.0 if a.world == "sim" else ct_avg
                x = predictor(est.x, t - est.age, t + lead)
            e_y, e_psi, s_w, i_est = track.errors(x, i_est)
            s = referee.progress(t, s_w)
            if a.world == "real":
                # Nobody knows the true state: lane departures come from the
                # estimate, and the safety stops act on it.
                lost = 0 if est.ok else lost + 1
                if lost >= 3:
                    world.stop("localization lost")
                elif abs(e_y) > track.width / 2 + 0.3:
                    world.stop("left the lane")
                departed = referee.check(x)[1]
                if departed and not out:
                    referee.crash(t, s)
                    event = "departure"
                out = departed
                if world.stop_reason:
                    stopped_by = world.stop_reason
                    break
            if referee.laps >= a.laps:
                break
            if t >= a.time:
                stopped_by = "time"
                break

            t0 = time.perf_counter()
            if kind == "lane":
                delta = float(ctrl(np.array([e_y, e_psi]), s))
                acc = actuation.hold(a.speed)
            else:
                delta, acc = ctrl.act(x.copy(), s)
            ct = time.perf_counter() - t0
            ct_avg = ct if ct_avg == 0.0 else 0.9 * ct_avg + 0.1 * ct
            # what the car can do on each side (a steering offset makes them differ)
            delta = float(np.clip(delta, believed.delta_of(-1.0), believed.delta_of(1.0)))
            acc = float(np.clip(acc, -believed.a_max, believed.a_max))
            # the speed loop's feedback: the measured speed, not the
            # predicted one (which leans on the model it is correcting)
            steer, throttle = actuation(delta, acc, est.x[3])
            world.act(steer, throttle, ct)
            predictor.sent(t + ct, steer, throttle)

            referee.record(e_y, e_true, ct)
            tr = truth if truth is not None else np.full(5, np.nan)
            log.write(dict(t=t, lap=referee.laps, s=s, e_y=e_y, e_psi=e_psi,
                           px=x[0], py=x[1], theta=x[2], v=x[3], age=est.age,
                           raw_px=est.x[0], raw_py=est.x[1], raw_theta=est.x[2], raw_v=est.x[3],
                           delta=delta, a=acc, steer=steer, throttle=throttle,
                           compute_ms=ct * 1000, true_px=tr[0], true_py=tr[1],
                           true_theta=tr[2], true_v=tr[3], true_delta=tr[4],
                           true_e_y=e_true, event=event))
            if viewer and a.world == "real" and viewer.key in (" ", "q", "escape"):
                world.stop("Space")
            if viewer:
                viewer.update(x, truth, getattr(ctrl, "debug", None),
                              _hud(a.world, name, t, referee, x, est.age, e_y, ct, a.laps))
                if viewer.closed:
                    stopped_by = "window closed"
                    break
                if pace:
                    pace(viewer.pause)
                else:
                    viewer.pause(1e-3)
    except KeyboardInterrupt:
        stopped_by = "Ctrl-C"
    finally:
        world.close()
        if rec:
            rec.close()
        summary = referee.summary(world.t)
        summary["stopped_by"] = stopped_by
        log.close(summary)

    text = format_summary(summary)
    print(text)
    print(f"log: {log.csv_path.relative_to(HERE) if log.csv_path.is_relative_to(HERE) else log.csv_path}")
    if viewer:
        viewer.finish(text.replace("   ", "\n"))
        if a.png:
            viewer.save(a.png)
        viewer.hold()
    return summary


def _viewer(track, car, title, keys=False):
    from viewer import Viewer
    return Viewer(track, car, title, keys=keys)


def _wait_for_go(world, viewer, track, car):
    """Real: find the car in the start box, then wait for Enter."""
    pose, q = world.wait_localized()
    print(f"localized in the start box: x {pose[0]:+.2f} m, y {pose[1]:+.2f} m, "
          f"heading {np.degrees(pose[2]):+.1f} deg ({q.inliers:.0%} of the scan fits the map)")
    if viewer is None:
        world.go()
        return
    viewer.show_map(world.map_pts)
    print("click the window, then Enter = GO, Space = STOP")
    while not viewer.closed:
        est = world.observe()
        if viewer.key == "enter":
            world.go()
            viewer.key = None
            return
        if viewer.key in (" ", "q", "escape"):
            world.stop("stopped before GO")
            return
        viewer.update(est.x, None, None,
                      f"real: Enter = GO, Space = STOP\nlocalized: {'yes' if est.ok else 'NO'} "
                      f"({world.loc.quality.inliers:.0%} fit)\nx {est.x[0]:+.2f}  y {est.x[1]:+.2f}  "
                      f"heading {np.degrees(est.x[2]):+.1f} deg")
        viewer.pause(0.05)
    world.stop("window closed")


def _hud(world, name, t, ref, x, age, e_y, ct, laps):
    last = f"{ref.lap_times[-1]:6.2f} s" if ref.lap_times else "     -  "
    best = f"{min(ref.lap_times):6.2f} s" if ref.lap_times else "     -  "
    return (f"{world}  {name}  t {t:6.1f} s\n"
            f"lap {min(ref.laps + 1, laps)}/{laps}  last {last}  best {best}\n"
            f"v {x[3]:4.2f} m/s  e_y {e_y:+.3f} m  crashes {len(ref.crashes)}\n"
            f"controller {ct * 1000:6.2f} ms  estimate age {age * 1000:3.0f} ms")


if __name__ == "__main__":
    main()

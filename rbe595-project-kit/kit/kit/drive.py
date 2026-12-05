"""Drive your car from the keyboard, see what its LiDAR sees, record it all.

    python3 drive.py racer-3-7                 # drive; the drive is recorded
    python3 drive.py racer-3-7 --cap 0.3       # allow more throttle (default 0.25)
    python3 drive.py --replay logs/drive-racer-3-7-20261125-1530.rbelog
    python3 drive.py racer-3-7 --map home --width 0.9     # map your track (Part 2)

With --map, the window shows the map growing as you drive, in the room's
frame, and the status: lap 1 maps, lap 2 checks the map. When the map is good,
the car stops by itself, its tail light turns green, and the map and the track
are saved (maps/home.npz, tracks/home.json, maps/home.png).

Keys (click the window first, so that it gets them):
    Enter           GO: the throttle follows the setpoint
    Space           STOP: throttle 0, setpoint back to 0
    Up / Down       throttle setpoint, one step up or down. From a standstill,
                    the first Up jumps to where your car starts to move
    Left / Right    steer, while held
    [ and ]         steering trim, if the car drifts when going straight
    M               mark this moment in the recording (say, the start line)
    Z               zoom the view in or out
    Q or Esc        quit (the car stops)

The car also stops by itself if this program freezes or the Wi-Fi drops for
0.2 s (its watchdog), if your keys reach this program late (the window shows how
late: "keys ... ms"), or if the window loses the keyboard (you clicked another
window); and the throttle never exceeds --cap.

Every drive is recorded to logs/: every LiDAR scan and every command, with
their times. Recordings are small (about 5 kB/s) and replay without the car.
"""

import argparse
import datetime
import os
import pathlib
import signal
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from actuation import CarModel  # noqa: E402
from link import STATE_NAMES, CarLink, Recorder, replay  # noqa: E402

# Linux: keep the desktop's input method (ibus) away from the window. It is
# there for typing other scripts; for arrow keys it only adds a delay, and on
# some laptops, with a key held down, that delay grew to seconds (Dec 2026).
if sys.platform.startswith("linux"):
    os.environ["XMODIFIERS"] = "@im=none"

RATE = 20.0                 # commands per second
STEER_RAMP = 1.0 / 0.25     # full lock in 0.25 s
HELD_GRACE = 0.08           # s: a release followed this quickly by a press is key repeat
KEY_LATE = 0.3              # s: a key reaching us later than this stops the car
KEYS = ("up", "down", "left", "right", "enter", " ", "escape", "q", "[", "]", "m", "z")
# One name per key. matplotlib names a key by its character when it has one,
# else by its X name; on Linux, Tk gives the character for presses only, so
# Space goes down as " " and comes up as "space" (and [ as "bracketleft").
KEY_NAMES = {"space": " ", "bracketleft": "[", "bracketright": "]", "return": "enter"}
NEVER_REPEAT = (" ", "q", "escape")     # STOP and quit: every press counts


def next_setpoint(sp, direction, start, step, cap):
    """One Up (+1) or Down (-1) press. Below `start` the car does not move, so
    from a standstill a press jumps straight to +-start, and a press back
    towards zero from +-start stops (setpoint 0). Never beyond +-cap."""
    if sp == 0:
        return direction * min(cap, start)
    if 0 < abs(sp) <= start + 1e-9 and np.sign(sp) != direction:
        return 0.0
    return float(np.clip(round(sp + direction * step, 3), -cap, cap))


def key_name(ev):
    k = (ev.key or "").lower()
    return KEY_NAMES.get(k, k)


def event_time(ev):
    """When the key went down or up [s], by the window system's own clock
    (Tk, GTK: guiEvent.time; Qt: guiEvent.timestamp(); in ms), or None."""
    ge = getattr(ev, "guiEvent", None)
    t = getattr(ge, "time", None)
    if t is None and callable(getattr(ge, "timestamp", None)):
        try:
            t = ge.timestamp()
        except Exception:                   # noqa: BLE001
            t = None
    return t / 1000.0 if isinstance(t, int) and t > 0 else None


class Keys:
    """Which keys are held, robust to key repeat: some systems repeat a held
    key as press, press, ...; others as release+press pairs.

    Also how late keys reach us: each key event carries the time the window
    system saw it. Its difference to our clock is constant (the clocks'
    offset) plus the delay; the smallest difference seen is the offset."""

    def __init__(self):
        self.pressed, self.released = {}, {}
        self.queue = []
        self.offset = None                  # [s] fastest (now - event time) so far
        self.lag, self.t_lag = 0.0, -1.0    # how late the latest key came, and when
        self.unfocused = False              # the window lost the keyboard

    def _clock(self, ev):
        t = event_time(ev)
        if t is None:
            return
        now = time.monotonic()
        d = now - t
        if self.offset is None or d < self.offset or d - self.offset > 1e4:   # new, or wrapped
            self.offset = d
        self.lag, self.t_lag = d - self.offset, now

    def late(self):
        """How late the latest key reached us [s], if it came in the last 2 s."""
        return self.lag if time.monotonic() - self.t_lag < 2.0 else 0.0

    def on_press(self, ev):
        self._clock(ev)
        self.unfocused = False
        k = key_name(ev)
        repeat = k in self.pressed and self.pressed[k] > self.released.get(k, -1)
        self.pressed[k] = time.monotonic()
        if k in NEVER_REPEAT or (not repeat
                                 and time.monotonic() - self.released.get(k, -1) > HELD_GRACE):
            self.queue.append(k)

    def on_release(self, ev):
        self._clock(ev)
        self.released[key_name(ev)] = time.monotonic()

    def lose_focus(self, *_):
        """The window lost the keyboard: its key releases will never come, so
        nothing counts as held any more."""
        self.pressed, self.released = {}, {}
        self.unfocused = True

    def held(self, k):
        p = self.pressed.get(k, -1)
        r = self.released.get(k, -1)
        return p > r or (p > 0 and time.monotonic() - r < HELD_GRACE)

    def take(self):
        q, self.queue = self.queue, []
        return q


class DriveView:
    """The scan in the car's frame, ahead pointing up, and a status panel."""

    def __init__(self, title, car):
        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon
        for name in list(matplotlib.rcParams):
            if name.startswith("keymap."):
                matplotlib.rcParams[name] = []
        self.plt, self.car = plt, car
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.fig.canvas.manager.set_window_title(title)
        ax = self.ax
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("left  <-  [m]  ->  right")
        ax.set_ylabel("behind  <-  [m]  ->  ahead")
        self.zoom = 3.0
        self._limits()
        L, w = car.L, car.width
        body = np.array([[-0.05, w / 2], [L + 0.08, w / 2], [L + 0.08, -w / 2], [-0.05, -w / 2]])
        ax.add_patch(Polygon(self.screen(body), closed=True, fc="tab:blue", ec="navy", alpha=0.8))
        self.pts = ax.scatter([], [], s=4, c="k")
        self.near = ax.scatter([], [], s=4, c="0.7")
        self.hud = ax.text(0.01, 0.99, "", transform=ax.transAxes, va="top", ha="left",
                           family="monospace", fontsize=9,
                           bbox=dict(fc="white", ec="0.8", alpha=0.9))
        self.banner = ax.text(0.5, 0.03, "", transform=ax.transAxes, ha="center",
                              fontsize=14, weight="bold")
        self.closed = False
        self.fig.canvas.mpl_connect("close_event", lambda _e: setattr(self, "closed", True))
        self.fig.tight_layout()
        plt.show(block=False)
        plt.pause(0.05)

    @staticmethod
    def screen(p):
        """Car frame (x ahead, y left) -> screen (right, up)."""
        p = np.atleast_2d(p)
        return np.stack([-p[:, 1], p[:, 0]], 1)

    def _limits(self):
        z = self.zoom
        self.ax.set_xlim(-z, z)
        self.ax.set_ylim(-z * 0.6, z * 1.4)

    def toggle_zoom(self):
        self.zoom = {3.0: 6.0, 6.0: 1.5, 1.5: 3.0}[self.zoom]
        self._limits()

    def update(self, scan, hud, banner="", banner_color="k"):
        if scan is not None:
            lid = self.car.lidar
            p = scan.points(np.radians(lid["yaw_deg"]), lid["x"], lid["y"])
            r = np.hypot(p[:, 0] - lid["x"], p[:, 1] - lid["y"])
            near = r < lid["min_range"]
            self.pts.set_offsets(self.screen(p[~near]) if (~near).any() else np.zeros((0, 2)))
            self.near.set_offsets(self.screen(p[near]) if near.any() else np.zeros((0, 2)))
        self.hud.set_text(hud)
        self.banner.set_text(banner)
        self.banner.set_color(banner_color)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def wait(self, seconds):
        """Let the window handle its events (keys, redraws) while we wait, as
        they come, rather than in a batch at the next update."""
        if seconds > 0.001:
            self.fig.canvas.start_event_loop(seconds)
        else:
            self.fig.canvas.flush_events()

    def watch_focus(self, on_lost):
        """Call on_lost when the window loses the keyboard (Tk windows only,
        the usual ones on Linux and Windows)."""
        tk = getattr(self.fig.canvas, "get_tk_widget", None)
        if tk is not None:
            tk().bind("<FocusOut>", on_lost, add="+")


class MapView(DriveView):
    """The map in the room's frame (the start box at the origin, facing +x):
    the map, the path driven, the car, and the current scan in red."""

    def __init__(self, title, car):
        super().__init__(title, car)
        from matplotlib.patches import Polygon
        ax = self.ax
        for art in list(ax.patches):
            art.remove()
        ax.set_xlabel("x [m]  (the start box faces +x)")
        ax.set_ylabel("y [m]")
        self.map_pts = ax.scatter([], [], s=1.5, c="k")
        self.pts.set_color("tab:red")
        self.path, = ax.plot([], [], "-", c="tab:blue", lw=1, alpha=0.6)
        self.start_line, = ax.plot([], [], c="tab:green", lw=2)
        L, w = car.L, car.width
        self.body_xy = np.array([[-0.05, w / 2], [L + 0.08, w / 2], [L + 0.08, -w / 2], [-0.05, -w / 2]])
        self.body = ax.add_patch(Polygon(self.body_xy, closed=True, fc="tab:blue", ec="navy",
                                         alpha=0.8))
        self.box = None
        self.t_limits = 0.0
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)

    def toggle_zoom(self):
        pass

    def update(self, scan, hud, banner="", banner_color="k", mapper=None, pose=None, p=None):
        from mapping import transform
        if mapper is not None and mapper.map.pts.size:
            self.map_pts.set_offsets(mapper.map.pts)
            P = np.array(mapper.poses[-2000:])
            self.path.set_data(P[:, 0], P[:, 1])
            sl = mapper.start_line()
            if sl is not None:
                self.start_line.set_data(sl[:, 0], sl[:, 1])
            now = time.monotonic()
            if now - self.t_limits > 1.0:                 # grow the view with the map
                self.t_limits = now
                lo, hi = mapper.map.pts.min(0) - 0.5, mapper.map.pts.max(0) + 0.5
                if self.box is None or (lo < self.box[0]).any() or (hi > self.box[1]).any():
                    self.box = (lo - 0.5, hi + 0.5)
                    self.ax.set_xlim(self.box[0][0], self.box[1][0])
                    self.ax.set_ylim(self.box[0][1], self.box[1][1])
        if pose is not None:
            self.body.set_xy(transform(pose, self.body_xy))
            if p is not None and len(p):
                self.pts.set_offsets(transform(pose, p))
        self.hud.set_text(hud)
        self.banner.set_text(banner)
        self.banner.set_color(banner_color)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


STATUS_COLOR = {"lap 1": "tab:blue", "lap 2": "tab:orange", "MAP COMPLETE": "tab:green",
                "LOST": "tab:red"}


def drive(a):
    car = CarModel.load(a.car_file)
    start = car.throttle_start
    if a.cap is None:
        a.cap = round(min(1.0, start + 0.15), 2)
    if not 0 < a.cap <= 1:
        sys.exit("--cap must be in (0, 1]")
    print(f"car file {car.name}: the car starts to move at throttle {start:.2f}; cap {a.cap:.2f}")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = None
    rec = None
    if not a.no_record:
        log_path = HERE / "logs" / f"drive-{a.car.split('@')[-1]}-{stamp}.rbelog"
        rec = Recorder(log_path, dict(kind="drive", car=a.car, car_file=car.as_dict(),
                                      cap=a.cap, step=a.step, started=stamp))
    mapper, map_scans, saved, map_msg, armed_once = None, [], False, "", False
    pose, p_car = None, None
    if a.map:
        from mapping import Mapper, car_points
        mapper = Mapper(dict(car.lidar))
        view = MapView(f"map {a.map}: {a.car}", car)
    else:
        view = DriveView(f"drive {a.car}", car)
    print(f"connecting to {a.car} ...")
    view.update(None, f"connecting to {a.car} ...")
    link = CarLink(a.car, cap=a.cap, recorder=rec)
    link.start_sender(RATE)
    # Ctrl-C in the terminal: quit cleanly. (Raised as an exception, it can land
    # inside the GUI's own callbacks, which swallow it and carry on.)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: setattr(view, "closed", True))
    keys = Keys()
    view.fig.canvas.mpl_connect("key_press_event", keys.on_press)
    view.fig.canvas.mpl_connect("key_release_event", keys.on_release)
    view.watch_focus(keys.lose_focus)
    stopped_why = None                      # why the car stopped by itself, for the banner
    armed, setpoint, steer, trim = False, 0.0, 0.0, 0.0
    marks, t0, last_scan = 0, time.time(), None
    period, t_next, t_draw = 1.0 / RATE, time.monotonic(), 0.0
    if rec:
        print(f"recording to {log_path}")
    print("click the window, then Enter = GO, Space = STOP, arrows to drive, Q to quit")
    try:
        while not view.closed:
            for k in keys.take():
                if k in ("q", "escape"):
                    view.closed = True
                elif k == " ":
                    armed, setpoint = False, 0.0
                elif k == "enter":
                    armed = armed_once = True      # the map starts here, car parked
                elif k in ("up", "down"):
                    setpoint = next_setpoint(setpoint, +1 if k == "up" else -1, start,
                                             a.step, a.cap)
                elif k == "[":
                    trim = round(trim - 0.01, 3)
                elif k == "]":
                    trim = round(trim + 0.01, 3)
                elif k == "m":
                    marks += 1
                elif k == "z":
                    view.toggle_zoom()
                if rec and k in KEYS:
                    rec.event("key", key=k, armed=armed, setpoint=setpoint, trim=trim,
                              mark=marks if k == "m" else None, late=round(keys.lag, 3))
                if k == "enter":
                    stopped_why = None
            # Keys that come late, or not at all, are not the driver's keys any more:
            # stop the car (Enter, once the keys come on time again, goes on).
            late = keys.late()
            why = (f"KEYS ARRIVE {late:.1f} s LATE" if late > KEY_LATE else
                   "THE WINDOW LOST THE KEYBOARD" if keys.unfocused else None)
            if why and armed:
                armed, setpoint, stopped_why = False, 0.0, why
                print(f"{why}: the car is stopped. Click the drive window, then Enter.")
                if rec:
                    rec.event("keys_stop", why=why, late=round(late, 3))
            target = float(keys.held("left")) - float(keys.held("right"))
            steer += np.clip(target * a.steer_max - steer, -STEER_RAMP * period,
                             STEER_RAMP * period)
            if not link.alive() and time.time() - t0 > 3.0:
                armed, setpoint = False, 0.0     # the car stopped by itself anyway
            link.set_command(float(np.clip(steer + trim, -1, 1)), setpoint, armed)
            for kind, v in link.poll():
                if kind == "scan":
                    last_scan = v
                    if mapper is not None and not saved and armed_once:
                        map_scans.append(v)
                        pose, q = mapper.add(v)
                        p_car = car_points(v, mapper.mount)
                    elif mapper is not None and not armed_once:   # parked: the scan around it
                        pose, p_car = np.zeros(3), car_points(v, mapper.mount)
            if mapper is not None and mapper.complete and not saved:
                # The map is good: stop the car, light it green, save it all.
                armed, setpoint = False, 0.0
                link.set_command(0.0, 0.0, False)
                link.led(0, 255, 0)
                view.update(last_scan, "", "MAP COMPLETE: saving ...", "tab:green", mapper, pose, p_car)
                if rec:
                    rec.event("map_complete", laps=mapper.laps)
                saved = True
                map_msg = save_live_map(a, mapper, map_scans, car, log_path)
            now = time.monotonic()
            if now - t_draw > 0.1:
                t_draw = now
                st = link.status
                gate = STATE_NAMES.get(st[5], "?") if st else "no answer"
                info = link.info
                bat = "?" if not info or info[1] < 0 else str(info[1])
                age = (time.time() - last_scan.t) * 1000 if last_scan else float("nan")
                rtt = (link.clock.rtt or float("nan")) * 1000
                size = rec.size() / 1e3 if rec else 0
                keys_ms = (f"{keys.late() * 1000:4.0f} ms" if keys.offset is not None else "  ?")
                hud = (f"{'GO' if armed else 'STOPPED':8s} car: {gate}\n"
                       f"throttle {setpoint:+.2f} (cap {a.cap:.2f})  steer {steer + trim:+.2f}"
                       f"  trim {trim:+.2f}\n"
                       f"LiDAR {link.scan_rate():4.1f}/s, {age:4.0f} ms old   "
                       f"round trip {rtt:3.0f} ms   keys {keys_ms}   battery {bat}\n"
                       + (f"rec {time.time() - t0:5.0f} s  {size:6.0f} kB  marks {marks}"
                          if rec else "not recording"))
                if not link.alive():
                    banner, color = "NO LINK: the car is not answering", "tab:red"
                elif stopped_why and not armed:
                    banner, color = f"{stopped_why}: STOPPED   (click here, Enter)", "tab:red"
                elif mapper is not None and not armed_once:
                    banner, color = "park in the start box, then Enter: the map starts", "0.4"
                elif mapper is not None:
                    banner = mapper.status if not saved else f"MAP COMPLETE  {map_msg}"
                    color = next((c for k, c in STATUS_COLOR.items() if banner.startswith(k)),
                                 "tab:purple")
                    if not armed and not saved:
                        banner += "   (Enter = go)"
                elif armed:
                    banner, color = "GO   (Space = stop)", "tab:green"
                else:
                    banner, color = "STOPPED   (Enter = go)", "0.4"
                if mapper is not None:
                    view.update(last_scan, hud, banner, color, mapper, pose, p_car)
                else:
                    view.update(last_scan, hud, banner, color)
                if link.proc.poll() is not None:
                    print("the link to the car ended:")
                    print("\n".join(list(link.car_lines)[-10:]))
                    break
            t_next += period
            delay = t_next - time.monotonic()
            if delay > 0:
                view.wait(delay)
            else:
                t_next = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        link.close()
        if rec:
            rec.event("end")
            rec.close()
            print(f"recorded {time.time() - t0:.0f} s to {log_path}")
        if trim:
            print(f"your steering trim was {trim:+.2f}: tell the TA, or keep it for next time "
                  f"(it is in the recording)")


def save_live_map(a, mapper, scans, car, log_path):
    """At MAP COMPLETE: calibrate, map again, save (map_track.finish)."""
    from map_track import finish
    car_path = HERE / "cars" / f"{car.name}.json"
    source = log_path.name if log_path else "a live drive"
    print("MAP COMPLETE: the car has stopped. Saving ...")
    try:
        finish(scans, mapper, dict(car.lidar), a.width, a.map, car_path, source)
    except Exception as e:                       # noqa: BLE001
        print(f"could not save the map: {e}")
        return "but it could not be saved (see the terminal)"
    return f"saved: tracks/{a.map}.json   (Q = quit)"


def show_replay(a):
    meta, scans, cmds, events = replay(a.replay)
    if not scans:
        sys.exit("no scans in this recording")
    car = CarModel.from_dict(meta["car_file"]) if "car_file" in meta else CarModel.load("nominal")
    view = DriveView(f"replay {pathlib.Path(a.replay).name}", car)
    t0 = scans[0].t_recv
    dur = scans[-1].t_recv - t0
    print(f"{len(scans)} scans over {dur:.0f} s, {len(cmds)} commands, {len(events)} events")
    start = time.monotonic()
    for i, s in enumerate(scans):
        if view.closed:
            break
        wait = (s.t_recv - t0) / a.speed - (time.monotonic() - start)
        if wait > 0:
            view.plt.pause(wait)
        k = np.searchsorted(cmds[:, 0], s.t_recv) - 1 if len(cmds) else -1
        c = cmds[k] if k >= 0 else (0, 0, 0, 0)
        view.update(s, f"t = {s.t_recv - t0:6.1f} s of {dur:.0f}   scan {i + 1}/{len(scans)}\n"
                       f"steer {c[1]:+.2f}  throttle {c[2]:+.2f}  {'GO' if c[3] else 'STOPPED'}")
    view.plt.pause(0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__[__doc__.index("Keys"):])
    ap.add_argument("car", nargs="?", help="SSH alias of your car, or deepracer@<address>")
    ap.add_argument("--cap", type=float, default=None,
                    help="max |throttle| (default: 0.15 above where your car starts to move)")
    ap.add_argument("--step", type=float, default=0.02, help="throttle step per key press")
    ap.add_argument("--steer-max", type=float, default=1.0, help="steering at full key")
    ap.add_argument("--car-file", default=None,
                    help="cars/<name>.json (default: your car's own, from setup_car.py)")
    ap.add_argument("--no-record", action="store_true", help="do not record this drive")
    ap.add_argument("--map", metavar="NAME", help="map your track while you drive (Part 2)")
    ap.add_argument("--width", type=float, help="with --map: your lane's width [m]")
    ap.add_argument("--replay", help="show a recorded drive instead (no car needed)")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed factor")
    a = ap.parse_args()
    if a.replay:
        show_replay(a)
    elif a.car:
        if a.map and not a.width:
            ap.error("--map needs --width: your lane's width in metres, as you taped it")
        if a.car_file is None:
            own = HERE / "cars" / f"{a.car.split('@')[-1]}.json"
            a.car_file = str(own) if own.exists() else "nominal"
        drive(a)
    else:
        ap.error("give your car's SSH alias, or --replay FILE")


if __name__ == "__main__":
    main()

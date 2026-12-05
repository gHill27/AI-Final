"""What happened on the link during a recorded drive or run. Provided.

    python3 diagnose.py logs/drive-racer-3-7-20261203-1022.rbelog
    python3 diagnose.py --live racer-3-7        # a 60 s link test; the car never moves

--live connects to the car, sends commands 20 times a second with the
throttle held at 0 (the wheels stay still), for 30 s with no window and then
30 s with a window redrawing like drive.py's, records it all to logs/, and
analyses that recording. If only the second half has trouble, the window is
what gets in the way on this computer.

Every recording holds each command the laptop sent, the car's receipt for
each command it got (its "sync" answer), the car's status 20 times a second
(which command it is acting on, and its state), its LiDAR scans and its log.
From those, second by second:

    sent      commands the laptop sent (should be ~20)
    got       commands the car confirmed it received
    up        laptop -> car: how late the worst command arrived [ms], by the
              car's own clock (synced to the laptop's from the fastest round trip)
    down      car -> laptop: how late the worst answer arrived [ms]
    scans     LiDAR scans that reached the laptop (should be ~7)
    asked     steer and throttle the laptop asked for, at the end of the second
    did       steer and throttle the car actually sent to its servos then
    car       the car's state: LIVE (driving), DEADMAN (throttle held at 0 by
              the laptop: STOPPED), STALE (no fresh command for 200 ms: the
              watchdog holds the steering and cuts the throttle), IDLE

The car logs every STALE: those are the moments the car really stopped
obeying. The verdict times each one with the car's own clock (from its status
packets: its log lines can reach the laptop late), and says whether they matter.
A short STALE now and then (under half a second, at most about once a minute)
is a Wi-Fi hiccup: the car brakes for a moment, then obeys the next command.
More, or longer, has a cause, and the verdict names it.
"""

import argparse
import collections
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from link import EVENT, RX, TX, read_log  # noqa: E402
from protocol import CommandGate, unpack_any, unpack_cmd  # noqa: E402

NAMES = CommandGate.NAMES
LATE_MS = 150      # commands come every 50 ms and the watchdog fires after 200 ms without one
SETTLE = 5.0       # [s] after the car's first answer: the car side is still starting
SHORT = 0.5        # [s] a STALE this short, about once a minute at most, is a Wi-Fi hiccup
LIVE, DEADMAN, STALE = CommandGate.LIVE, CommandGate.DEADMAN, CommandGate.STALE


def analyse(path):
    meta, recs = read_log(path)
    if not recs:
        raise SystemExit(f"{path}: empty recording")
    t0 = recs[0][0]
    sent = []                       # (t, seq, armed, steer, throttle)
    got = []                        # (t_recv, seq, trip, up, down), once synced below
    status = []                     # (t_recv, seq, age, state, steer, throttle, t_car)
    scans, events = [], []
    for t, kind, p in recs:
        if kind == TX:
            c = unpack_cmd(p)
            if c is not None:
                sent.append((t - t0, c[0], c[4], c[2], c[3] if c[4] else 0.0))
        elif kind == RX:
            k, v = unpack_any(p)
            if k == "sync":
                got.append((t - t0, v[0], t - v[1], v[2] - t0, v[1] - t0))
            elif k == "status":
                status.append((t - t0, v[0], t - v[1], v[5], v[3], v[4], v[2] - t0))
            elif k == "scan":
                scans.append(t - t0)
        else:
            events.append((t - t0, p))
    # The car's clock -> the laptop's: from the fastest round trip, which
    # leaves the least room for asymmetry.
    if got:
        best = min(got, key=lambda g: g[2])
        offset = best[3] - (best[4] + best[2] / 2)
        got = [(tr, seq, trip, tc - offset - ts, tr - (tc - offset))
               for tr, seq, trip, tc, ts in got]       # ..., up, down
        status = [x[:6] + (x[6] - offset,) for x in status]   # t_car on the laptop's clock
    else:
        status = [x[:6] + (x[0],) for x in status]
    return meta, t0, sent, got, status, scans, events


def car_states(events):
    """[(t, state)] from the car's log lines."""
    out = []
    for t, e in events:
        line = e.get("line", "") if e.get("event") == "car_log" else ""
        for name in NAMES.values():
            if line.startswith(f"[carlink] {name} "):
                out.append((t, name))
    return out


def stale_spells(status, t_first, t_end):
    """[(t, duration, driving)]: each time the car stopped obeying (STALE, then
    IDLE if it lasted), until a fresh command reached it. Timed by the car's
    clock from its status packets, 20 a second, so to within 0.05 s. duration
    is None if the recording ended first; driving: the throttle was live just
    before. Only between t_first and t_end (after that the laptop has quit)."""
    spells, start, driving, prev = [], None, False, None
    for x in sorted(status, key=lambda x: x[6]):
        t, state = x[6], x[3]
        if state in (LIVE, DEADMAN):
            if start is not None:
                spells.append((start, t - start, driving))
                start = None
        elif state == STALE and start is None and prev in (LIVE, DEADMAN):
            start, driving = t, prev == LIVE
        prev = state
    if start is not None:
        spells.append((start, None, driving))
    return [sp for sp in spells if t_first < sp[0] <= t_end]


def late_outside(spells, got, t_first, t_end):
    """Commands that reached the car late (over LATE_MS), other than the bunch
    that arrives together at the end of a STALE: lateness that went on while
    the car was obeying, which delays everything the controller does."""
    windows = [(t, t + (math.inf if d is None else d) + 0.2) for t, d, _ in spells]
    n = 0
    for tr, _, _, up, down in got:
        t_car = tr - down                        # when it reached the car, laptop's clock
        if (t_first < t_car <= t_end and up > LATE_MS / 1000
                and not any(a <= t_car <= b for a, b in windows)):
            n += 1
    return n


def harmless(spells, n_logged, sent, got, t_first, t_end):
    """A short STALE now and then: each under SHORT, at most one per started
    minute, every one of them timed (none lost from the status packets), and
    the commands on time otherwise (at most 1 % late)."""
    n = max(len(spells), n_logged)
    minutes = max(1, math.ceil((t_end - t_first) / 60))
    n_sent = sum(1 for x in sent if t_first < x[0] <= t_end)
    return (0 < n <= minutes and len(spells) == n
            and all(d is not None and d <= SHORT for _, d, _ in spells)
            and late_outside(spells, got, t_first, t_end) <= 0.01 * n_sent)


def describe(spell, linktest):
    t, d, driving = spell
    how = "" if linktest else (", while driving" if driving else ", while stopped")
    long = f"for {d:.2f} s" if d is not None else "until the recording ended"
    return f"at {t:.1f} s, {long}{how}"


def per_second(sent, got, status, scans, states, t_end):
    n = int(np.ceil(t_end)) + 1
    rows = []
    for s in range(n):
        inb = lambda t: s <= t < s + 1
        se = [x for x in sent if inb(x[0])]
        go = [x for x in got if inb(x[0])]
        st = [x for x in status if inb(x[0])]
        up = np.array([x[3] for x in go]) * 1000
        down = np.array([x[4] for x in go]) * 1000
        stc = collections.Counter(NAMES.get(x[3], "?") for x in st)
        rows.append(dict(
            s=s, sent=len(se), armed=sum(x[2] for x in se), got=len(go),
            up=float(up.max()) if len(up) else np.nan,
            down=float(down.max()) if len(down) else np.nan,
            scans=sum(inb(x) for x in scans),
            stale=sum(1 for t, name in states if inb(t) and name == "STALE"),
            car=stc.most_common(1)[0][0] if stc else "-",
            asked=(se[-1][3], se[-1][4]) if se else (np.nan, np.nan),
            did=(st[-1][4], st[-1][5]) if st else (np.nan, np.nan)))
    return rows


def classify(r):
    """One second's verdict: why the car went STALE, if it did; else how the
    link looked."""
    if r["sent"] < 10:
        cause = "laptop sent few commands"
    elif r["got"] < 0.2 * r["sent"]:
        cause = "commands lost on the way" if r["scans"] else "car silent"
    elif r["up"] > LATE_MS:
        cause = "commands late"
    elif r["got"] < 0.8 * r["sent"]:
        cause = "some commands lost"
    elif r["stale"]:
        cause = "car busy"
    elif r["down"] > LATE_MS or r["scans"] < 4:
        cause = "answers late"
    else:
        cause = "ok"
    return cause


ADVICE = {
    "laptop sent few commands":
        "The laptop stopped sending commands for a while: the program was stuck, or the "
        "computer was too busy. Close other programs; send the recording to the TA.",
    "commands lost on the way":
        "The laptop kept sending, the car kept sending scans back, but the commands did not "
        "reach the car: the Wi-Fi drops traffic towards the car. Try the phone hotspot for "
        "both, and run `python3 setup_car.py <car> --check` (it checks the car's Wi-Fi power "
        "saving).",
    "car silent":
        "Nothing came back from the car: the Wi-Fi dropped, or the car lost power.",
    "commands late":
        "Commands reached the car late, in bursts, so its watchdog took over between them "
        "(throttle 0, steering held where it was). That is Wi-Fi power saving or a congested "
        "network. Run `python3 setup_car.py <car> --check`; on a Linux laptop also check its "
        "own Wi-Fi: `iw dev` names it, `iw dev <name> get power_save` must say off "
        "(`sudo iw dev <name> set power_save off`). If power saving is off on both, connect "
        "the car and the laptop to your phone's hotspot and try again: if that helps, your "
        "Wi-Fi is busy, or the router is far from the track. Turning off the laptop's "
        "Bluetooth can help too: on many laptops it shares the radio with the Wi-Fi.",
    "some commands lost":
        "Some commands were lost on the Wi-Fi: move closer to the router, or use the hotspot.",
    "car busy":
        "Commands left the laptop and reached the car in time, yet the car's watchdog fired: "
        "the car itself was too busy to read them. Send the recording to the TA.",
    "answers late":
        "The car obeyed throughout, but its scans and answers reached the laptop late: Wi-Fi "
        "trouble towards the laptop (on Linux, check the laptop's Wi-Fi power saving: `iw dev` "
        "names the interface, `iw dev <name> get power_save` must say off). It does not stop "
        "the car, but it makes the car's position reach your controller late.",
}


def live_test(car, seconds=60.0):
    """Record a link test; returns the recording's path. Throttle 0 throughout."""
    import datetime
    import time
    from link import CarLink, Recorder
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = pathlib.Path(__file__).resolve().parent / "logs" / f"linktest-{car.split('@')[-1]}-{stamp}.rbelog"
    rec = Recorder(path, dict(kind="linktest", car=car, started=stamp))
    print(f"connecting to {car} ...")
    link = CarLink(car, cap=0.0, recorder=rec, log=lambda m: None)
    link.start_sender()
    half = seconds / 2
    try:
        print(f"{half:.0f} s without a window ...")
        rec.event("phase", what="no window")
        t_end = time.time() + half
        while time.time() < t_end:
            link.set_command(0.0, 0.0, False)
            link.poll()
            time.sleep(0.05)
        print(f"{half:.0f} s with a window, as in drive.py (leave it alone) ...")
        rec.event("phase", what="window")
        from actuation import CarModel
        from drive import DriveView
        view = DriveView(f"link test {car}", CarModel.load("nominal"))
        t_end, t_draw, last = time.time() + half, 0.0, None
        while time.time() < t_end and not view.closed:
            link.set_command(0.0, 0.0, False)
            for kind, v in link.poll():
                if kind == "scan":
                    last = v
            if time.time() - t_draw > 0.1:
                t_draw = time.time()
                view.update(last, f"link test: {t_end - time.time():4.0f} s left", "LINK TEST", "0.4")
            time.sleep(0.05)
        view.plt.close("all")
    finally:
        link.close()
        rec.close()
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__[__doc__.index("Every"):])
    ap.add_argument("log", nargs="?", help="a recording, logs/*.rbelog")
    ap.add_argument("--live", metavar="CAR", help="run a 60 s link test with this car first")
    ap.add_argument("--all", action="store_true", help="print every second, not only changes")
    a = ap.parse_args()
    if a.live:
        a.log = live_test(a.live)
        print()
    elif not a.log:
        ap.error("give a recording, or --live CAR")
    meta, t0, sent, got, status, scans, events = analyse(a.log)
    t_end = max(x[0] for x in sent) if sent else 0.0
    print(f"{pathlib.Path(a.log).name}: car {meta.get('car')}, {t_end:.0f} s, "
          f"{len(sent)} commands sent, {len(got)} confirmed by the car, {len(scans)} scans")
    if not got:
        print("VERDICT: the car never confirmed a command: the link never worked.")
        return
    up = np.array([x[3] for x in got]) * 1000
    down = np.array([x[4] for x in got]) * 1000
    print(f"laptop -> car: median {np.median(up):.0f} ms, 95 % {np.percentile(up, 95):.0f} ms, "
          f"worst {up.max():.0f} ms;  car -> laptop: median {np.median(down):.0f} ms, "
          f"95 % {np.percentile(down, 95):.0f} ms, worst {down.max():.0f} ms")
    print("car log:")
    for t, e in events:
        if e.get("event") == "car_log":
            print(f"  {t:6.1f} s  {e['line']}")
        elif e.get("event") == "phase":
            print(f"  {t:6.1f} s  --- link test: {e['what']} ---")
    states = car_states(events)
    t_first = got[0][0] + SETTLE             # before this the car side was still starting
    rows = per_second(sent, got, status, scans, states, t_end)
    print("\n   s  sent armed  got   up ms  down ms  scans   asked s/t    did s/t    car      "
          "STALE  verdict")
    prev, causes = None, collections.Counter()
    for r in rows[:-1]:                      # the last second is cut short
        v = "starting" if r["s"] + 1 <= t_first else classify(r)
        if r["stale"]:
            causes[v] += r["stale"]
        key = (v, r["car"])
        if a.all or key != prev or v not in ("ok", "starting") or r["stale"]:
            print(f"{r['s']:4d}  {r['sent']:4d} {r['armed']:5d} {r['got']:4d}  {r['up']:6.0f}  "
                  f"{r['down']:7.0f}  {r['scans']:5d}  {r['asked'][0]:+.2f} {r['asked'][1]:.2f}  "
                  f"{r['did'][0]:+.2f} {r['did'][1]:.2f}  {r['car']:8s} {r['stale'] or '':5}  {v}")
        prev = key
    print()
    stale_t = [t for t, name in states if name == "STALE" and t_first < t <= t_end]
    spells = stale_spells(status, t_first, t_end)
    if not stale_t and not spells:
        print("VERDICT: the car never went STALE: every command reached it in time.")
        late = sum(1 for r in rows[:-1] if r["s"] + 1 > t_first and classify(r) == "answers late")
        if late:
            print(f"({late} second{'' if late == 1 else 's'} had late answers. "
                  f"{ADVICE['answers late']})")
        print("If the car still did not do what you asked, the problem is on the car "
              "(calibration, servo cables, drive battery): tell the TA.")
        return
    linktest = meta.get("kind") == "linktest"
    n = max(len(stale_t), len(spells))
    span = t_end - t_first
    if harmless(spells, len(stale_t), sent, got, t_first, t_end):
        if n == 1:
            print(f"VERDICT: the car went STALE once, {describe(spells[0], linktest)}: it cut "
                  f"the throttle and held its steering until the next command arrived, then "
                  f"obeyed again.")
        else:
            print(f"VERDICT: the car went STALE {n} times in {span:.0f} s, each time for less "
                  f"than {SHORT} s, then obeyed again:")
            for sp in spells:
                print(f"  {describe(sp, linktest)}")
        if not linktest and not any(driving for _, _, driving in spells):
            print("The car was stopped then, so it changed nothing.")
        print(f"A short STALE now and then is normal on Wi-Fi: there is nothing to fix. "
              f"Mention it in your report: it is part of the reality gap. It needs fixing if "
              f"it happens more than once a minute, or lasts longer than {SHORT} s.")
        return
    worst = max(causes, key=causes.get) if causes else "car busy"
    if n == 1:
        print(f"VERDICT: the car went STALE once in {span:.0f} s: it cut the throttle and held "
              f"its steering until a fresh command arrived. Mostly '{worst}'.")
    else:
        print(f"VERDICT: the car went STALE {n} times in {span:.0f} s: each time it cut the "
              f"throttle and held its steering until a fresh command arrived. Mostly '{worst}'.")
    timed = [d for _, d, _ in spells if d is not None]
    if len(timed) > 1:
        print(f"Longest {max(timed):.2f} s, {sum(timed):.1f} s in all:")
    for sp in spells[:10]:
        print(f"  {describe(sp, linktest)}")
    if len(spells) > 10:
        print(f"  ... and {len(spells) - 10} more")
    if len(stale_t) > len(spells):
        print(f"  ({len(stale_t) - len(spells)} more in the car's log only: their status "
              f"packets were lost)")
    late = late_outside(spells, got, t_first, t_end)
    if late:
        print(f"Besides, {late} commands reached the car more than {LATE_MS} ms late while it "
              f"was obeying: that delays everything your controller does.")
    print(ADVICE.get(worst, ADVICE["car busy"]))


if __name__ == "__main__":
    main()

"""Plot a run from its log: the path on the track, and e_y and speed along the lap.

    python3 plot_run.py logs/20261118-141502-real-hw08_mpc.csv
    python3 plot_run.py logs/A.csv logs/B.csv          # several runs, overlaid

Writes a .png next to the (first) log, or to --out. Works for every world:
where the true state was logged (sim, gray), the plot uses it; on the car it
uses the estimate.
"""

import argparse
import csv
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from worlds import load_track  # noqa: E402


def read(path):
    path = pathlib.Path(path)
    rows = list(csv.DictReader(open(path)))
    cols = {k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows])
            for k in rows[0] if k != "event"}
    cols["event"] = np.array([r["event"] for r in rows])
    meta = json.loads(path.with_suffix(".json").read_text())
    return cols, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args(argv)

    runs = [read(p) for p in a.logs]
    track = load_track(runs[0][1]["track"])
    L = track.length
    fig = plt.figure(figsize=(13, 6.5))
    gs = fig.add_gridspec(2, 2, width_ratios=(1.25, 1))
    ax_map, ax_e, ax_v = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    left, right = track.walls()
    ax_map.plot(*left.T, "k", lw=1.5)
    ax_map.plot(*right.T, "k", lw=1.5)
    ax_map.plot([left[0, 0], right[0, 0]], [left[0, 1], right[0, 1]], c="tab:red", lw=2)
    vmax = max(np.nanmax(c["v"]) for c, _ in runs)
    for k, (c, meta) in enumerate(runs):
        truth = np.isfinite(c["true_px"]).any()
        px, py = (c["true_px"], c["true_py"]) if truth else (c["px"], c["py"])
        v = c["true_v"] if truth else c["v"]
        e = c["true_e_y"] if truth else c["e_y"]
        label = f"{meta['controller'].split('/')[-1][:-3]} | {meta['world']} | " \
                f"{meta['opts'].get('speed', '')} m/s" + \
                ("" if meta.get("predict", True) else " | no predictor")
        if len(runs) == 1:
            sc = ax_map.scatter(px, py, c=v, s=4, cmap="viridis", vmin=0, vmax=vmax)
            fig.colorbar(sc, ax=ax_map, shrink=0.6, label="speed [m/s]")
        else:
            ax_map.plot(px, py, lw=1, label=label)
        crash = c["event"] == "crash"
        ax_map.plot(px[crash], py[crash], "x", c="tab:red", ms=9, mew=2)
        s_lap = c["s"] - c["lap"] * L        # not wrapped: just behind the line stays < 0
        for lap in np.unique(c["lap"]):
            m = c["lap"] == lap
            kw = dict(lw=1, c=f"C{k}", alpha=0.4 + 0.6 * (lap == c["lap"].max()))
            ax_e.plot(s_lap[m], e[m], **kw, label=label if lap == 0 else None)
            ax_v.plot(s_lap[m], v[m], **kw)
    room = track.width / 2 - runs[0][1]["car"]["width"] / 2
    for ax_y in (room, -room):
        ax_e.axhline(ax_y, c="tab:red", lw=0.8, ls="--")
    ax_map.set_aspect("equal")
    ax_map.set_title(f"track {track.name}; crashes marked x")
    if len(runs) > 1:
        ax_map.legend(fontsize=8, loc="upper left")
    ax_e.set_ylabel("e_y [m] (dashed: a wall)")
    ax_e.legend(fontsize=8)
    ax_v.set_ylabel("speed [m/s]")
    ax_v.set_xlabel("s along the lap [m]")
    for ax in (ax_map, ax_e, ax_v):
        ax.grid(alpha=0.3)
    s0 = runs[0][1].get("summary", {})
    fig.suptitle(f"laps {s0.get('lap_times')}  crashes {s0.get('crashes')}  "
                 f"mean |e_y| {s0.get('mean_abs_e_y')} m", fontsize=10)
    out = pathlib.Path(a.out) if a.out else pathlib.Path(a.logs[0]).with_suffix(".png")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

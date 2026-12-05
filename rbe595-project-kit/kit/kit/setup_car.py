"""Set up your car for the project, then check it. Run it on your laptop:

    python3 setup_car.py racer-3-7               # set up, then check
    python3 setup_car.py racer-3-7 --check       # check only, change nothing
    python3 setup_car.py racer-3-7 --wheels-up   # also move the steering and
                                                 # the wheels: CAR ON A BOX!

`racer-3-7` is your car's SSH alias (see the handout) or deepracer@<address>.
Run it again whenever you like: it changes only what is not set up yet.

What it changes on the car, and why:
  1. copies the car's half of the link to ~/rbe595/car/ (no root needed);
  2. checks that the car's software can start its LiDAR. The image's launcher
     asks for a LiDAR program that the image does not ship, and then the whole
     DeepRacer service dies at boot, servos included. The course's car setup
     already edits the launcher to start the one it ships (rplidar_composition);
     if nobody has, this script makes the same edit;
  3. keeps the car's ROS 2 traffic on the car. By default ROS 2 talks to every
     machine on the Wi-Fi, so two cars on one network would steer each other;
  4. restarts the car's software if 2 or 3 changed anything;
  5. turns off the car's Wi-Fi power saving, if it is on: a dozing radio
     delivers commands late and in bursts, and the car's watchdog stops it.
Then it checks: the car's steering and speed calibration, the link, the LiDAR
(rate, beams), the round trip, the drive battery and the tail light. With
--wheels-up it also checks that the wheels stand still at throttle 0, and turn
the right way.
"""

import argparse
import pathlib
import shlex
import subprocess
import sys
import threading
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from link import CAR_DIR, SSH_OPTS, CarLink  # noqa: E402

CARS = HERE / "cars"


def car_name(car):
    """cars/<this>.json is the car's file: its SSH alias, or its address."""
    return car.split("@")[-1]


def save_start_throttle(car, start):
    """Write the measured start of motion into cars/<car>.json (created from
    nominal.json the first time). Only the throttle map's deadband changes."""
    import json
    path = CARS / f"{car_name(car)}.json"
    d = json.loads((path if path.exists() else CARS / "nominal.json").read_text())
    d["name"] = car_name(car)
    cmd, spd = d["throttle"]["command"], d["throttle"]["speed"]
    d["throttle_start_wheels_up"] = start
    if len(cmd) > 3:
        # A map measured on the floor already: keep it (the start of motion
        # with the wheels in the air is lower than on the floor anyway).
        path.write_text(json.dumps(d, indent=2) + "\n")
        return path
    top = spd[-1] if spd[-1] > 0 else 4.0
    d["throttle"] = {"command": [0.0, start, 1.0], "speed": [0.0, 0.0, top],
                     "note": f"start of motion {start:.2f}, wheels up (setup_car.py); "
                             f"the speeds are placeholders until system ID"}
    path.write_text(json.dumps(d, indent=2) + "\n")
    return path

CAR_FILES = ["protocol.py", "carlink.py", "run_carlink.sh"]
RPLIDAR_DIR = "/opt/ros/jazzy/lib/rplidar_ros"
LAUNCHER = "/opt/aws/deepracer/lib/deepracer_launcher/share/deepracer_launcher/launch/deepracer_launcher.py"
DROPIN_DIR = "/etc/systemd/system/deepracer-core.service.d"
DROPIN = f"{DROPIN_DIR}/rbe595.conf"
DROPIN_TEXT = ("# RBE595: keep ROS 2 discovery on this car, so that cars on one Wi-Fi\n"
               "# never see each other's topics.\n"
               "[Service]\nEnvironment=ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST\n")


def ssh(car, cmd, check=True, timeout=60):
    r = subprocess.run(["ssh", *SSH_OPTS, car, cmd], capture_output=True, text=True,
                       timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"on the car: {cmd}\n{r.stdout}{r.stderr}")
    return r


def step(msg):
    print(f"-- {msg}", flush=True)


def fail(msg):
    print(f"\nFAILED: {msg}", flush=True)
    sys.exit(1)


def check_access(car):
    step(f"SSH to {car}")
    try:
        r = ssh(car, "echo ok; lsb_release -ds; echo $ROS_DISTRO; "
                     "test -d /opt/aws/deepracer && echo deepracer; "
                     "test -f /opt/ros/jazzy/setup.bash && echo jazzy; "
                     "sudo -n true 2>/dev/null && echo sudo; "
                     "systemctl is-active deepracer-core", check=False, timeout=20)
    except subprocess.TimeoutExpired:
        fail(f"no answer from {car}. Is the car on, and on the same network as this laptop?")
    if not r.stdout.startswith("ok"):
        fail(f"cannot log in to {car} without a password:\n{r.stderr.strip()}\n"
             f"Set up your SSH key first (handout, step 1): ssh-copy-id {car}")
    out = r.stdout.split()
    print(f"   {r.stdout.splitlines()[1]}; DeepRacer stack: "
          f"{'yes' if 'deepracer' in out else 'NO'}; ROS 2 Jazzy: "
          f"{'yes' if 'jazzy' in out else 'NO'}; service: {out[-1]}")
    if "deepracer" not in out or "jazzy" not in out:
        fail("this is not the course's car image (Ubuntu 24.04, ROS 2 Jazzy). Ask the TA.")
    return "sudo" in out


def copy_files(car):
    step("copying the car's half of the link")
    ssh(car, f"mkdir -p ~/{CAR_DIR}")
    files = [str(HERE / "car" / f) for f in CAR_FILES]
    r = subprocess.run(["scp", "-q", *SSH_OPTS, *files, f"{car}:{CAR_DIR}/"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        fail(f"scp failed: {r.stderr}")
    print(f"   {', '.join(CAR_FILES)} -> ~/{CAR_DIR}/")


def fix_system(car, has_sudo):
    """Returns True if the DeepRacer service must restart."""
    step("checking the LiDAR program and ROS 2 discovery")
    r = ssh(car, f"grep -qs \"executable='rplidar_composition'\" {LAUNCHER} && echo edited; "
                 f"test -e {RPLIDAR_DIR}/rplidar_node && echo node; "
                 f"test -x {RPLIDAR_DIR}/rplidar_composition && echo comp; "
                 f"test -f {LAUNCHER} && echo launcher; "
                 f"grep -qs LOCALHOST {DROPIN} && echo dropin", check=False)
    have = r.stdout.split()
    todo = []
    if "comp" not in have:
        fail(f"no LiDAR driver in {RPLIDAR_DIR} (sudo apt install ros-jazzy-rplidar-ros). "
             f"Ask the TA.")
    if "edited" not in have and "node" not in have:
        # The course's setup notes edit the launcher to start the driver the
        # image ships (rplidar_composition); do the same if nobody has yet.
        if "launcher" not in have:
            fail(f"no DeepRacer launcher at {LAUNCHER}. Ask the TA.")
        todo.append(("the launcher starts rplidar_composition",
                     f"sudo sed -i \"s/executable='rplidar_node'/executable='rplidar_composition'/\" "
                     f"{LAUNCHER}"))
    if "dropin" not in have:
        todo.append(("ROS 2 discovery on the car only",
                     f"sudo mkdir -p {DROPIN_DIR} && printf %s {shlex.quote(DROPIN_TEXT)}"
                     f" | sudo tee {DROPIN} >/dev/null && sudo systemctl daemon-reload"))
    if not todo:
        print("   already set up")
        return False
    if not has_sudo:
        fail("the car needs fixes that require sudo, and sudo asks for a password.\n"
             "Log in (ssh) and run these yourself, then run this script again:\n  "
             + "\n  ".join(cmd for _, cmd in todo))
    for what, cmd in todo:
        ssh(car, cmd)
        print(f"   fixed: {what}")
    return True


def restart(car):
    step("restarting the car's software (about 30 s)")
    ssh(car, "sudo systemctl reset-failed deepracer-core; sudo systemctl restart deepracer-core",
        check=False)
    for _ in range(30):
        time.sleep(2)
        r = ssh(car, "systemctl is-active deepracer-core", check=False)
        if r.stdout.strip() == "active":
            time.sleep(8)                        # its nodes are still starting
            print("   running")
            return
    fail("the DeepRacer service did not start. On the car: journalctl -u deepracer-core -b")


CALIBRATION = "/opt/aws/deepracer/calibration.json"
SPEED_CALIBRATION_HELP = """\
   Fix it in the car's device console, with the car still on the box:
     1. in a browser on the same Wi-Fi, open https://<your car's address> (accept the
        certificate warning) and log in with the car's password;
     2. open Calibration, then Calibrate speed, and follow its steps: first the
        STOPPED value, until the wheels do not move at all; then the FORWARD
        direction, until the wheels turn forwards; then the maximum speeds;
     3. run this again:  python3 setup_car.py {car} --check --wheels-up"""


def check_calibration(car):
    """Print the car's stored servo and speed calibration, and flag values that
    cannot be right. Returns the parsed calibration, or None."""
    import json
    step("the car's steering and speed calibration")
    r = ssh(car, f"cat {CALIBRATION}", check=False)
    try:
        cal = json.loads(r.stdout)["Calibration"]
        motor, servo = cal["Motor"], cal["Servo"]
    except (ValueError, KeyError):
        print(f"   could not read {CALIBRATION}: calibrate the car in its device console")
        return None
    us = lambda v: v / 1000.0                        # the file is in ns: print microseconds
    print(f"   speed:    stopped {us(motor['mid']):.0f} us, ends "
          f"{us(motor['min']):.0f} / {us(motor['max']):.0f} us, polarity {motor['polarity']:+d}")
    print(f"   steering: centre  {us(servo['mid']):.0f} us, ends "
          f"{us(servo['min']):.0f} / {us(servo['max']):.0f} us, polarity {servo['polarity']:+d}")
    odd = []
    for name, c in (("speed", motor), ("steering", servo)):
        if not c["min"] < c["mid"] < c["max"]:
            odd.append(f"{name}: the middle is not between the ends")
        if not 1_380_000 <= c["mid"] <= 1_560_000:
            odd.append(f"{name}: the middle ({us(c['mid']):.0f} us) is far from the usual "
                       f"1450-1500 us")
    for o in odd:
        print(f"   SUSPICIOUS: {o}")
    return cal


def check_wifi(car, has_sudo, change):
    """The car's Wi-Fi power saving: it makes the car's radio doze, and then
    commands reach it late and in bursts, and its 0.2 s watchdog stops it.
    Turn it off now (iw) and for good (NetworkManager), if allowed to change."""
    step("Wi-Fi power saving")
    r = ssh(car, "iw dev mlan0 get power_save 2>/dev/null || sudo -n iw dev mlan0 get power_save; "
                 "nmcli -t -f NAME,DEVICE con show --active | grep ':mlan0$' | cut -d: -f1",
            check=False)
    lines = r.stdout.strip().splitlines()
    state = next((ln.split(":")[-1].strip() for ln in lines if "Power save" in ln), "unknown")
    con = next((ln for ln in lines if "Power save" not in ln), "")
    print(f"   the car's: {state}")
    if state == "on" and change and has_sudo and con:
        ssh(car, f"sudo iw dev mlan0 set power_save off; "
                 f"sudo nmcli con modify {shlex.quote(con)} 802-11-wireless.powersave 2", check=False)
        print(f"   fixed: turned off, now and for the connection {con!r}")
    elif state == "on":
        print("   ON: commands may reach the car late. Run this script without --check to fix it.")
    if sys.platform.startswith("linux"):           # this laptop's own Wi-Fi
        try:
            dev = subprocess.run(["iw", "dev"], capture_output=True, text=True, timeout=5).stdout
            for name in [ln.split()[1] for ln in dev.splitlines() if ln.strip().startswith("Interface")]:
                ps = subprocess.run(["iw", "dev", name, "get", "power_save"], capture_output=True,
                                    text=True, timeout=5).stdout.strip()
                print(f"   this laptop's ({name}): {ps.split(':')[-1].strip() or 'unknown'}")
                if ps.endswith("on"):
                    print(f"   ON: the car's scans and answers may reach this laptop late, in bursts.\n"
                          f"   Turn it off: sudo iw dev {name} set power_save off  (until the next reboot)")
        except (OSError, subprocess.SubprocessError):
            pass


def check_link(car, wheels_up):
    step("starting the link")
    try:
        # The throttle sweep of --wheels-up needs the whole range; otherwise
        # nothing here ever arms the throttle.
        link = CarLink(car, cap=1.0 if wheels_up else 0.25, log=lambda m: None)
    except ConnectionError as e:
        fail(str(e))
    link.start_sender()           # keeps the link alive, also while we wait for a key
    ok = True
    try:
        t_end = time.time() + 6.0
        scans = []
        while time.time() < t_end:
            for kind, v in link.poll():
                if kind == "scan":
                    scans.append(v)
            time.sleep(0.05)
        rtts = np.array(link.clock.recent_rtts()) * 1000
        print(f"   round trip: median {np.median(rtts):.0f} ms, worst {rtts.max():.0f} ms "
              f"({len(rtts)} commands)" if len(rtts) else "   round trip: NO ANSWER")
        if not len(rtts):
            ok = False
            print("   The car gets nothing from this laptop. On campus or dorm Wi-Fi, use "
                  "your phone's hotspot for both (handout, step 2).")
        if scans:
            rate = (len(scans) - 1) / (scans[-1].t_recv - scans[0].t_recv)
            n_valid = np.mean([np.isfinite(s.ranges).sum() for s in scans])
            age = np.median([s.t_recv - s.t for s in scans]) * 1000
            print(f"   LiDAR: {rate:.1f} scans/s, {len(scans[-1].ranges)} beams, "
                  f"{n_valid:.0f} with a return, about {age:.0f} ms old on arrival")
            if rate < 5:
                ok = False
                print("   The LiDAR is slow or stalling: is its cable firmly in?")
        else:
            ok = False
            print("   LiDAR: NO SCANS. Is it plugged in? Is its motor spinning? If you "
                  "plugged it in after power-on, reboot the car.")
        if link.info is not None:
            bat = link.info[1]
            print(f"   battery level: {'unknown' if bat < 0 else bat}; "
                  f"CPU load {link.info[2]:.1f}")
        print("   tail light: green for 2 s")
        link.led(0, 255, 0)
        t_end = time.time() + 2.0
        while time.time() < t_end:
            link.poll()
            time.sleep(0.05)
        link.led(0, 0, 255)
        if wheels_up:
            start = wheels_up_test(link)
            if start is not None:
                print(f"   saved to {save_start_throttle(car, start).relative_to(HERE)}")
    finally:
        link.close()
    return ok


def wheels_up_test(link):
    step("wheels up: steering left, right, centre; then the throttle, rising slowly")
    input("   The car must be ON A BOX, wheels in the air, drive power ON.\n"
          "   Press Enter to start, Ctrl-C to skip: ")

    def hold(steer, throttle, seconds, stop=None):
        """Hold a command; True if `stop` was set meanwhile."""
        t_end = time.time() + seconds
        while time.time() < t_end:
            if stop is not None and stop.is_set():
                link.set_command(steer, 0.0, False)
                return True
            link.poll()
            link.set_command(steer, throttle, True)
            time.sleep(0.05)
        link.set_command(steer, 0.0, False)
        return False

    for name, s in (("left", 0.8), ("right", -0.8), ("centre", 0.0)):
        print(f"   steering {name}")
        hold(s, 0.0, 1.0)
    # Throttle 0 becomes the car's calibrated "stopped" pulse. If that is not
    # the speed controller's neutral, the wheels turn at 0, and nothing the
    # laptop sends (Space included) can stop them.
    print("   throttle 0, live, for 2 s")
    t_end = time.time() + 2.0
    while time.time() < t_end:
        link.poll()
        link.set_command(0.0, 0.0, True)
        time.sleep(0.05)
    link.set_command(0.0, 0.0, False)
    ans = input("   Were the wheels COMPLETELY still just now? [y/n] ")
    if ans.strip().lower() != "y":
        print("   The car's speed calibration is off: its 'stopped' value is not where its\n"
              "   speed controller stops. Space cannot stop the car until this is fixed.")
        print(SPEED_CALIBRATION_HELP.format(car=link.car))
        return None
    print("\n   Now the throttle rises by 0.05 every second, from 0.10. Small throttles do\n"
          "   nothing at all: the speed controller ignores them. Press Enter THE MOMENT\n"
          "   the wheels start to turn.")
    spinning = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.readline(), spinning.set()), daemon=True).start()
    start = None
    for k in range(19):
        t = round(0.10 + 0.05 * k, 2)
        print(f"   throttle {t:.2f}", flush=True)
        if hold(0.0, t, 1.0, spinning):
            start = t
            break
    hold(0.0, 0.0, 0.5)
    if start is None:
        print("   The wheels never turned, even at 1.0. Is the drive battery charged and\n"
              "   switched on? Did the car beep when you switched it on? Tell the TA.")
        return None
    ans = input(f"   The wheels started at about {start:.2f}. Did they spin FORWARD, the top of\n"
                f"   each wheel moving towards the front of the car? [y/n] ")
    if ans.strip().lower() != "y":
        print("   The car's speed calibration has the forward direction the wrong way round.")
        print(SPEED_CALIBRATION_HELP.format(car=link.car))
        return None
    print(f"   good. Your car starts moving at a throttle of about {start:.2f} with the wheels\n"
          f"   in the air (a little more on the floor).")
    return start


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("car", help="SSH alias of your car, or deepracer@<address>")
    ap.add_argument("--check", action="store_true", help="check only, change nothing")
    ap.add_argument("--wheels-up", action="store_true",
                    help="also test steering and throttle (car on a box!)")
    a = ap.parse_args()
    has_sudo = check_access(a.car)
    if not a.check:
        copy_files(a.car)
        if fix_system(a.car, has_sudo):
            restart(a.car)
    check_calibration(a.car)
    check_wifi(a.car, has_sudo, change=not a.check)
    ok = check_link(a.car, a.wheels_up)
    print("\nALL GOOD: your car is ready." if ok else "\nSOMETHING IS WRONG: see above.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

"""carlink: the car's half of the link to the laptop. Runs ON THE CAR.

The laptop starts it over SSH (kit/link.py); nobody runs it by hand:

    ssh racer 'source /opt/ros/jazzy/setup.bash; source /opt/aws/deepracer/lib/setup.bash;
               python3 -u ~/rbe595/car/carlink.py --port 40123 --cap 0.3'

What it does, in one UDP flow with the laptop:
  - forwards every LiDAR scan (/rplidar_ros/scan) to the laptop;
  - turns the laptop's commands into ServoCtrlMsg on /ctrl_pkg/servo_msg,
    through CommandGate (protocol.py): watchdog, throttle cap, deadman;
  - answers each command at once with a sync packet (the laptop's clock
    offset), sends a status per servo update and an info packet per second
    (drive battery, CPU load);
  - sets the tail light when asked.

The CAR sends first, to the SSH client's address and the given port, so the
car's firewall (ufw) sees an outgoing flow and lets the laptop's replies in:
no firewall rule is needed. The laptop learns the car's port from the line
"RBE595 CARLINK PORT <n>" printed on stdout.

It stops the car and exits when the laptop goes away: stdin closes (the SSH
session ended), or no command arrives for --exit-after s. On start, it stops
any other carlink or carserver, so that only one node drives the servos.
Its ROS discovery is limited to this machine, so that it never sees, or is
seen by, another car on the same Wi-Fi.
"""

import argparse
import os
import signal
import socket
import sys
import threading
import time

from protocol import (CommandGate, pack_info, pack_scan, pack_status, pack_sync,
                      ranges_to_mm, unpack_cmd, unpack_led)

LED_MAX = 10_000_000          # the servo board's PWM value for a fully lit channel
STOCK_LED = (0, 0, LED_MAX)   # the image's default tail light (led_values.json): blue


def stop_others(log):
    """SIGTERM any other carlink.py / carserver.py of this user."""
    me = os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "python" in cmd and ("carlink.py" in cmd or "carserver.py" in cmd):
            try:
                os.kill(int(pid), signal.SIGTERM)
                log(f"stopped an older {cmd.strip()[:80]!r} (pid {pid})")
            except OSError:
                pass
    time.sleep(0.3)


def laptop_address(given):
    if given:
        return given
    client = os.environ.get("SSH_CLIENT", "").split()
    if not client:
        sys.exit("carlink: no --laptop and no SSH_CLIENT: start it from the laptop over SSH")
    return client[0]


class Link:
    """The ROS-free part: socket, gate, packets. `publish(steer, throttle)` moves
    the servos, `set_led(r, g, b)` the tail light (0..255 per channel)."""

    def __init__(self, laptop, gate, publish, set_led, log=print):
        self.laptop, self.gate, self.publish, self.set_led, self.log = laptop, gate, publish, set_led, log
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", 0))
        self.sock.setblocking(False)
        self.port = self.sock.getsockname()[1]
        self.scans = 0
        self.state = None
        self.last_cmd_t = time.monotonic()      # grace period at start
        self.send_errors = 0

    def send(self, data):
        try:
            self.sock.sendto(data, self.laptop)
        except OSError as e:
            self.send_errors += 1
            if self.send_errors in (1, 10, 100) or self.send_errors % 1000 == 0:
                self.log(f"send failed ({e}); {self.send_errors} so far")

    def on_scan(self, stamp, scan_time, angle_min, inc, ranges, range_min, range_max):
        self.scans += 1
        self.send(pack_scan(self.scans, stamp, scan_time, angle_min, inc,
                            ranges_to_mm(ranges, range_min, range_max)))

    def drain(self):
        """Read every waiting packet. Commands are answered at once with a sync
        packet (so the laptop's clock offset does not include our tick)."""
        now = time.monotonic()
        while True:
            try:
                data, addr = self.sock.recvfrom(256)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                break
            if addr[0] != self.laptop[0]:
                continue                        # only our laptop drives this car
            cmd = unpack_cmd(data)
            if cmd is not None:
                self.send(pack_sync(cmd[0], cmd[1], time.time()))
                if self.gate.receive(cmd, now):
                    self.last_cmd_t = now
                continue
            led = unpack_led(data)
            if led is not None:
                self.set_led(*led)

    def step(self):
        """One servo update: drain, gate, publish, status. Returns how long
        the laptop has been silent [s]."""
        self.drain()
        now = time.monotonic()
        pub, steer, throttle, state = self.gate.output(now)
        if pub:
            self.publish(steer, throttle)
        if state != self.state:
            self.log(f"{self.gate.NAMES[state]}  (steer {steer:+.2f}, throttle {throttle:+.2f})")
            self.state = state
        if self.gate.last is not None:
            _, seq, t_send, *_ = self.gate.last
            self.send(pack_status(seq, t_send, time.time(), steer, throttle, state))
        return now - self.last_cmd_t

    def info(self, battery):
        try:
            load = os.getloadavg()[0]
        except OSError:
            load = -1.0
        self.send(pack_info(time.time(), battery, load, self.scans, self.gate.cap))


def watch_stdin(done):
    """Set `done` when stdin closes: the SSH session that started us is gone."""
    def run():
        try:
            while sys.stdin.buffer.read(1):
                pass
        except (OSError, ValueError):
            pass
        done.set()
    threading.Thread(target=run, daemon=True).start()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, required=True, help="the laptop's UDP port")
    ap.add_argument("--laptop", default="", help="the laptop's IP (default: the SSH client)")
    ap.add_argument("--cap", type=float, default=0.3, help="max |throttle|, in [0, 1]")
    ap.add_argument("--rate", type=float, default=20.0, help="servo updates per second")
    ap.add_argument("--watchdog", type=float, default=0.2, help="seconds without a command")
    ap.add_argument("--exit-after", type=float, default=5.0,
                    help="exit after this many seconds without a command")
    ap.add_argument("--scan-topic", default="/rplidar_ros/scan")
    ap.add_argument("--servo-topic", default="/ctrl_pkg/servo_msg")
    a = ap.parse_args()

    # Before rclpy starts: discovery on this machine only. The stock nodes
    # discover over the subnet, but they still find us through localhost.
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"

    def log(msg):
        print(f"[carlink] {msg}", flush=True)

    stop_others(log)

    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import LaserScan
    from deepracer_interfaces_pkg.msg import ServoCtrlMsg
    from deepracer_interfaces_pkg.srv import BatteryLevelSrv, SetLedCtrlSrv

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    done = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: done.set())
    watch_stdin(done)

    node = rclpy.create_node("rbe595_carlink")
    pub = node.create_publisher(
        ServoCtrlMsg, a.servo_topic, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    led_client = node.create_client(SetLedCtrlSrv, "/servo_pkg/set_led_state")
    bat_client = node.create_client(BatteryLevelSrv, "/i2c_pkg/battery_level")

    def publish(steer, throttle):
        msg = ServoCtrlMsg()
        # The DeepRacer's own convention is backwards: on ServoCtrlMsg, a NEGATIVE
        # throttle drives forward (deepracer_navigation_node says so; measured
        # on racer-1-1, Nov 25). Our protocol keeps + = forward, so flip here,
        # and only here.
        msg.angle, msg.throttle = float(steer), -float(throttle)
        pub.publish(msg)

    def set_led_pwm(r, g, b):
        if led_client.service_is_ready():
            req = SetLedCtrlSrv.Request()
            req.red, req.green, req.blue = int(r), int(g), int(b)
            return led_client.call_async(req)
        return None

    def set_led(r, g, b):
        set_led_pwm(*(c * LED_MAX // 255 for c in (r, g, b)))

    host = laptop_address(a.laptop)
    link = Link((host, a.port), CommandGate(cap=a.cap, watchdog=a.watchdog), publish, set_led,
                log=log)

    def on_scan(m):
        link.on_scan(m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, m.scan_time,
                     m.angle_min, m.angle_increment, m.ranges, m.range_min, m.range_max)

    node.create_subscription(LaserScan, a.scan_topic, on_scan, qos_profile_sensor_data)

    battery = [-1]
    pending = [None]

    def ask_battery():
        f = pending[0]
        if f is not None and f.done():
            try:
                battery[0] = int(f.result().level)
            except Exception:                    # noqa: BLE001
                battery[0] = -1
            pending[0] = None
        if pending[0] is None and bat_client.service_is_ready():
            pending[0] = bat_client.call_async(BatteryLevelSrv.Request())

    def safe_step():
        """An exception here must never leave the servos at their last command."""
        try:
            silent = link.step()
            if silent > a.exit_after:
                log(f"no command for {silent:.1f} s: exiting")
                done.set()
        except Exception as e:                   # noqa: BLE001
            log(f"update failed ({e!r}): throttle 0")
            try:
                publish(link.gate.steer_out, 0.0)
            except Exception:                    # noqa: BLE001
                pass

    def safe_info():
        try:
            ask_battery()
            link.info(battery[0])
        except Exception as e:                   # noqa: BLE001
            log(f"info failed ({e!r})")

    node.create_timer(1.0 / a.rate, safe_step)
    node.create_timer(1.0, safe_info)
    log(f"laptop {host}:{a.port}, cap {a.cap}, {a.rate:.0f} Hz, watchdog "
        f"{a.watchdog * 1000:.0f} ms; scans from {a.scan_topic}, servos on {a.servo_topic}")
    print(f"RBE595 CARLINK PORT {link.port}", flush=True)
    link.info(-1)                                # opens the flow through the firewall
    try:
        while not done.is_set():
            rclpy.spin_once(node, timeout_sec=0.005)
            link.drain()
    finally:
        try:
            for _ in range(3):                   # leave the car stopped
                publish(link.gate.steer_out, 0.0)
                time.sleep(0.02)
            log("stopped: throttle 0 sent")
            f = set_led_pwm(*STOCK_LED)
            t_end = time.monotonic() + 0.5
            while f is not None and not f.done() and time.monotonic() < t_end:
                rclpy.spin_once(node, timeout_sec=0.05)
        except Exception as e:                   # noqa: BLE001
            log(f"could not stop cleanly: {e!r}")
        link.sock.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

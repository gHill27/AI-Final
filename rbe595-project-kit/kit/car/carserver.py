"""carserver: UDP commands from the laptop -> the DeepRacer's servos, safely.

Runs ON THE CAR, as the deepracer user, with ROS 2 and the DeepRacer workspace
sourced. Every 1/rate s it drains the UDP socket, asks CommandGate (protocol.py)
what the servos may do, publishes that as a ServoCtrlMsg on /ctrl_pkg/servo_msg
(the topic servo_node listens to), and sends a status datagram back to the
laptop. Students never run or edit this.

    python3 carserver.py --cap 0.3

--cap limits |throttle| in the car's normalized units, whatever the laptop
sends. Stop with Ctrl-C: the throttle goes to zero before the node exits.
"""

import argparse
import signal
import socket
import time

from protocol import PORT, CommandGate, pack_status, unpack_cmd


class UdpCarServer:
    """The ROS-free part: socket, gate, status. `publish(steer, throttle)` is
    whatever moves the servos (a ROS publisher on the car, a list in tests)."""

    def __init__(self, gate, publish, port=PORT, host="0.0.0.0", log=print):
        self.gate, self.publish, self.log = gate, publish, log
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.client = None
        self.state = None
        self.received = self.rejected = 0

    def step(self):
        now = time.monotonic()
        while True:
            try:
                data, addr = self.sock.recvfrom(64)
            except BlockingIOError:
                break
            cmd = unpack_cmd(data)
            if cmd is None:
                self.rejected += 1
                continue
            if self.gate.receive(cmd, now):
                self.received += 1
                if addr != self.client:
                    self.log(f"client {addr[0]}:{addr[1]}")
                self.client = addr
        pub, steer, throttle, state = self.gate.output(now)
        if pub:
            self.publish(steer, throttle)
        if state != self.state:
            self.log(f"{self.gate.NAMES[state]}  (steer {steer:+.2f}, throttle {throttle:+.2f})")
            self.state = state
        if self.client is not None and self.gate.last is not None:
            _, seq, t_send, *_ = self.gate.last
            try:
                self.sock.sendto(pack_status(seq, t_send, time.time(), steer, throttle,
                                             state), self.client)
            except OSError:
                pass
        return pub, steer, throttle, state

    def close(self):
        self.sock.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--cap", type=float, default=0.3, help="max |throttle|, in [0, 1]")
    ap.add_argument("--rate", type=float, default=20.0, help="servo updates per second")
    ap.add_argument("--watchdog", type=float, default=0.2, help="seconds without a command")
    ap.add_argument("--topic", default="/ctrl_pkg/servo_msg")
    a = ap.parse_args()

    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from deepracer_interfaces_pkg.msg import ServoCtrlMsg

    # rclpy's own handlers shut ROS down on SIGINT/SIGTERM BEFORE our cleanup
    # runs, and the final zero-throttle messages then fail to publish. So we
    # handle both signals ourselves: stop spinning, stop the car, then shut down.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)

    def on_term(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)

    node = rclpy.create_node("rbe595_carserver")
    pub = node.create_publisher(
        ServoCtrlMsg, a.topic, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))

    def publish(steer, throttle):
        msg = ServoCtrlMsg()
        # The DeepRacer's own convention is backwards: on ServoCtrlMsg, a NEGATIVE
        # throttle drives forward (deepracer_navigation_node says so; measured
        # on racer-1-1, Nov 25). Our protocol keeps + = forward, so flip here,
        # and only here.
        msg.angle, msg.throttle = float(steer), -float(throttle)
        pub.publish(msg)

    log = node.get_logger()
    server = UdpCarServer(CommandGate(cap=a.cap, watchdog=a.watchdog), publish, a.port,
                          log=log.info)

    def safe_step():
        """An exception in a timer callback would kill the node and leave the
        servos at their last command: stop the car instead, and keep going."""
        try:
            server.step()
        except Exception as e:                   # noqa: BLE001
            log.error(f"update failed ({e!r}): throttle 0")
            try:
                publish(server.gate.steer_out, 0.0)
            except Exception:                    # noqa: BLE001
                pass

    node.create_timer(1.0 / a.rate, safe_step)
    log.info(f"listening on UDP {a.port}, cap {a.cap}, {a.rate:.0f} Hz, "
             f"watchdog {a.watchdog * 1000:.0f} ms -> {a.topic}")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            for _ in range(3):                   # leave the car stopped
                publish(server.gate.steer_out, 0.0)
                time.sleep(0.02)
            log.info("stopped: throttle 0 sent")
        except Exception as e:                   # noqa: BLE001
            log.error(f"could not send throttle 0 on exit: {e!r}")
        server.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

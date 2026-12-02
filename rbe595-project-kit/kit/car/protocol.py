"""The laptop <-> car protocol, and the safety gate in front of the servos.

Pure Python, no ROS: the car's carserver.py and the laptop's clients both import
it, and it is tested on any machine (test_car.py).

Command, laptop -> car, one UDP datagram:
    magic b"RBEc", seq (uint32), t_send (float64, laptop clock),
    steer, throttle (float32, the car's normalized units in [-1, 1]; + = left,
    + = forward. The car's servo message drives forward on a NEGATIVE throttle:
    the car-side servers flip the sign when they publish),
    flags (uint8; bit 0 = deadman held)
Status, car -> laptop, one datagram per servo update, to the last sender:
    magic b"RBEs", seq and t_send of the last command received (echoed, so the
    laptop measures the round trip), t_car (float64, car clock), the steer and
    throttle actually sent to the servos, state (uint8, CommandGate.*)

carlink.py (the at-home link) adds four more, all in one UDP flow that the car
opens, so that the car's firewall needs no rule:
Scan, car -> laptop, one per LiDAR scan:
    magic b"RBEl", seq (uint32), stamp (float64, car clock, the scan's ROS
    stamp), scan_time, angle_min, angle_increment (float32), n (uint16), then n
    ranges (uint16, millimetres; 0 = no return)
Sync, car -> laptop, one per command received, at once:
    magic b"RBEy", seq and t_send of that command, t_car (float64, car clock,
    when it arrived). The laptop's clock offset comes from these.
Info, car -> laptop, once a second:
    magic b"RBEi", t_car (float64), battery (int8, the drive battery's level,
    -1 = unknown), load (float32, 1-minute load average), scans (uint32, scans
    seen so far), cap (float32), version (uint8)
Led, laptop -> car: magic b"RBEL", red, green, blue (uint8): the tail light
"""

import math
import struct

CMD = struct.Struct("<4sIdffB")
STATUS = struct.Struct("<4sIddffB")
CMD_MAGIC, STATUS_MAGIC = b"RBEc", b"RBEs"
DEADMAN = 0x01
PORT = 5555

SCAN_HEAD = struct.Struct("<4sIdfffH")
SYNC = struct.Struct("<4sIdd")
INFO = struct.Struct("<4sdbfIfB")
LED = struct.Struct("<4sBBB")
SCAN_MAGIC, SYNC_MAGIC, INFO_MAGIC, LED_MAGIC = b"RBEl", b"RBEy", b"RBEi", b"RBEL"
LINK_VERSION = 1
MAX_BEAMS = 2000


def pack_scan(seq, stamp, scan_time, angle_min, angle_increment, ranges_mm):
    """ranges_mm: a sequence of ints in [0, 65535], already converted."""
    n = len(ranges_mm)
    if n > MAX_BEAMS:
        raise ValueError(f"{n} beams: more than {MAX_BEAMS}")
    return (SCAN_HEAD.pack(SCAN_MAGIC, seq & 0xFFFFFFFF, stamp, scan_time, angle_min,
                           angle_increment, n)
            + struct.pack(f"<{n}H", *ranges_mm))


def ranges_to_mm(ranges, range_min, range_max):
    """LaserScan ranges [m] -> uint16 mm, 0 where there is no valid return."""
    out = []
    for r in ranges:
        out.append(int(r * 1000.0 + 0.5) if (math.isfinite(r) and range_min <= r <= range_max
                                             and r < 65.5) else 0)
    return out


def unpack_scan(data):
    """(seq, stamp, scan_time, angle_min, angle_increment, ranges_mm tuple) or None."""
    if len(data) < SCAN_HEAD.size or data[:4] != SCAN_MAGIC:
        return None
    _, seq, stamp, scan_time, angle_min, inc, n = SCAN_HEAD.unpack_from(data)
    if len(data) != SCAN_HEAD.size + 2 * n:
        return None
    return seq, stamp, scan_time, angle_min, inc, struct.unpack_from(f"<{n}H", data,
                                                                     SCAN_HEAD.size)


def pack_sync(seq, t_send, t_car):
    return SYNC.pack(SYNC_MAGIC, seq & 0xFFFFFFFF, t_send, t_car)


def unpack_sync(data):
    """(seq, t_send, t_car) or None."""
    if len(data) != SYNC.size or data[:4] != SYNC_MAGIC:
        return None
    return SYNC.unpack(data)[1:]


def pack_info(t_car, battery, load, scans, cap):
    return INFO.pack(INFO_MAGIC, t_car, max(-1, min(127, int(battery))), load,
                     scans & 0xFFFFFFFF, cap, LINK_VERSION)


def unpack_info(data):
    """(t_car, battery, load, scans, cap, version) or None."""
    if len(data) != INFO.size or data[:4] != INFO_MAGIC:
        return None
    return INFO.unpack(data)[1:]


def pack_led(r, g, b):
    return LED.pack(LED_MAGIC, *(max(0, min(255, int(c))) for c in (r, g, b)))


def unpack_led(data):
    """(r, g, b) in 0..255, or None."""
    if len(data) != LED.size or data[:4] != LED_MAGIC:
        return None
    return LED.unpack(data)[1:]


def unpack_any(data):
    """(kind, fields) for any car -> laptop packet: kind in 'scan', 'status',
    'sync', 'info'; (None, None) for anything else."""
    for kind, f in (("scan", unpack_scan), ("status", unpack_status),
                    ("sync", unpack_sync), ("info", unpack_info)):
        v = f(data)
        if v is not None:
            return kind, v
    return None, None


def pack_cmd(seq, t_send, steer, throttle, deadman):
    return CMD.pack(CMD_MAGIC, seq & 0xFFFFFFFF, t_send, steer, throttle,
                    DEADMAN if deadman else 0)


def unpack_cmd(data):
    """(seq, t_send, steer, throttle, deadman) or None if not a command."""
    if len(data) != CMD.size:
        return None
    magic, seq, t_send, steer, throttle, flags = CMD.unpack(data)
    if magic != CMD_MAGIC:
        return None
    return seq, t_send, steer, throttle, bool(flags & DEADMAN)


def pack_status(seq, t_send, t_car, steer, throttle, state):
    return STATUS.pack(STATUS_MAGIC, seq & 0xFFFFFFFF, t_send, t_car, steer, throttle,
                       state)


def unpack_status(data):
    """(seq, t_send, t_car, steer, throttle, state) or None."""
    if len(data) != STATUS.size:
        return None
    magic, *rest = STATUS.unpack(data)
    return tuple(rest) if magic == STATUS_MAGIC else None


class CommandGate:
    """What reaches the servos, given the commands received and the time.

    LIVE     a fresh command with the deadman held: steer clipped to [-1, 1],
             throttle clipped to [-cap, cap]
    DEADMAN  a fresh command, deadman released: steering follows, throttle 0
    STALE    no command for `watchdog` s (laptop crashed, Wi-Fi dropped):
             steering held where it was, throttle 0
    IDLE     no client for `linger` s: after `farewell` zero-throttle updates,
             nothing is published, so the car's own web UI can drive it again

    Holding the steering on STALE is deliberate: centring it in a corner at
    speed would send the car straight into the outer wall.
    """

    IDLE, LIVE, DEADMAN, STALE = 0, 1, 2, 3
    NAMES = {0: "IDLE", 1: "LIVE", 2: "DEADMAN", 3: "STALE"}

    def __init__(self, cap=0.3, watchdog=0.2, linger=1.0, farewell=5):
        if not 0.0 <= cap <= 1.0:
            raise ValueError("cap must be in [0, 1]")
        self.cap, self.watchdog, self.linger, self.farewell = cap, watchdog, linger, farewell
        self.last = None            # (t_recv, seq, t_send, steer, throttle, deadman)
        self.steer_out = 0.0
        self.farewell_left = 0

    def receive(self, cmd, t_now):
        """Accept a command unless it is older than the last one. A lower seq
        after `linger` s of silence is a restarted client, and is accepted."""
        seq, t_send, steer, throttle, deadman = cmd
        if self.last is not None:
            t_prev, seq_prev = self.last[0], self.last[1]
            if seq <= seq_prev and t_now - t_prev < self.linger:
                return False
        self.last = (t_now, seq, t_send, steer, throttle, deadman)
        return True

    def output(self, t_now):
        """(publish?, steer, throttle, state) for this servo update."""
        age = math.inf if self.last is None else t_now - self.last[0]
        if age >= self.linger:
            if self.farewell_left > 0:
                self.farewell_left -= 1
                return True, self.steer_out, 0.0, self.IDLE
            return False, self.steer_out, 0.0, self.IDLE
        self.farewell_left = self.farewell
        if age >= self.watchdog:
            return True, self.steer_out, 0.0, self.STALE
        _, _, _, steer, throttle, deadman = self.last
        if not (math.isfinite(steer) and math.isfinite(throttle)):
            return True, self.steer_out, 0.0, self.STALE
        self.steer_out = min(1.0, max(-1.0, steer))
        if not deadman:
            return True, self.steer_out, 0.0, self.DEADMAN
        return True, self.steer_out, min(self.cap, max(-self.cap, throttle)), self.LIVE

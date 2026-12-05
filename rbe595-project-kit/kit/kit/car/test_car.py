"""Tests for the safety gate and the UDP path, without a car or ROS.

    python3 test_car.py
"""

import math
import socket
import time

from carlink import Link
from carserver import UdpCarServer
from protocol import (CommandGate, pack_cmd, pack_info, pack_led, pack_scan, pack_status,
                      pack_sync, ranges_to_mm, unpack_any, unpack_cmd, unpack_info, unpack_led,
                      unpack_scan, unpack_status, unpack_sync)


def test_packets_roundtrip():
    c = unpack_cmd(pack_cmd(7, 12.5, -0.25, 0.5, True))
    assert c[0] == 7 and c[1] == 12.5 and c[4] is True
    assert math.isclose(c[2], -0.25) and math.isclose(c[3], 0.5)
    assert unpack_cmd(b"garbage") is None
    assert unpack_cmd(b"XXXX" + pack_cmd(1, 0, 0, 0, True)[4:]) is None
    s = unpack_status(pack_status(7, 12.5, 99.0, 0.1, 0.2, CommandGate.LIVE))
    assert s[0] == 7 and s[5] == CommandGate.LIVE


def test_gate():
    g = CommandGate(cap=0.3, watchdog=0.2, linger=1.0, farewell=2)
    # nothing received: nothing published
    assert g.output(0.0)[0] is False
    # live, throttle capped, steering clipped
    g.receive((1, 0, 1.7, 0.9, True), 10.0)
    pub, s, t, st = g.output(10.05)
    assert (pub, s, t, st) == (True, 1.0, 0.3, CommandGate.LIVE)
    g.receive((2, 0, 0.4, -0.9, True), 10.1)
    assert g.output(10.15)[1:] == (0.4, -0.3, CommandGate.LIVE)
    # deadman released: steering follows, throttle 0
    g.receive((3, 0, -0.2, 0.3, False), 10.2)
    assert g.output(10.25)[1:] == (-0.2, 0.0, CommandGate.DEADMAN)
    # stale: steering held, throttle 0
    g.receive((4, 0, 0.6, 0.3, True), 10.3)
    assert g.output(10.35)[1:] == (0.6, 0.3, CommandGate.LIVE)
    assert g.output(10.55)[1:] == (0.6, 0.0, CommandGate.STALE)
    # old or duplicate packets are ignored
    assert g.receive((4, 0, -1, 0.3, True), 10.56) is False
    assert g.receive((3, 0, -1, 0.3, True), 10.56) is False
    # NaN: treated as stale
    g.receive((5, 0, float("nan"), 0.3, True), 10.6)
    assert g.output(10.62)[1:] == (0.6, 0.0, CommandGate.STALE)
    # client gone: `farewell` zero-throttle updates, then silence
    assert g.output(11.7)[0:3] == (True, 0.6, 0.0)
    assert g.output(11.75)[0:3] == (True, 0.6, 0.0)
    assert g.output(11.8)[0] is False
    # a restarted client (seq back to 1) is accepted after the linger
    assert g.receive((1, 0, 0.0, 0.1, True), 12.0) is True
    assert g.output(12.05)[1:] == (0.0, 0.1, CommandGate.LIVE)
    for bad in (-0.1, 1.5):
        try:
            CommandGate(cap=bad)
        except ValueError:
            continue
        raise AssertionError("cap outside [0, 1] accepted")


def test_udp_end_to_end():
    """A real socket on localhost: commands in, servo outputs and statuses out,
    and the watchdog when the commands stop."""
    servo = []
    srv = UdpCarServer(CommandGate(cap=0.3, watchdog=0.2), lambda s, t: servo.append((s, t)),
                       port=0, host="127.0.0.1", log=lambda s: None)
    port = srv.sock.getsockname()[1]
    cli = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cli.settimeout(0.5)
    try:
        for seq in range(1, 6):
            cli.sendto(pack_cmd(seq, time.time(), 0.5, 0.8, True), ("127.0.0.1", port))
            time.sleep(0.01)
            srv.step()
        st = unpack_status(cli.recv(64))
        assert st is not None and st[3:] == (0.5, pytest_approx(0.3), CommandGate.LIVE)
        assert servo[-1] == (0.5, pytest_approx(0.3))
        cli.sendto(b"not a command", ("127.0.0.1", port))
        time.sleep(0.25)                       # silence longer than the watchdog
        pub, s, t, state = srv.step()
        assert (pub, s, t, state) == (True, 0.5, 0.0, CommandGate.STALE)
        assert srv.rejected == 1 and srv.received == 5
    finally:
        cli.close()
        srv.close()


def test_link_packets():
    mm = ranges_to_mm([0.5, float("inf"), float("nan"), 0.1, 13.0, 2.0], 0.15, 12.0)
    assert mm == [500, 0, 0, 0, 0, 2000]
    sc = unpack_scan(pack_scan(9, 123.25, 0.135, -3.12, 0.0174, mm))
    assert sc[0] == 9 and sc[1] == 123.25 and sc[5] == tuple(mm)
    assert unpack_scan(pack_scan(9, 1.0, 0.1, 0.0, 0.1, mm)[:-1]) is None     # cut short
    assert unpack_sync(pack_sync(3, 1.5, 2.5)) == (3, 1.5, 2.5)
    info = unpack_info(pack_info(5.0, 11, 1.25, 77, 0.3))
    assert info[1] == 11 and info[3] == 77 and info[5] >= 1
    assert unpack_info(pack_info(5.0, -1, 1.0, 0, 0.3))[1] == -1
    assert unpack_led(pack_led(0, 300, -5)) == (0, 255, 0)
    for data, kind in ((pack_scan(1, 0, 0, 0, 0, mm), "scan"), (pack_sync(1, 0, 0), "sync"),
                       (pack_info(0, 0, 0, 0, 0), "info"),
                       (pack_status(1, 0, 0, 0, 0, 0), "status")):
        assert unpack_any(data)[0] == kind
    assert unpack_any(pack_cmd(1, 0, 0, 0, True)) == (None, None)    # not car -> laptop


def test_carlink_local():
    """carlink's Link on localhost: the car speaks first, commands come back
    on that flow, each is answered by a sync, the tail light and scans go
    through, and the watchdog still applies."""
    lap = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    lap.bind(("127.0.0.1", 0))
    lap.settimeout(0.5)
    servo, leds = [], []
    link = Link(lap.getsockname(), CommandGate(cap=0.3, watchdog=0.2),
                lambda s, t: servo.append((s, t)), lambda *c: leds.append(c), log=lambda m: None)
    try:
        link.info(11)                                    # the car speaks first
        data, car = lap.recvfrom(256)
        assert unpack_info(data)[1] == 11 and car[1] == link.port
        t_send = time.time()
        lap.sendto(pack_cmd(1, t_send, -0.4, 0.9, True), car)
        lap.sendto(pack_led(0, 255, 0), car)
        time.sleep(0.02)
        link.drain()
        seq, ts, t_car = unpack_sync(lap.recv(256))
        assert seq == 1 and ts == t_send and t_send <= t_car <= time.time()
        assert leds == [(0, 255, 0)]
        silent = link.step()
        assert servo[-1] == (pytest_approx(-0.4), pytest_approx(0.3)) and silent < 0.1
        st = unpack_status(lap.recv(256))
        assert st[0] == 1 and st[5] == CommandGate.LIVE
        link.on_scan(42.0, 0.135, -3.1, 0.0175, [1.0, float("nan"), 2.5], 0.15, 12.0)
        sc = unpack_scan(lap.recv(256))
        assert sc[0] == 1 and sc[5] == (1000, 0, 2500)
        time.sleep(0.25)
        link.step()
        assert servo[-1][1] == 0.0 and link.state == CommandGate.STALE
    finally:
        lap.close()
        link.sock.close()


class pytest_approx(float):
    """float32 round trip: compare to 1e-6."""
    def __eq__(self, other):
        return math.isclose(self, other, abs_tol=1e-6)
    __hash__ = float.__hash__


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(f"ok  {name}")

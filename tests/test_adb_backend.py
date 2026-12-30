import os
import socket
import struct
import sys
import threading
import unittest
from contextlib import contextmanager
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import adb_backend as ab


def raw_frame(w=4, h=3, header=16, fmt=1):
    px = np.zeros((h, w, 4), np.uint8)
    px[:] = (10, 20, 30, 255)
    px[1, 2] = (200, 100, 50, 255)
    head = struct.pack("<III", w, h, fmt) + b"\0" * (header - 12)
    return head + px.tobytes()


class Decode(unittest.TestCase):
    def test_both_headers_give_bgr(self):
        for header in (12, 16):
            f = ab.decode_screencap(raw_frame(header=header))
            self.assertEqual(f.shape, (3, 4, 3))
            self.assertEqual(f[0, 0].tolist(), [30, 20, 10])
            self.assertEqual(f[1, 2].tolist(), [50, 100, 200])

    def test_bad_data(self):
        for raw in (b"", raw_frame()[:-5], raw_frame(fmt=4)):
            with self.assertRaises(ab.AdbError):
                ab.decode_screencap(raw)


class Backend(unittest.TestCase):
    def make(self, devices, serial=None):
        b = ab.AdbBackend(serial)
        self.calls = []

        def run(*args, **kw):
            self.calls.append(args)
            if args[0] == "devices":
                return ("List of devices attached\n" + devices).encode()
            if args[0] == "exec-out":
                return raw_frame()
            return b""
        b._run = run
        return b

    def test_single_device(self):
        b = self.make("abc\tdevice\n")
        b.connect()
        self.assertEqual(b.serial, "abc")

    def test_connection_errors(self):
        for devices, serial, text in (
                ("a\tdevice\nb\tdevice\n", None, "--serial"),
                ("a\tunauthorized\n", None, "allowed"),
                ("a\toffline\n", None, "offline"),
                ("a\tdevice\n", "zzz", "not connected")):
            with self.assertRaisesRegex(ab.AdbError, text):
                self.make(devices, serial).connect()

    def test_no_device(self):
        with mock.patch.object(ab.AdbBackend, "_waydroid_address", return_value=None):
            with self.assertRaisesRegex(ab.AdbError, "No Android"):
                self.make("").connect()

    def test_capture_crop_and_size(self):
        b = self.make("abc\tdevice\n")
        self.assertEqual(b.capture((1, 1, 2, 2)).shape, (2, 2, 3))
        self.assertEqual(b.size(), (4, 3))
        with self.assertRaises(ab.AdbError):
            b.capture((50, 50, 5, 5))

    def test_tap_sequence_keeps_order(self):
        b = self.make("abc\tdevice\n")
        b.tap_sequence([(i, i + 1) for i in range(14)], 0.05)
        self.assertEqual(len(self.calls), 3)
        text = "; ".join(c[1] for c in self.calls)
        taps = [p for p in text.split("; ") if p.startswith("input")]
        self.assertEqual(taps, [f"input tap {i} {i + 1}" for i in range(14)])

    def test_missing_adb(self):
        with mock.patch.object(ab.subprocess, "run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(ab.AdbError, "not installed"):
                ab.AdbBackend().connect()

    def test_pinch_moves_two_fingers_inward(self):
        b = ab.AdbBackend("abc")
        b._size = (1920, 1080)
        sock = mock.Mock()
        with mock.patch.object(ab.time, "sleep"):
            b._pinch(sock)
        msgs = [struct.unpack(">BBqiiHHHII", c.args[0])
                for c in sock.sendall.call_args_list]
        self.assertTrue(all(len(c.args[0]) == 32 for c in sock.sendall.call_args_list))
        self.assertEqual([(m[1], m[2]) for m in msgs[:2]], [(0, 0), (0, 1)])
        self.assertEqual([(m[1], m[2]) for m in msgs[-2:]], [(1, 1), (1, 0)])
        self.assertGreater(msgs[1][3] - msgs[0][3], msgs[-2][3] - msgs[-1][3])

    def test_quick_taps_use_one_finger_at_a_time(self):
        b = ab.AdbBackend("abc")
        b._size = (1920, 1080)
        sock = mock.Mock()

        @contextmanager
        def fingers():
            yield sock
        b._fingers = fingers
        with mock.patch.object(ab.time, "sleep"):
            b.quick_taps([(840, 118), (960, 120)])
        m = [struct.unpack(">BBqiiHHHII", c.args[0])[1:5]
             for c in sock.sendall.call_args_list]
        self.assertEqual(m, [(0, 0, 840, 118), (1, 0, 840, 118),
                             (0, 0, 960, 120), (1, 0, 960, 120)])

    def test_capture_retries_an_empty_screenshot(self):
        good = struct.pack("<IIII", 2, 1, 1, 0) + bytes(8)
        b = ab.AdbBackend("abc")
        with mock.patch.object(ab.time, "sleep"):
            b._run = mock.Mock(side_effect=[b"", good])
            self.assertEqual(b.capture().shape, (1, 2, 3))
            b._run = mock.Mock(return_value=b"")
            with self.assertRaisesRegex(ab.AdbError, "Restart Waydroid"):
                b.capture()
            self.assertEqual(b._run.call_count, 3)

    def test_touch_connection_is_reused_until_it_breaks(self):
        b = ab.AdbBackend("abc")
        b._size = (1920, 1080)
        opened, closed = [], []

        @contextmanager
        def open_fingers():
            sock = mock.Mock()
            opened.append(sock)
            try:
                yield sock
            finally:
                closed.append(sock)
        b._open_fingers = open_fingers
        with mock.patch.object(ab.time, "sleep"):
            b.hold_touch()
            b.hold_touch()
            b.quick_taps([(1, 2)])
            b.pinch_zoom_out(times=1)
            self.assertEqual((len(opened), len(closed)), (1, 0))
            opened[0].sendall.side_effect = OSError("gone")
            with self.assertRaises(ab.AdbError):
                b.quick_taps([(1, 2)])
            self.assertEqual(len(closed), 1)
            b.quick_taps([(1, 2)])               # opens a new one by itself
            self.assertEqual((len(opened), len(closed)), (2, 2))
            b.release_touch()                    # nothing held, no error

    def test_hold_drag_waits_before_moving(self):
        b = ab.AdbBackend("abc")
        b._size = (1920, 1080)
        log, clock = [], [0.0]
        sock = mock.Mock()
        sock.sendall.side_effect = lambda m: log.append(
            (clock[0],) + struct.unpack(">BBqiiHHHII", m)[1:5])

        @contextmanager
        def fingers():
            yield sock
        b._fingers = fingers
        with mock.patch.object(ab.time, "monotonic", side_effect=lambda: clock[0]), \
                mock.patch.object(ab.time, "sleep",
                                  side_effect=lambda t: clock.__setitem__(0, clock[0] + t)):
            b.hold_drag([(400, 745), (900, 85), (1450, 745)], 0.7, 2.5)
            alone = len(log)
            b.hold_drag([(400, 745), (900, 85)], 0.7, 2.5, [(210, 540)])
        self.assertEqual([e[1:] for e in log[-3:]],
                         [(1, 0, 900, 85), (0, 0, 210, 540), (1, 0, 210, 540)])
        del log[alone:]
        self.assertEqual(log[0], (0.0, 0, 0, 400, 745))
        self.assertGreaterEqual(log[1][0], 0.7)
        self.assertEqual(log[-1][1:], (1, 0, 1450, 745))
        self.assertTrue(all(e[1] == 2 and e[2] == 0 for e in log[1:-1]))
        self.assertTrue(3.4 < log[-1][0] < 3.7)

    def test_pinch_over_socket_retries_until_ready(self):
        srv = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(srv.close)
        got = []

        def serve():
            srv.accept()[0].close()          # adb is up, server is not yet
            conn = srv.accept()[0]
            with conn:
                conn.sendall(b"\0")
                while chunk := conn.recv(4096):
                    got.append(chunk)
        t = threading.Thread(target=serve, daemon=True)
        t.start()

        b = self.make("abc\tdevice\n")
        b._size = (1920, 1080)
        run = b._run
        b._run = lambda *a, **k: (str(srv.getsockname()[1]).encode()
                                  if a[:2] == ("forward", "tcp:0") else run(*a, **k))
        proc = mock.Mock()
        proc.poll.return_value = None
        with mock.patch.object(ab.shutil, "which", return_value="scrcpy"), \
                mock.patch.dict(os.environ, SCRCPY_SERVER_PATH="x"), \
                mock.patch.object(ab.subprocess, "run",
                                  return_value=mock.Mock(stdout="scrcpy 3.3.4 <url>")), \
                mock.patch.object(ab.subprocess, "Popen", return_value=proc) as popen:
            b.pinch_zoom_out(times=2)
        t.join(5)
        self.assertEqual(len(b"".join(got)), 2 * 34 * 32)
        self.assertIn("Server 3.3.4 scid=", popen.call_args.args[0][-1])
        proc.terminate.assert_called_once()
        self.assertEqual(self.calls[-1][:2], ("forward", "--remove"))


if __name__ == "__main__":
    unittest.main()

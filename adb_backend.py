"""ADB backend: drives Clash of Clans on Waydroid, an emulator or a phone.

Coordinates are device pixels, so the desktop mouse and window position
don't matter. Pinch zoom uses scrcpy's server for two-finger touch, because
`adb shell input` can only send one finger.
"""

import os
import random
import re
import secrets
import shutil
import socket
import struct
import subprocess
import time
from contextlib import contextmanager

import numpy as np

PACKAGE = "com.supercell.clashofclans"
LAUNCH_TIMEOUT = 60
FOREGROUND_CHECK_EVERY = 5.0
TAP_CHUNK = 6            # taps per adb call; small so Ctrl+C reacts quickly

SCRCPY_SERVER_PATHS = [
    "/usr/share/scrcpy/scrcpy-server",
    "/usr/local/share/scrcpy/scrcpy-server",
]
SCRCPY_REMOTE = "/data/local/tmp/coc-scrcpy-server.jar"

ACTION_DOWN, ACTION_UP, ACTION_MOVE = 0, 1, 2


class AdbError(RuntimeError):
    pass


def decode_screencap(raw):
    """Decode raw `screencap` output into a BGR array.

    The header is 12 bytes on older Android and 16 on newer versions.
    """
    if len(raw) < 12:
        raise AdbError("The device returned an empty screenshot.")
    width, height, fmt = struct.unpack_from("<III", raw)
    pixels = width * height * 4
    header = len(raw) - pixels
    if not pixels or header not in (12, 16):
        raise AdbError(f"Unexpected screenshot data ({len(raw)} bytes for "
                       f"{width}x{height}).")
    if fmt not in (1, 2):   # RGBA_8888, RGBX_8888
        raise AdbError(f"Unsupported screenshot pixel format {fmt}.")
    rgba = np.frombuffer(raw, np.uint8, offset=header).reshape(height, width, 4)
    return np.ascontiguousarray(rgba[:, :, 2::-1])


def touch_message(action, pointer_id, x, y, size):
    """scrcpy 'inject touch event' control message."""
    pressure = 0 if action == ACTION_UP else 0xFFFF
    return struct.pack(">BBqiiHHHII", 2, action, pointer_id, int(x), int(y),
                       size[0], size[1], pressure, 0, 0)


class AdbBackend:
    name = "adb"

    def __init__(self, serial=None):
        self.serial = serial
        self._connected = False
        self._held = None        # open touch connection, see hold_touch()
        self._size = None
        self._last_check = 0.0

    # ---- adb plumbing ----------------------------------------------------
    def _run(self, *args, timeout=20, check=True, use_serial=True):
        cmd = ["adb"]
        if use_serial and self.serial:
            cmd += ["-s", self.serial]
        try:
            res = subprocess.run(cmd + list(args), stdin=subprocess.DEVNULL,
                                 capture_output=True, timeout=timeout)
        except FileNotFoundError:
            raise AdbError("adb is not installed (Arch/CachyOS: "
                           "sudo pacman -S android-tools).") from None
        except subprocess.TimeoutExpired:
            raise AdbError(f"adb {args[0]} timed out after {timeout}s.") from None
        if check and res.returncode != 0:
            msg = (res.stderr or res.stdout).decode(errors="replace").strip()
            raise AdbError(f"adb {args[0]} failed: {msg or res.returncode}")
        return res.stdout

    def _shell(self, command, **kwargs):
        return self._run("shell", command, **kwargs).decode(errors="replace")

    def _devices(self):
        out = self._run("devices", use_serial=False).decode(errors="replace")
        rows = [line.split() for line in out.splitlines()[1:]]
        return {r[0]: r[1] for r in rows if len(r) >= 2}

    @staticmethod
    def _waydroid_address():
        if not shutil.which("waydroid"):
            return None
        try:
            out = subprocess.run(["waydroid", "status"], capture_output=True,
                                 text=True, timeout=10).stdout
        except (OSError, subprocess.TimeoutExpired):
            return None
        m = re.search(r"IP address:\s*(\d+\.\d+\.\d+\.\d+)", out)
        return f"{m.group(1)}:5555" if m else None

    def connect(self):
        devices = self._devices()
        if self.serial:
            if self.serial not in devices and ":" in self.serial:
                self._run("connect", self.serial, use_serial=False, check=False)
                devices = self._devices()
            chosen = self.serial
        else:
            if not devices:
                address = self._waydroid_address()
                if address:
                    self._run("connect", address, use_serial=False, check=False)
                    devices = self._devices()
            if not devices:
                raise AdbError("No Android device found. Start Waydroid, or "
                               "connect a phone with USB debugging on.")
            if len(devices) > 1:
                raise AdbError("Several devices found, pick one with --serial: "
                               + ", ".join(devices))
            chosen = next(iter(devices))

        state = devices.get(chosen)
        if state == "unauthorized":
            raise AdbError(f"{chosen} has not allowed USB debugging yet. "
                           "Accept the prompt on the Android screen.")
        if state != "device":
            raise AdbError(f"Device {chosen} is {state or 'not connected'}.")
        self.serial = chosen
        self._connected = True

    # ---- game ------------------------------------------------------------
    def _is_foreground(self):
        out = self._shell("dumpsys activity activities", check=False)
        return any("ResumedActivity" in line and PACKAGE + "/" in line
                   for line in out.splitlines())

    def _launch(self):
        self._shell(f"monkey -p {PACKAGE} -c android.intent.category.LAUNCHER 1",
                    check=False)

    def ensure_running(self):
        self.connect()
        if not self._is_foreground():
            if PACKAGE not in self._shell(f"pm path {PACKAGE}", check=False):
                raise AdbError("Clash of Clans is not installed on the device.")
            print("  [adb] opening Clash of Clans...")
            self._launch()
            deadline = time.time() + LAUNCH_TIMEOUT
            while not self._is_foreground():
                if time.time() > deadline:
                    raise AdbError("Clash of Clans did not open in time.")
                time.sleep(1)
        self._last_check = time.time()
        self.capture()
        if self._size != (1920, 1080):
            print(f"  ! device screen is {self._size[0]}x{self._size[1]}; deploy "
                  "points and OCR regions are set up for 1920x1080")

    def get_region(self):
        if not self._connected:
            self.connect()
        if time.time() - self._last_check >= FOREGROUND_CHECK_EVERY:
            if not self._is_foreground():
                print("  [adb] game is not in front, reopening it...")
                self._launch()
            self._last_check = time.time()
        return (0, 0, *self.size())

    # ---- screen ----------------------------------------------------------
    def size(self):
        # From a real frame: `wm size` ignores rotation.
        if self._size is None:
            self.capture()
        return self._size

    def capture(self, region=None):
        for tries_left in (2, 1, 0):
            raw = self._run("exec-out", "screencap")
            if len(raw) >= 12:
                break
            if not tries_left:
                raise AdbError("Android can't take screenshots any more. "
                               "Restart Waydroid or the emulator.")
            time.sleep(0.5)
        frame = decode_screencap(raw)
        height, width = frame.shape[:2]
        self._size = (width, height)
        if region is None:
            return frame
        left, top, w, h = (int(v) for v in region)
        x0, y0 = max(left, 0), max(top, 0)
        crop = frame[y0:max(top + h, 0), x0:max(left + w, 0)]
        if crop.size == 0:
            raise AdbError(f"Region {tuple(region)} is outside the "
                           f"{width}x{height} screen.")
        return crop

    # ---- input -----------------------------------------------------------
    def tap(self, x, y):
        self._shell(f"input tap {int(x)} {int(y)}")

    def tap_sequence(self, points, delay):
        """delay: seconds between taps, or a (min, max) range."""
        low, high = delay if isinstance(delay, tuple) else (delay, delay)
        points = list(points)
        for i in range(0, len(points), TAP_CHUNK):
            self._shell("; ".join(
                f"input tap {int(x)} {int(y)}; sleep {random.uniform(low, high):.3f}"
                for x, y in points[i:i + TAP_CHUNK]), timeout=30)

    def swipe(self, start, end, seconds):
        self._shell("input swipe {} {} {} {} {}".format(
            *map(int, (*start, *end)), int(seconds * 1000)))

    def pinch_zoom_out(self, times=2):
        with self._fingers() as sock:
            for _ in range(times):
                self._pinch(sock)
                time.sleep(0.3)

    def quick_taps(self, points, press=(0.02, 0.035), gap=(0.025, 0.06)):
        """Fast taps, strictly one finger at a time.

        Two fingers down at once make the game zoom instead of deploying.
        A point is (x, y), or (x, y, seconds to wait after it).
        """
        size = self.size()
        with self._fingers() as sock:
            self._tap_all(sock, points, size, press, gap)
            time.sleep(0.1)              # let the last events arrive

    @staticmethod
    def _tap_all(sock, points, size, press=(0.02, 0.035), gap=(0.025, 0.06)):
        for x, y, *wait in points:
            sock.sendall(touch_message(ACTION_DOWN, 0, x, y, size))
            try:
                time.sleep(random.uniform(*press))
            finally:
                sock.sendall(touch_message(ACTION_UP, 0, x, y, size))
            time.sleep(wait[0] if wait else random.uniform(*gap))

    def hold_drag(self, path, hold, duration, then=()):
        """Hold one finger until troops start dropping, then drag it along.

        `then` are quick taps to do right after lifting the finger.
        """
        size = self.size()
        p = np.array(path, float)
        dist = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        x, y = p[0]
        with self._fingers() as sock:
            sock.sendall(touch_message(ACTION_DOWN, 0, x, y, size))
            try:
                time.sleep(hold)         # moving too early scrolls the map
                start = time.monotonic()
                done = 0.0
                while done < 1:
                    done = min(1.0, (time.monotonic() - start) / duration)
                    x = np.interp(done * dist[-1], dist, p[:, 0])
                    y = np.interp(done * dist[-1], dist, p[:, 1])
                    sock.sendall(touch_message(ACTION_MOVE, 0, x, y, size))
                    time.sleep(0.016)
                time.sleep(0.3)          # drop what is left at the end
            finally:
                sock.sendall(touch_message(ACTION_UP, 0, x, y, size))
            if len(then):
                time.sleep(random.uniform(0.08, 0.15))
                self._tap_all(sock, then, size)
            time.sleep(0.1)              # let the last events arrive

    def hold_touch(self):
        """Keep one touch connection open; opening it takes about a second."""
        if self._held is None:
            cm = self._open_fingers()
            self._held = (cm, cm.__enter__())

    def release_touch(self):
        held, self._held = self._held, None
        if held:
            held[0].__exit__(None, None, None)

    @contextmanager
    def _fingers(self):
        """The held touch connection, or a new one just for this."""
        if self._held is None:
            with self._open_fingers() as sock:
                yield sock
            return
        try:
            yield self._held[1]
        except OSError as e:
            self.release_touch()
            raise AdbError(f"Multi-touch failed: {e}") from None

    @contextmanager
    def _open_fingers(self):
        """Control connection to scrcpy's server, for multi-touch."""
        if not self._connected:
            self.connect()
        server = os.environ.get("SCRCPY_SERVER_PATH") or next(
            (p for p in SCRCPY_SERVER_PATHS if os.path.exists(p)), None)
        if not server or not shutil.which("scrcpy"):
            raise AdbError("Multi-touch needs scrcpy (Arch/CachyOS: "
                           "sudo pacman -S scrcpy).")
        # The device rejects a server that differs from this version, so
        # SCRCPY_SERVER_PATH must come from the installed scrcpy release.
        try:
            out = subprocess.run(["scrcpy", "--version"], capture_output=True,
                                 text=True, timeout=10).stdout
        except (OSError, subprocess.TimeoutExpired) as e:
            raise AdbError(f"Could not run scrcpy: {e}") from None
        m = re.search(r"scrcpy v?(\d[\w.\-]*)", out)
        if not m:
            raise AdbError("Could not read the scrcpy version.")

        self._run("push", server, SCRCPY_REMOTE)
        scid = f"{secrets.randbits(31):08x}"
        port = int(self._run("forward", "tcp:0", f"localabstract:scrcpy_{scid}"))
        proc = sock = None
        try:
            proc = subprocess.Popen(
                ["adb", "-s", self.serial, "shell",
                 f"CLASSPATH={SCRCPY_REMOTE} app_process / "
                 f"com.genymobile.scrcpy.Server {m.group(1)} scid={scid} "
                 "log_level=warn video=false audio=false control=true "
                 "tunnel_forward=true send_device_meta=false cleanup=false "
                 "clipboard_autosync=false"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
            sock = self._open_control(port, proc)
            yield sock
        except OSError as e:
            raise AdbError(f"Multi-touch failed: {e}") from None
        finally:
            if sock:
                sock.close()
            if proc:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            self._run("forward", "--remove", f"tcp:{port}", check=False)

    @staticmethod
    def _open_control(port, proc):
        # adb accepts the connection even before the server listens, so wait
        # for the byte the server sends once it is ready.
        deadline = time.time() + 10
        while time.time() < deadline:
            if proc.poll() is not None:
                raise AdbError("The scrcpy helper stopped on the device.")
            sock = None
            ready = False
            try:
                sock = socket.create_connection(("127.0.0.1", port), timeout=5)
                ready = bool(sock.recv(1))
                if ready:
                    return sock
            except OSError:
                pass
            finally:
                if sock and not ready:
                    sock.close()
            time.sleep(0.1)
        raise AdbError("The scrcpy helper did not start on the device.")

    def _pinch(self, sock, steps=15):
        w, h = size = self.size()
        cx, cy = w / 2, h / 2
        far, near = w * 0.30, w * 0.05

        def send(action, finger, spread):
            x = cx - spread if finger == 0 else cx + spread
            sock.sendall(touch_message(action, finger, x, cy, size))

        send(ACTION_DOWN, 0, far)
        send(ACTION_DOWN, 1, far)
        for i in range(1, steps + 1):
            spread = far + (near - far) * i / steps
            send(ACTION_MOVE, 0, spread)
            send(ACTION_MOVE, 1, spread)
            time.sleep(0.02)
        send(ACTION_UP, 1, near)
        send(ACTION_UP, 0, near)

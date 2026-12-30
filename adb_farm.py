"""Attack flow for the current Clash of Clans UI at 1920x1080 over ADB.

Looks at the screen, works out which one it is, and does the next step:
Battle -> Find a Match -> Attack! -> zoom out and spam troops around the
base -> wait for the battle to end -> collect rewards -> home.
"""

import os
import random
import time

import cv2
import numpy as np

import loot_reader
from adb_backend import AdbError

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adb_assets")
SCREEN = (1920, 1080)
MARGIN = 25              # how far a button may be from its usual place
THRESHOLD = 0.80

# name -> usual top-left corner. Order matters: popups cover other buttons.
BUTTONS = {
    "okay":       (1096, 666),
    "dismiss":    (880, 895),
    "continue":   (870, 900),
    "continue_chest": (870, 930),
    "claim":      (880, 900),
    "attack":     (1640, 930),
    "find_match": (150, 745),
    "next":       (1690, 785),
    "surrender":  (35, 786),
    "end_battle": (40, 786),
    "battle":     (40, 875),
}

TROOP_CARD = (213, 960)
HERO_CARDS = [(376, 960), (520, 960), (665, 960)]
# Grass around the base when zoomed out, clear of buttons and the troop bar.
RING = [(900, 85), (1100, 195), (1300, 310), (1500, 425), (1700, 550),
        (1590, 650), (1450, 745), (435, 722), (305, 632), (210, 540),
        (340, 420), (520, 300), (700, 195)]
CORNERS = [(1700, 550), (210, 540)]
JITTER = 18
TAP_DELAY = (0.03, 0.20)
DRAG_CHANCE = 0.5        # otherwise fast taps on both sides
HOLD_TIME = (0.6, 0.8)   # until troops start dropping
DRAG_TIME = (1.5, 1.8)   # once around the base
MAX_PASSES = 5
CARD_SATURATION = 80
ABILITY_GAP = (0.1, 0.5)
SPELL_CARD = (830, 960)
SPELL_COUNT = 11
BASE_CENTER = (905, 470)
BASE_REACH = (430, 270)  # spells stay in this diamond around the center

MIN_LOOT = 500_000       # gold + elixir; 0 attacks every base
END_DAMAGE = 50           # end the battle here...
END_SPREAD = 3            # ...or up to this much later, picked per attack
END_AFTER = (40.0, 45.0) # ... or this many seconds after deploying

MAX_SKIPS = 15           # then attack anyway, since every skip costs gold

HOME_SETTLE = 6.0

BATTLE_TIMEOUT = 260     # 30s scouting + 3 min battle + slack
STUCK_TIMEOUT = 90       # same unknown screen, e.g. matchmaking clouds
MAX_REPEAT_TAPS = 20

_templates = {}


def _template(name):
    if name not in _templates:
        img = cv2.imread(os.path.join(ASSETS, name + ".png"))
        if img is None:
            raise AdbError(f"Missing button image adb_assets/{name}.png")
        _templates[name] = img
    return _templates[name]


def find(frame, name):
    """Return (score, center) for a button near its usual place."""
    t = _template(name)
    h, w = t.shape[:2]
    x, y = BUTTONS[name]
    x0, y0 = max(0, x - MARGIN), max(0, y - MARGIN)
    roi = frame[y0:y + h + MARGIN, x0:x + w + MARGIN]
    if roi.std() < 2:    # flat image: the score is meaningless
        return 0.0, (x + w // 2, y + h // 2)
    _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED))
    return float(score), (x0 + loc[0] + w // 2, y0 + loc[1] + h // 2)


def green_button(frame):
    """Is there a big green button at the bottom center (e.g. Return Home)?"""
    hsv = cv2.cvtColor(frame[885:985, 870:1050], cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return float(((h > 35) & (h < 55) & (s > 130) & (v > 90)).mean()) >= 0.38


def reward_room(frame):
    """Chest and bakery screens are almost entirely brown/orange."""
    h, s, _ = cv2.split(cv2.cvtColor(frame[::8, ::8], cv2.COLOR_BGR2HSV))
    return float((((h < 22) | (h > 172)) & (s > 60)).mean()) >= 0.60


def classify(frame):
    """Return (screen name, tap position or None)."""
    if (frame.shape[1], frame.shape[0]) != SCREEN:
        raise AdbError(f"The screen must be 1920x1080, not "
                       f"{frame.shape[1]}x{frame.shape[0]}.")
    for name in BUTTONS:
        score, center = find(frame, name)
        if score >= THRESHOLD:
            return name, center
    return "unknown", None


def card_active(frame, card):
    """Used-up or empty slots are grey; usable cards are colorful."""
    x, y = card
    hsv = cv2.cvtColor(frame[y - 30:y + 40, x - 45:x + 45], cv2.COLOR_BGR2HSV)
    return float(hsv[..., 1].mean()) >= CARD_SATURATION


def _along_ring(at):
    """Points at the given fractions (0-1) of the way around the base."""
    # Start at the left bottom: the gap to the right bottom crosses the base.
    path = np.roll(np.array(RING, float), -7, axis=0)
    dist = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    at = np.asarray(at) * dist[-1]
    xs, ys = np.interp(at, dist, path[:, 0]), np.interp(at, dist, path[:, 1])
    return [(int(x) + random.randint(-JITTER, JITTER),
             int(y) + random.randint(-JITTER, JITTER)) for x, y in zip(xs, ys)]


def ring_points(count=26):
    """Points all around the base, unevenly spaced and in a varying order."""
    pts = _along_ring([(i + random.random()) / count for i in range(count)])
    start = random.randrange(count)
    pts = pts[start:] + pts[:start]
    if random.random() < 0.5:
        pts.reverse()
    # Go around in 2 or 3 laps, so the troops cover every side even if they
    # run out before the last point.
    laps = random.choice((2, 3))
    return [p for lap in range(laps) for p in pts[lap::laps]]


def drag_path():
    """Once around the base, from the left or from the right bottom."""
    path = _along_ring(np.linspace(0, 1, 14))
    # The hold only works on open grass, so no jitter at the ends.
    path[0], path[-1] = RING[7], RING[6]
    return path if random.random() < 0.5 else path[::-1]


def leftover_taps(count=8):
    """Taps in the open corners, for cards the drag could not place."""
    first = random.randrange(2)
    return [tuple(v + random.randint(-JITTER, JITTER)
                  for v in CORNERS[(first + i) % 2]) for i in range(count)]


def side_points(per_side=13):
    """Points going down (or up) both sides at once: left, right, left, ..."""
    # Along the ring, 0 is the left bottom, 1 the right bottom, and the top
    # is in between.
    path = np.roll(np.array(RING, float), -7, axis=0)
    dist = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    top = dist[6] / dist[-1]             # RING[0] is the 7th point of the path
    steps = [(i + random.random()) / per_side for i in range(per_side)]
    left = _along_ring([top * (1 - s) for s in steps])
    right = _along_ring([top + (1 - top) * s for s in steps])
    pts = [p for pair in zip(left, right) for p in pair]
    return pts[::-1] if random.random() < 0.3 else pts


def hero_points():
    """Two neighbouring points on a random side, then that side's corner.

    The first open one takes the hero; the corner is nearly always open.
    """
    at = random.uniform(0.08, 0.86)
    spots = _along_ring([at, at + 0.06])
    corner = min(CORNERS, key=lambda c: abs(c[0] - spots[0][0]))
    return spots + [tuple(v + random.randint(-JITTER, JITTER) for v in corner)]


def spell_points(count=SPELL_COUNT):
    """Random spots across the base that keep some distance to each other."""
    def spot():
        while True:
            dx, dy = random.uniform(-1, 1), random.uniform(-1, 1)
            if abs(dx) + abs(dy) <= 1:
                return (int(BASE_CENTER[0] + dx * BASE_REACH[0]),
                        int(BASE_CENTER[1] + dy * BASE_REACH[1]))
    pts = [spot()]
    while len(pts) < count:
        pts.append(max((spot() for _ in range(12)), key=lambda c: min(
            (c[0] - x) ** 2 + (c[1] - y) ** 2 for x, y in pts)))
    return pts


def scout_loot(device, frames=None):
    """Gold + elixir of this base, or None. Needs two equal readings.

    The screenshots are added to `frames`, so deploy() can use the last one.
    """
    previous = None
    for _ in range(5):
        frame = device.capture()
        if frames is not None:
            frames.append(frame)
        loot = loot_reader.read_loot(frame)
        if loot["gold"] is not None and loot["elixir"] is not None:
            if loot == previous:
                print(f"  loot: gold={loot['gold']:,} elixir={loot['elixir']:,} "
                      f"dark={loot['dark_elixir'] or 0:,}")
                return loot["gold"] + loot["elixir"]
            previous = loot
        time.sleep(0.1)
    print("  ! could not read the loot, attacking anyway")
    return None


def zoom_out(device):
    try:
        device.pinch_zoom_out(times=1)
    except AdbError as e:
        print(f"  ! zoom failed, deploy points may be off: {e}")


def deploy(device, frame=None):
    """Send everything in one go, then check for what is left."""
    if frame is None:
        frame = device.capture()
    heroes = [c for c in HERO_CARDS if card_active(frame, c)]
    finish = finish_taps(heroes, card_active(frame, SPELL_CARD))
    fast = [(*TROOP_CARD, random.uniform(0.08, 0.15))] + side_points()
    try:
        if random.random() < DRAG_CHANCE:
            print(f"Deploying: hold and drag, {len(heroes)} heroes, spells")
            device.tap(*TROOP_CARD)
            time.sleep(random.uniform(0.05, 0.15))
            device.hold_drag(drag_path(), random.uniform(*HOLD_TIME),
                             random.uniform(*DRAG_TIME), leftover_taps() + finish)
        else:
            print(f"Deploying: fast taps, {len(heroes)} heroes, spells")
            device.quick_taps(fast + finish)
    except AdbError as e:
        print(f"  ! deploying failed, trying again: {e}")
        device.quick_taps(fast + finish)

    for n in range(1, MAX_PASSES + 1):
        if not card_active(device.capture(), TROOP_CARD):
            break
        print(f"  troops left, tapping (pass {n})")
        device.quick_taps([(*TROOP_CARD, 0.12)] + leftover_taps() + side_points())
    else:
        print("  ! some troops may be left")

    # A hero whose spots were in the red zone is still in the bar. The far
    # left and right corners are nearly always open. If the hero did deploy,
    # this only uses the ability.
    for corner in random.sample(CORNERS, len(CORNERS)):
        frame = device.capture()
        missing = [c for c in heroes if card_active(frame, c)]
        if not missing:
            break
        print(f"  {len(missing)} hero(es) left, trying a corner")
        device.quick_taps([t for card in missing for t in (
            (*card, 0.25), (*corner, 0.4), (*card, 0.2))])

    for _ in range(2):                   # in case some spells are left
        if not card_active(device.capture(), SPELL_CARD):
            break
        print("  spells left, trying again")
        device.quick_taps(finish_taps([], True))


def finish_taps(heroes, spells):
    """Heroes, their abilities, then spells, as taps with pauses."""
    wait = random.uniform
    taps = []
    spots = hero_points()                # together, so the Warden helps them
    for card in heroes:
        taps.append((*card, wait(0.07, 0.14)))
        taps += [(x, y, wait(0.05, 0.10)) for x, y in spots]
    for card in random.sample(heroes, len(heroes)):
        taps[-1] = (*taps[-1][:2], wait(*ABILITY_GAP))
        taps.append((*card, 0.08))
    if spells:
        taps.append((*SPELL_CARD, wait(0.08, 0.15)))
        taps += [(x, y, wait(0.03, 0.08)) for x, y in spell_points()]
    return taps


def _give_up(frame, message):
    path = os.path.join(os.path.dirname(ASSETS), "stuck_screen.png")
    cv2.imwrite(path, frame)
    raise AdbError(f"{message} Saved the screen to {path}")


def play(device, auto_deploy=True, settle=HOME_SETTLE, after_attack=False):
    """Play one attack from the village and return to it.

    settle: how long the village must stay visible at the end.
    after_attack: rewards of the attack before may still pop up.
    """
    try:
        return _play(device, auto_deploy, settle, after_attack)
    finally:
        device.release_touch()


def _play(device, auto_deploy, settle, after_attack):
    deployed_at = None
    fought = False
    zoomed = False
    skips = 0
    ending = False
    high_damage = 0
    last, since, taps = None, time.time(), 0

    while True:
        device.get_region()              # reopens the game if needed
        frame = device.capture()
        name, center = classify(frame)
        now = time.time()
        if name != last:
            print(f"[screen] {name}")
            last, since, taps = name, now, 0

        if name in ("next", "end_battle", "surrender"):
            if deployed_at is None:
                if auto_deploy and name == "end_battle" and now - since < 3:
                    time.sleep(0.3)      # Next can appear a moment later
                    continue
                if auto_deploy and not zoomed:
                    zoom_out(device)
                    zoomed = True
                frames = [None]
                if (auto_deploy and name == "next" and MIN_LOOT
                        and skips < MAX_SKIPS):
                    loot = scout_loot(device, frames)
                    if loot is not None and loot < MIN_LOOT:
                        skips += 1
                        zoomed = False
                        print(f"  below {MIN_LOOT:,}, next base (skip {skips})")
                        device.tap(center[0] + random.randint(-25, 25),
                                   center[1] + random.randint(-10, 10))
                        time.sleep(random.uniform(2.0, 3.0))
                        continue
                if auto_deploy:
                    deploy(device, frames[-1])
                else:
                    print(">>> YOU HAVE THE CONTROLS. Deploy now; the bot "
                          "continues when the battle ends.")
                deployed_at = time.time()
                end_after = random.uniform(*END_AFTER)
                end_damage = END_DAMAGE + random.randint(0, END_SPREAD)
            elif now - deployed_at > BATTLE_TIMEOUT:
                _give_up(frame, "The battle did not end.")
            elif auto_deploy:
                damage = loot_reader.read_damage(frame)
                # Twice in a row, so one misread can't end the battle.
                high_damage = high_damage + 1 if (damage or 0) >= end_damage else 0
                if high_damage >= 2 or now - deployed_at >= end_after:
                    if not ending:
                        print(f"Ending the battle: damage={damage}% after "
                              f"{now - deployed_at:.0f}s")
                    ending = True
                    device.tap(*center)
                    time.sleep(0.5)      # the question needs a moment to open
            fought = True
            time.sleep(0.25)
            continue

        if name == "battle" and fought:
            # The Star Bonus reward opens a few seconds after arriving home,
            # so only finish once the village has stayed visible.
            if now - since >= settle:
                return True
            time.sleep(0.5)
            continue

        if name == "okay" and not ending:
            center = None                # not our question, leave it alone

        if name == "unknown":
            if (fought or after_attack) and green_button(frame):
                center = (960, 930)
            elif (fought or after_attack) and reward_room(frame):
                device.tap(960 + random.randint(-60, 60),
                           620 + random.randint(-40, 40))
                time.sleep(random.uniform(0.15, 0.4))
                if now - since <= STUCK_TIMEOUT:
                    continue
                _give_up(frame, "The reward screen does not close.")
            elif now - since > STUCK_TIMEOUT:
                _give_up(frame, "Don't recognise this screen.")

        if center:
            taps += 1
            if taps > MAX_REPEAT_TAPS:
                _give_up(frame, f"Tapping '{name}' has no effect.")
            device.tap(center[0] + random.randint(-25, 25),
                       center[1] + random.randint(-10, 10))
        if name == "attack" and center and auto_deploy:
            try:
                device.hold_touch()      # get ready while the game searches
            except AdbError as e:
                print(f"  ! {e}")
        time.sleep(random.uniform(0.45, 0.8))


def test_screen(device, rounds=15):
    """Look only: print what the bot recognises."""
    for r in range(1, rounds + 1):
        frame = device.capture()
        name, _ = classify(frame)
        scores = "  ".join(f"{b}={find(frame, b)[0]:.2f}" for b in BUTTONS)
        print(f"[{r}/{rounds}] screen={name}\n    {scores}")
        time.sleep(0.5)

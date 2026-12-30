"""Spends a full storage on walls, from the village screen (1920x1080).

Only the gold and elixir buttons are ever used. Every purchase needs a price
that was read from the button and the game's own "Upgrade Walls" question.
"""

import os
import random
import time

import cv2
import numpy as np

import adb_farm
import loot_reader
from adb_backend import AdbError

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adb_assets")
RESERVE = 5_000_000      # keep this much of each resource

BUILD = (1745, 815)      # opens the list of upgrades
CLOSE = (1888, 34)
LIST = (1405, 70, 515, 890)
UPGRADE_MORE = ADD_ONE = (907, 762)
ADD_TEN, REMOVE_ONE = (700, 762), (490, 762)
CONFIRM = (1168, 692)
CANCEL = (750, 692)
BUILDERS = (1705, 812, 80, 40)
# Per resource: its button, the price on it, the icon next to the price, and
# the left end of its storage bar, which is only coloured when it is full.
BUTTON = {"gold": (490, 950), "elixir": (700, 950)}
PRICE = {"gold": (410, 868, 162, 40), "elixir": (620, 868, 162, 40)}
ICON = {"gold": (560, 888), "elixir": (768, 888)}
BAR_END = {"gold": (1506, 48), "elixir": (1506, 122)}
BAR_COLOR = {"gold": (101, 217, 242), "elixir": (216, 116, 216)}

_templates = {}


def _find(frame, name, box=None):
    """All places where a template shows, top to bottom, as (x, y)."""
    if name not in _templates:
        _templates[name] = cv2.imread(os.path.join(ASSETS, name + ".png"))
        if _templates[name] is None:
            raise FileNotFoundError(name)
    left, top, w, h = box or (0, 0, frame.shape[1], frame.shape[0])
    r = cv2.matchTemplate(frame[top:top + h, left:left + w], _templates[name],
                          cv2.TM_CCOEFF_NORMED)
    hits = []
    while True:
        _, score, _, (x, y) = cv2.minMaxLoc(r)
        if score < 0.9:
            return sorted(hits, key=lambda p: p[1])
        hits.append((x + left, y + top))
        r[max(0, y - 20):y + 20] = 0


def is_full(frame, resource):
    x, y = BAR_END[resource]
    patch = frame[y:y + 6, x:x + 24].astype(int)
    close = np.abs(patch - BAR_COLOR[resource]).max(axis=2) < 30
    return bool(close.mean() > 0.9)


def free_builders(frame):
    shapes = loot_reader._shapes(frame, BUILDERS, 0.84, (14, 32), (5, 28),
                                 label=BUILDERS)
    if not shapes:
        return 0
    digit, score = loot_reader._match(shapes[0][2])
    return digit if score >= loot_reader.MIN_MATCH else 0


def price(frame, resource):
    """The price on a resource's button, or None if it isn't that button."""
    x, y = ICON[resource]
    b, g, r = frame[y - 4:y + 5, x - 4:x + 5].reshape(-1, 3).mean(axis=0)
    right = (r > b + 60 and g > b + 40) if resource == "gold" else \
            (r > g + 60 and b > g + 60)
    if not right:
        return None
    box, value = PRICE[resource], ""
    for _, _, cell in loot_reader._shapes(frame, box, 0.84, (12, 30), (4, 26),
                                          label=box):
        digit, score = loot_reader._match(cell)
        if score >= loot_reader.MIN_MATCH:
            value += str(digit)
    return int(value) if value else None


def _tap(device, point, wait=0.5):
    device.tap(point[0] + random.randint(-12, 12), point[1] + random.randint(-8, 8))
    time.sleep(wait + random.uniform(0, 0.15))


def _wait_for(device, check, tries=8):
    """Look until check(frame) gives something, for up to 4 seconds or so."""
    for _ in range(tries):
        found = check(device.capture())
        if found:
            return found
        time.sleep(0.1)
    return None


def _wall_rows(device):
    return _find(device.capture(), "wall_row", LIST)


def _open_walls(device):
    """Select the cheapest wall in the upgrade list, opening it if needed."""
    if adb_farm.classify(device.capture())[0] == "battle":
        _tap(device, BUILD, 0.8)
    rows = _wall_rows(device)            # the list remembers its position
    if not rows:
        for _ in range(3):
            device.swipe((1650, 300), (1650, 920), 0.12)
        time.sleep(0.5)
        rows = _wall_rows(device)
    for _ in range(14):
        if rows:
            break
        device.swipe((1650, 880), (1650, 400), 0.35)
        time.sleep(0.45)
        rows = _wall_rows(device)
    if not rows:
        return False
    if rows[-1][1] > 780:                # a cheaper wall may be just below
        device.swipe((1650, 700), (1650, 500), 0.35)
        time.sleep(0.45)
        rows = _wall_rows(device) or rows
    _tap(device, (rows[-1][0] + 110, min(rows[-1][1] + 20, 940)), 0.7)
    return True


def _buy(device, resource, budget):
    """Upgrade as many walls as the budget allows. Returns the price paid."""
    if not _open_walls(device):
        print("  no walls in the upgrade list")
        return 0
    one = _wait_for(device, lambda f: price(f, resource))
    if not one or one < 1000:
        print("  could not read the wall price")
        return 0
    count = budget // one
    if count < 1:
        return 0
    _tap(device, UPGRADE_MORE)
    # Add them all blind, then read the total once and correct it if needed.
    tens, ones = divmod(count - 1, 10)
    for point in [ADD_TEN] * tens + [ADD_ONE] * ones:
        _tap(device, point, 0.12)
    time.sleep(0.4)
    total = None
    for _ in range(25):
        before, total = total, price(device.capture(), resource)
        if total is None or total == count * one or total == before:
            break                        # unchanged: no more walls to add
        _tap(device, ADD_ONE if total < count * one else REMOVE_ONE, 0.45)
    if not total or total > budget or total % one:
        print("  the total price is not right, not buying")
        return 0

    _tap(device, BUTTON[resource], 0.4)
    if not _wait_for(device, lambda f: _find(f, "wall_confirm"), 5):
        print("  the game did not ask to upgrade walls, not buying")
        return 0
    _tap(device, CONFIRM, 0.8)
    print(f"  upgraded {total // one} walls for {total:,} {resource}")
    return total


def _back_to_village(device):
    for _ in range(8):
        frame = device.capture()
        name, center = adb_farm.classify(frame)
        if name == "battle":
            return frame
        if name in ("claim", "continue", "continue_chest", "dismiss"):
            _tap(device, center, 1.3)    # a reward popped up
            continue
        _tap(device, CANCEL if name == "okay" else CLOSE, 0.8)
    raise AdbError("Could not get back to the village after upgrading walls.")


def spend_full_storages(device, reserve=None):
    """Upgrade walls with full storages. False if both stay full."""
    reserve = RESERVE if reserve is None else reserve
    frame = device.capture()
    if adb_farm.classify(frame)[0] != "battle":
        return True                      # not in the village, try next time
    used = False
    for resource in ("gold", "elixir"):
        if not is_full(frame, resource):
            continue
        print(f"{resource.capitalize()} storage is full.")
        if free_builders(frame) < 1:
            print("  no free builder, so no walls")
            continue
        budget = (loot_reader.read_village(frame)[resource] or 0) - reserve
        if budget > 0:
            _buy(device, resource, budget)
            used = True                  # the list stays open for the next one
    if used:
        frame = _back_to_village(device)
    return not (is_full(frame, "gold") and is_full(frame, "elixir"))

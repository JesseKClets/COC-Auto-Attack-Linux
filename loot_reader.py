"""Reads the enemy's "Available Loot" numbers at 1920x1080 without OCR."""

import os

import cv2
import numpy as np

DIGITS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "adb_assets", "loot_digits.png")
LABEL = (98, 104, 164, 22)              # "Available Loot:", pure white text
ROWS = {"gold": (98, 134, 170, 36), "elixir": (98, 195, 170, 36),
        "dark_elixir": (98, 257, 170, 36)}
DAMAGE = (1740, 780, 115, 60)           # "Overall Damage", without the % sign
VILLAGE = {"gold": (1510, 36, 322, 42), "elixir": (1510, 110, 322, 42),
           "dark_elixir": (1605, 184, 222, 42), "gems": (1650, 260, 178, 42)}
CELL = (24, 32)                         # normalised digit size
MIN_MATCH = 0.72

_digits = None


def glyphs(frame, row):
    """Digit-sized bright shapes in a row, left to right."""
    return _shapes(frame, ROWS[row], 0.735, (17, 27), (6, 24))


def _shapes(frame, box, level, heights, widths, label=LABEL):
    lx, ly, lw, lh = label
    # Android dims the screen when idle; white text tells by how much.
    white = float(np.percentile(frame[ly:ly + lh, lx:lx + lw].min(axis=2), 99))
    x, y, w, h = box
    mask = (frame[y:y + h, x:x + w].min(axis=2) > level * white).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    out = []
    for i in range(1, n):
        gx, gy, gw, gh, area = stats[i]
        if (heights[0] <= gh <= heights[1] and widths[0] <= gw <= widths[1]
                and area >= 80):
            cell = (labels[gy:gy + gh, gx:gx + gw] == i).astype(np.float32)
            out.append((gx, gw, cv2.resize(cell, CELL, interpolation=cv2.INTER_AREA)))
    return sorted(out, key=lambda g: g[0])


def _load():
    global _digits
    if _digits is None:
        sheet = cv2.imread(DIGITS_FILE, cv2.IMREAD_GRAYSCALE)
        if sheet is None:
            raise FileNotFoundError(DIGITS_FILE)
        _digits = [sheet[:, i * CELL[0]:(i + 1) * CELL[0]].astype(np.float32) / 255
                   for i in range(10)]
    return _digits


def _match(cell):
    scores = [np.minimum(cell, d).sum() / np.maximum(cell, d).sum() for d in _load()]
    best = int(np.argmax(scores))
    return best, float(scores[best])


def read_row(frame, row):
    """The number, or None if it can't be read with confidence."""
    value, end = "", None
    for x, w, cell in glyphs(frame, row):
        digit, score = _match(cell)
        if score < MIN_MATCH:
            continue
        if end is not None and x - end > 22:    # too far away to belong
            break
        value += str(digit)
        end = x + w
    return int(value) if value else None


def read_damage(frame):
    """Overall damage in percent, or None."""
    value = ""
    for _, _, cell in _shapes(frame, DAMAGE, 0.8, (27, 37), (9, 34)):
        digit, score = _match(cell)
        if score >= MIN_MATCH:
            value += str(digit)
    return int(value) if value and int(value) <= 100 else None


def read_village(frame):
    """Your own gold, elixir, dark elixir and gems (None if unreadable)."""
    out = {}
    for row, box in VILLAGE.items():
        value = ""
        for _, _, cell in _shapes(frame, box, 0.84, (20, 36), (7, 34), label=box):
            digit, score = _match(cell)
            if score >= MIN_MATCH:
                value += str(digit)
        out[row] = int(value) if value else None
    return out


def read_loot(frame):
    return {row: read_row(frame, row) for row in ROWS}

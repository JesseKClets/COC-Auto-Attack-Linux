import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import adb_walls as aw
from adb_backend import AdbError


class Game:
    """A village with walls to buy; frames are just the name of the screen."""

    def __init__(self, gold=10_000_000, elixir=5_000_000, builders=5,
                 walls=230, one=500_000, dialog=True):
        self.have = {"gold": gold, "elixir": elixir}
        self.full = {"gold": 10_000_000, "elixir": 11_000_000}
        self.builders, self.walls, self.one = builders, walls, one
        self.dialog, self.count, self.screen = dialog, 0, "village"
        self.asked, self.taps = None, []

    def capture(self):
        return self.screen

    def swipe(self, *_):
        pass

    def tap(self, x, y):
        def on(p):
            return abs(x - p[0]) <= 12 and abs(y - p[1]) <= 8
        self.taps.append((x, y))
        if self.screen == "village" and on(aw.BUILD):
            self.screen = "list"
        elif self.screen == "list" and on((1601, 936)):
            self.screen, self.count = "wall", 1
        elif self.screen == "wall" and on(aw.UPGRADE_MORE):
            self.screen = "more"
        elif self.screen == "more" and on(aw.ADD_ONE):
            self.count = min(self.count + 1, self.walls)
        elif self.screen == "more" and on(aw.ADD_TEN):
            if self.count + 10 <= self.walls:
                self.count += 10
        elif self.screen == "more" and on(aw.REMOVE_ONE):
            self.count -= 1
        elif self.screen == "more" and any(on(p) for p in aw.BUTTON.values()):
            self.asked = "gold" if on(aw.BUTTON["gold"]) else "elixir"
            self.screen = "okay" if self.dialog else "gems"
        elif self.screen == "okay" and on(aw.CONFIRM):
            self.have[self.asked] -= self.count * self.one
            self.walls -= self.count
            self.screen = "list"
        elif on(aw.CLOSE):
            self.screen = "village"

    def run(self, reserve=5_000_000):
        def find(_frame, name, box=None):
            if name == "wall_row":
                return [(1491, 830), (1491, 916)] if self.walls else []
            return [(735, 305)] if self.screen == "okay" else []

        def classify(frame):
            return {"village": "battle", "okay": "okay"}.get(frame, "unknown"), None

        def price(frame, _resource):
            return self.count * self.one if frame in ("wall", "more") else None

        with mock.patch.object(aw, "_find", find), \
                mock.patch.object(aw, "price", price), \
                mock.patch.object(aw, "is_full",
                                  lambda _f, r: self.have[r] >= self.full[r]), \
                mock.patch.object(aw, "free_builders", lambda _f: self.builders), \
                mock.patch.object(aw.adb_farm, "classify", classify), \
                mock.patch.object(aw.loot_reader, "read_village",
                                  lambda _f: dict(self.have)), \
                mock.patch.object(aw.time, "sleep"), mock.patch("builtins.print"):
            return aw.spend_full_storages(self, reserve)


class Walls(unittest.TestCase):
    def test_spends_down_to_the_reserve(self):
        g = Game()
        self.assertTrue(g.run())
        self.assertEqual(g.have, {"gold": 5_000_000, "elixir": 5_000_000})
        self.assertEqual((g.walls, g.screen), (220, "village"))

    def test_both_storages(self):
        g = Game(elixir=11_000_000)
        self.assertTrue(g.run())
        self.assertEqual(g.have, {"gold": 5_000_000, "elixir": 5_000_000})

    def test_never_goes_below_the_reserve(self):
        g = Game(one=750_000)
        g.run(reserve=5_100_000)
        self.assertEqual(g.have["gold"], 5_500_000)
        g = Game()
        g.run(reserve=10_000_000)
        self.assertEqual(g.have["gold"], 10_000_000)

    def test_few_walls_left(self):
        g = Game(walls=3)
        g.run()
        self.assertEqual((g.have["gold"], g.walls), (8_500_000, 0))

    def test_nothing_full(self):
        g = Game(gold=9_999_999)
        self.assertTrue(g.run())
        self.assertEqual(g.taps, [])

    def test_stops_when_both_stay_full(self):
        for kw in ({"builders": 0}, {"walls": 0}):
            g = Game(elixir=11_000_000, **kw)
            self.assertFalse(g.run())
            self.assertEqual(g.have, {"gold": 10_000_000, "elixir": 11_000_000})
        self.assertTrue(Game(builders=0).run())     # elixir still has room

    def test_other_questions_are_not_confirmed(self):
        g = Game(dialog=False)
        g.run()
        self.assertEqual(g.have["gold"], 10_000_000)

    def test_never_taps_the_wall_ring_button(self):
        g = Game(elixir=11_000_000)
        g.run()
        self.assertFalse([p for p in g.taps if 810 < p[0] < 1000 and p[1] > 860])

    def test_not_in_the_village(self):
        g = Game()
        g.screen = "list"
        self.assertTrue(g.run())
        self.assertEqual(g.taps, [])

    def test_stuck_menu_raises(self):
        g = Game()
        g.capture = lambda: "list" if g.taps else "village"
        with self.assertRaises(AdbError):
            g.run()

    def test_price_needs_the_right_icon(self):
        self.assertIsNone(aw.price(np.zeros((1080, 1920, 3), np.uint8), "gold"))


if __name__ == "__main__":
    unittest.main()

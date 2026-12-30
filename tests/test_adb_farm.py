import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import adb_farm as af
from adb_backend import AdbError


def screen(*names):
    rng = np.random.default_rng(1)
    f = rng.integers(0, 60, (1080, 1920, 3), np.uint8)
    for n in names:
        t = af._template(n)
        x, y = af.BUTTONS[n]
        f[y:y + t.shape[0], x:x + t.shape[1]] = t
    return f


class Farm(unittest.TestCase):
    def test_each_button_is_recognised(self):
        for n in af.BUTTONS:
            self.assertEqual(af.classify(screen(n))[0], n)

    def test_popup_wins_over_village(self):
        self.assertEqual(af.classify(screen("battle", "dismiss"))[0], "dismiss")

    def test_unknown_and_blank(self):
        self.assertEqual(af.classify(screen()), ("unknown", None))
        self.assertEqual(af.classify(np.full((1080, 1920, 3), 255, np.uint8))[0],
                         "unknown")

    def test_wrong_size(self):
        with self.assertRaises(AdbError):
            af.classify(np.zeros((720, 1280, 3), np.uint8))

    def test_ring_avoids_buttons_and_troop_bar(self):
        for _ in range(200):
            pts = af.ring_points()
            self.assertEqual(len(pts), 26)
            for x, y in pts:
                self.assertTrue(150 < x < 1720 and 60 < y < 770)
                self.assertFalse(x > 1580 and y > 690)      # Next button

    def test_drag_starts_on_open_grass(self):
        starts = {af.drag_path()[0] for _ in range(60)}
        self.assertEqual(starts, {(435, 722), (1450, 745)})

    def test_leftover_taps_use_both_corners(self):
        pts = af.leftover_taps()
        self.assertEqual(len(pts), 8)
        self.assertEqual(sum(x < 900 for x, _ in pts), 4)

    def test_side_points_alternate_sides(self):
        for _ in range(100):
            pts = af.side_points()
            self.assertEqual(len(pts), 26)
            for a, b in zip(pts[::2], pts[1::2]):
                self.assertLess(min(a[0], b[0]), 930)
                self.assertGreater(max(a[0], b[0]), 870)
            for x, y in pts:
                self.assertTrue(150 < x < 1720 and 60 < y < 770)

    def test_heroes_land_together_on_the_ring(self):
        for _ in range(50):
            (x1, y1), (x2, y2), last = af.hero_points()
            self.assertTrue(any(abs(last[0] - x) <= af.JITTER and
                                abs(last[1] - y) <= af.JITTER
                                for x, y in af.CORNERS))
            self.assertLess(abs(x1 - x2) + abs(y1 - y2), 400)
            self.assertTrue(150 < x1 < 1720 and 60 < y1 < 770)

    def test_spells_spread_inside_the_base(self):
        for _ in range(50):
            pts = af.spell_points()
            self.assertEqual(len(pts), 11)
            for x, y in pts:
                self.assertTrue(470 < x < 1340 and 195 < y < 745)

    def test_finish_order(self):
        for _ in range(30):
            taps = af.finish_taps(af.HERO_CARDS, True)
            at = [t[:2] for t in taps]
            self.assertEqual(at[0:12:4], af.HERO_CARDS)
            self.assertEqual(sorted(at[12:15]), af.HERO_CARDS)
            self.assertEqual(at[15], af.SPELL_CARD)
            self.assertEqual(len(at), 27)
            self.assertLess(sum(t[2] for t in taps), 8)
        self.assertEqual(af.finish_taps([], False), [])

    def _deploy_with_stuck_hero(self, opens_at):
        """Run deploy() with the first hero refused until `opens_at` is tapped."""
        state = {"troops": True, "stuck": True, "others": True, "spells": True}
        corners = []

        def active(_frame, card):
            if card == af.TROOP_CARD:
                return state["troops"]
            if card == af.SPELL_CARD:
                return state["spells"]
            return state["stuck"] if card == af.HERO_CARDS[0] else state["others"]

        def quick_taps(points):
            at = [tuple(p[:2]) for p in points]
            if af.SPELL_CARD in at:
                state["others"] = state["spells"] = False
            for corner in af.CORNERS:
                if corner in at:
                    corners.append(corner)
                    self.assertEqual(at, [af.HERO_CARDS[0], corner, af.HERO_CARDS[0]])
                    if corner == opens_at:
                        state["stuck"] = False
            state["troops"] = False

        device = mock.Mock()
        device.quick_taps.side_effect = quick_taps
        with mock.patch.object(af, "card_active", side_effect=active), \
                mock.patch.object(af, "DRAG_CHANCE", 0), \
                mock.patch.object(af.time, "sleep"), mock.patch("builtins.print"):
            af.deploy(device)
        return corners, state

    def test_refused_hero_goes_to_a_corner(self):
        for corner in af.CORNERS:
            for _ in range(10):
                tried, state = self._deploy_with_stuck_hero(corner)
                self.assertEqual(tried[-1], corner)
                self.assertFalse(state["stuck"])

    def test_refused_hero_does_not_loop_forever(self):
        tried, _ = self._deploy_with_stuck_hero(None)
        self.assertEqual(sorted(tried), sorted(af.CORNERS))

    def test_loot_needs_two_equal_readings(self):
        a = {"gold": 100, "elixir": 50, "dark_elixir": 1}
        b = {"gold": 900, "elixir": 50, "dark_elixir": None}
        none = dict.fromkeys(a)
        for reads, want in (([b, a, a], 150), ([none] * 5, None), ([a, b, a, b, a], None)):
            with mock.patch.object(af.loot_reader, "read_loot", side_effect=reads), \
                    mock.patch.object(af.time, "sleep"):
                self.assertEqual(af.scout_loot(mock.Mock()), want)

    def battle(self, damage, clock_step):
        """Play from a deployed battle; return the taps and the time used."""
        dev, clock, state = mock.Mock(), [0.0], ["surrender"]
        dev.capture.side_effect = lambda: screens[state[0]]
        screens = {n: screen(n) for n in ("surrender", "okay", "battle")}

        def tap(x, y):
            state[0] = {"surrender": "okay", "okay": "battle"}.get(state[0], "battle")
            taps.append(clock[0])
        taps = []
        dev.tap.side_effect = tap

        def sleep(t):
            clock[0] += t * clock_step
        with mock.patch.object(af, "deploy"), \
                mock.patch.object(af.loot_reader, "read_damage", return_value=damage), \
                mock.patch.object(af.time, "time", side_effect=lambda: clock[0]), \
                mock.patch.object(af.time, "sleep", side_effect=sleep):
            self.assertTrue(af.play(dev))
        self.assertEqual(len(taps), 2)       # Surrender, Okay
        return taps[0]

    def test_ends_at_damage(self):
        for _ in range(4):
            self.assertLess(self.battle(af.END_DAMAGE + af.END_SPREAD, 1), 5)
        with mock.patch.object(af.random, "randint", side_effect=lambda a, b: b):
            self.assertGreaterEqual(self.battle(52, 1), 40)   # picked 53

    def test_ends_after_time(self):
        for damage in (49, None):
            self.assertTrue(40 <= self.battle(damage, 1) <= 47)

    def test_waits_for_next_before_attacking(self):
        clock = [0.0]

        class Stop(Exception):
            pass

        def run(seen):
            names = iter(seen)
            with mock.patch.object(af, "classify",
                                   side_effect=lambda _f: (next(names, seen[-1]), (1, 1))), \
                    mock.patch.object(af, "scout_loot", side_effect=Stop) as scout, \
                    mock.patch.object(af, "deploy", side_effect=Stop) as deploy, \
                    mock.patch.object(af.time, "time", side_effect=lambda: clock[0]), \
                    mock.patch.object(af.time, "sleep", side_effect=lambda t: clock.__setitem__(
                        0, clock[0] + t)), mock.patch("builtins.print"):
                with self.assertRaises(Stop):
                    af.play(mock.Mock())
            return scout.called, deploy.called

        self.assertEqual(run(["end_battle", "next"]), (True, False))
        self.assertEqual(run(["end_battle"]), (False, True))   # Next never comes

    def test_stuck_menu_stops(self):
        dev = mock.Mock()
        dev.capture.return_value = screen("find_match")
        with mock.patch.object(af.time, "sleep"), \
                mock.patch.object(af.cv2, "imwrite"):
            with self.assertRaisesRegex(AdbError, "no effect"):
                af.play(dev)


if __name__ == "__main__":
    unittest.main()

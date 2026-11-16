import unittest

from tests.helpers import ROOT  # noqa: F401
import pathing

WALL = dict(walls=[[(.40, .30), (.60, .30), (.60, .50), (.40, .50)]], drums=[])
ME = dict(x=.5, y=.8, rx=.015, ry=.02)


class Route(unittest.TestCase):
    def test_straight_when_free(self):
        pts = pathing.route(dict(walls=[], drums=[]), ME, (.5, .1), 1448, 664)
        self.assertEqual(len(pts), 2)

    def test_detour_around_wall(self):
        pts = pathing.route(WALL, ME, (.5, .1), 1448, 664)
        self.assertGreater(len(pts), 2)
        self.assertTrue(any(p[0] < .40 or p[0] > .60 for p in pts[1:-1]))
        for a, b in zip(pts, pts[1:]):                         # kein Wegstück durch die Mauer
            for t in (.25, .5, .75):
                x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
                self.assertFalse(.40 < x < .60 and .30 < y < .50)

    def test_no_player_no_route(self):
        self.assertIsNone(pathing.route(WALL, None, (.5, .1), 1448, 664))

    def test_fast_enough(self):
        import time
        t = time.perf_counter()
        for _ in range(20):
            pathing.route(WALL, ME, (.5, .1), 1448, 664)
        self.assertLess((time.perf_counter() - t) / 20, .05)    # < 50 ms pro Weg (Takt ~70 ms)


if __name__ == '__main__':
    unittest.main()

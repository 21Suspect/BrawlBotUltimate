import unittest

from tests.helpers import ROOT  # noqa: F401  (Suchpfad)
import ranges
import scene


class Safety(unittest.TestCase):
    def test_extremes(self):
        self.assertAlmostEqual(scene.safety([0, 0], []), 100.0, places=3)
        self.assertLess(scene.safety([], [0, 0, 0]), 1.0)

    def test_monotonic(self):
        far, near = scene.safety([2], [20]), scene.safety([2], [2])
        self.assertGreater(far, near)
        self.assertGreater(scene.safety([1, 1], [3]), scene.safety([], [3]))      # Mitspieler helfen
        self.assertGreater(scene.safety([2], [3], hp=1.0), scene.safety([2], [3], hp=.2))

    def test_only_three_enemies_count(self):
        self.assertEqual(scene.safety([], [1, 1, 1]), scene.safety([], [1, 1, 1, 1, 1]))   # Brawl Ball: 3 Gegner, 2 Mitspieler

    def test_tiles_camera_model(self):
        """Distances use the measured perspective camera (camera.py): one ground tile is 1.0 tile anywhere, and a tile looks smaller
        near the top of the screen than near the bottom (Nov 2026: the old constants underestimated distances upwards by ~14 %)."""
        import camera
        for x, y in ((.5, .5), (.5, .2), (.5, .85), (.2, .5)):
            a = dict(x=x, y=y)
            for dx, dy in ((1, 0), (0, 1), (3, -4)):
                bx, by = camera.offset(a, dx, dy)
                self.assertAlmostEqual(scene.tiles(a, dict(x=bx, y=by), 1448, 664), (dx * dx + dy * dy) ** .5, places=3)
        top = camera.offset(dict(x=.5, y=.15), 1, 0)[0] - .5
        bottom = camera.offset(dict(x=.5, y=.85), 1, 0)[0] - .5
        self.assertLess(top, bottom)


class Ranges(unittest.TestCase):
    def test_lookup(self):
        self.assertEqual(ranges.attack_range('Bull'), 5.33)
        self.assertEqual(ranges.attack_range(' EL PRIMO '), 3)
        self.assertEqual(ranges.attack_range(None), ranges.DEFAULT)
        self.assertEqual(ranges.attack_range('unbekannt'), ranges.DEFAULT)


if __name__ == '__main__':
    unittest.main()

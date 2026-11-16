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

    def test_tiles_vertical_squash(self):
        a, b = dict(x=.5, y=.5), dict(x=.5, y=.5 + scene.TILE_W * scene.TILE_VY * 1448 / 664)
        self.assertAlmostEqual(scene.tiles(a, b, 1448, 664), 1.0, places=3)


class Ranges(unittest.TestCase):
    def test_lookup(self):
        self.assertEqual(ranges.attack_range('Bull'), 5.33)
        self.assertEqual(ranges.attack_range(' EL PRIMO '), 3)
        self.assertEqual(ranges.attack_range(None), ranges.DEFAULT)
        self.assertEqual(ranges.attack_range('unbekannt'), ranges.DEFAULT)


if __name__ == '__main__':
    unittest.main()

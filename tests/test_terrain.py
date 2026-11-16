"""Hindernis- und Ballerkennung auf echten Bildern: Flipper-Karte (Sternblöcke, rosa Ball) und die frühere Karte (gelbe Kisten, Tonnen)."""
import unittest
from pathlib import Path

import cv2
import numpy as np

from tests.helpers import ROOT  # noqa: F401
import scene

FIX = Path(__file__).resolve().parent / 'fixtures'


def load(name):
    return cv2.imread(str(FIX / name))


def wall_mask(img, terrain):
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.uint8)
    for poly in terrain['walls']:
        cv2.fillPoly(m, [np.array([[p[0] * w, p[1] * h] for p in poly], np.int32)], 255)
    return m


class Flipper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = load('flipper_battle.jpg')
        cls.t = scene.find_terrain(cls.img)

    def test_map_kind_and_no_drums(self):
        self.assertEqual(self.t['map'], 'flipper')
        self.assertEqual(self.t['drums'], [])                    # die blauen Bodenflächen sind keine Tonnen

    def test_block_tops_are_walls(self):
        m = wall_mask(self.img, self.t)
        for x, y in ((395, 434), (443, 434), (730, 320), (916, 295), (420, 178), (1033, 75), (581, 602), (881, 602)):
            self.assertTrue(m[y, x] > 0, f'Block bei {(x, y)} nicht erkannt')

    def test_floor_bushes_and_players_are_not_walls(self):
        m = wall_mask(self.img, self.t)
        for x, y in ((300, 300), (700, 550), (1000, 380), (455, 340), (590, 255), (730, 110), (1250, 120), (100, 330), (1390, 330)):
            self.assertEqual(m[y, x], 0, f'{(x, y)} fälschlich als Mauer')

    def test_wall_count_is_reasonable(self):
        self.assertTrue(15 <= len(self.t['walls']) <= 40, len(self.t['walls']))

    def test_ball_in_bushes_found_and_button_is_not_ball(self):
        b = scene.find_ball(self.img, flipper=True)
        self.assertIsNotNone(b)
        self.assertAlmostEqual(float(b['x']), 0.717, delta=.012)
        self.assertAlmostEqual(float(b['y']), 0.448, delta=.02)

    def test_clear_ball(self):
        img = load('flipper_ball_clear.jpg')
        b = scene.find_ball(img, flipper=True)
        self.assertIsNotNone(b)
        self.assertAlmostEqual(float(b['x']), 0.609, delta=.012)
        self.assertAlmostEqual(float(b['y']), 0.80, delta=.02)

    def test_skull_button_never_ball(self):
        img = load('flipper_battle.jpg')
        b = scene.find_ball_classic(img)
        if b:
            self.assertGreater(np.hypot(float(b['x']) - .738, (float(b['y']) - .753) * 664 / 1448), .05)


class Standard(unittest.TestCase):
    """Frühere Karte: gelbe Kisten ohne Stern, Tonnen. (Kein echtes Kampfbild mehr als Vorlage vorhanden – synthetisches Bild.)"""

    def frame(self):
        img = np.full((664, 1448, 3), (70, 140, 60), np.uint8)                        # grüner Boden
        for x in (400, 700):
            cv2.rectangle(img, (x, 250), (x + 130, 330), cv2.cvtColor(np.uint8([[[20, 170, 225]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist(), -1)   # gelbe Kiste
        return img

    def test_yellow_crates_without_star_are_walls_but_not_flipper(self):
        t = scene.find_terrain(self.frame())
        self.assertEqual(t['map'], 'standard')
        self.assertGreaterEqual(len(t['walls']), 2)
        self.assertEqual(scene.find_star_blocks(self.frame()), [])

    def test_pink_ball_not_used_on_standard_map(self):
        img = load('flipper_battle.jpg')
        self.assertNotEqual(scene.find_ball(img, flipper=True), scene.find_ball(img, flipper=False))   # nur auf Flipper-Karte rosa Ball

if __name__ == '__main__':
    unittest.main()

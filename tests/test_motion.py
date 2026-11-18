import unittest
from pathlib import Path

import cv2
import numpy as np

from tests.helpers import ROOT  # noqa: F401
import motion
import scene

FIX = Path(__file__).resolve().parent / 'fixtures'


def shifted(img, tx, ty):
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


class Estimator(unittest.TestCase):
    def setUp(self):
        self.img = cv2.imread(str(FIX / 'flipper_battle.jpg'))

    def test_known_shifts(self):
        for tx, ty in ((12, -8), (-20, 0), (0, 16), (4, 4), (0, 0)):
            e = motion.MotionEstimator()
            e.update(self.img)
            dx, dy, resp = e.update(shifted(self.img, tx, ty))
            self.assertAlmostEqual(dx, tx, delta=1.5, msg=(tx, ty))
            self.assertAlmostEqual(dy, ty, delta=1.5, msg=(tx, ty))
            self.assertGreater(resp, motion.MIN_RESPONSE)

    def test_hud_does_not_pull_estimate_to_zero(self):
        """Joysticks/Spielstand stehen fest, auch wenn das Feld wandert: ausgewertet wird nur das Spielfeld."""
        moved = shifted(self.img, 18, 0)
        moved[:int(.14 * 664), :] = self.img[:int(.14 * 664), :]
        moved[int(.7 * 664):, :] = self.img[int(.7 * 664):, :]
        e = motion.MotionEstimator()
        e.update(self.img)
        self.assertAlmostEqual(e.update(moved)[0], 18, delta=2)

    def test_total_accumulates_and_counts(self):
        e = motion.MotionEstimator()
        e.update(self.img)
        cur = self.img
        for _ in range(4):
            cur = shifted(cur, 6, 0)
            e.update(cur)
        self.assertAlmostEqual(e.total[0], 24, delta=4)
        self.assertEqual((e.n_ok, e.n_total), (4, 4))

    def test_scene_change_and_blank_frames_are_rejected(self):
        e = motion.MotionEstimator()
        e.update(self.img)
        black = np.zeros_like(self.img)
        dx, dy, resp = e.update(black)
        self.assertEqual((dx, dy), (0.0, 0.0))
        self.assertEqual(e.n_ok, 0)

    def test_none_and_reset(self):
        e = motion.MotionEstimator()
        self.assertEqual(e.update(None)[:2], (0.0, 0.0))
        e.update(self.img)
        e.reset()
        self.assertEqual(e.total, [0.0, 0.0])

    def test_tiles_and_world_position(self):
        tx, ty = motion.to_tiles(scene.TILE_W * 1448, scene.TILE_W * 1448 * scene.TILE_VY)
        self.assertAlmostEqual(tx, 1.0)
        self.assertAlmostEqual(ty, 1.0)
        me = dict(x=.5, y=.5)
        self.assertEqual(motion.world_position([10.0, -4.0], me), (.5 * 1448 - 10.0, .5 * 664 + 4.0))


if __name__ == '__main__':
    unittest.main()

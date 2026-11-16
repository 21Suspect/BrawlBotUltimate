import unittest

import cv2
import numpy as np

from tests.helpers import ROOT  # noqa: F401
import tracker


def frame_with_bar(color, x=900, y=500, w=2000, h=920, bw=84, bh=9):
    img = np.full((h, w, 3), 100, np.uint8)
    cv2.rectangle(img, (x - 3, y - 3), (x + bw + 3, y + bh + 3), (20, 20, 20), -1)     # dunkler Rand
    cv2.rectangle(img, (x, y), (x + bw, y + bh), color, -1)
    return img


class Detect(unittest.TestCase):
    def test_red_bar_is_enemy(self):
        res = tracker.detect(frame_with_bar((40, 16, 224)))            # BGR ≈ #E01028
        self.assertEqual(len(res['enemies']), 1)
        e = res['enemies'][0]
        self.assertAlmostEqual(e['bar_x'], (900 + 42) / 2000, delta=.01)
        self.assertGreater(e['y'], e['bar_y'])                          # Standfläche liegt unter dem Balken
        self.assertEqual(res['mates'], [])
        self.assertIsNone(res['me'])

    def test_cyan_bar_is_mate(self):
        res = tracker.detect(frame_with_bar((240, 200, 40)))
        self.assertEqual(len(res['mates']), 1)
        self.assertEqual(res['enemies'], [])

    def test_empty_frame(self):
        res = tracker.detect(np.full((920, 2000, 3), 100, np.uint8))
        self.assertEqual((res['enemies'], res['mates'], res['me']), ([], [], None))

    def test_no_battle_without_me(self):
        t = tracker.Tracker()
        out = t.update(frame_with_bar((40, 16, 224)), 1.0)
        self.assertFalse(out['battle'])
        self.assertEqual(out['enemies'], [])


if __name__ == '__main__':
    unittest.main()

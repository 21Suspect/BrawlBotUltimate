import unittest

import cv2
import numpy as np

from tests.helpers import ROOT  # noqa: F401
import tracker


def frame_with_bar(color, x=900, y=500, w=2000, h=920, bw=84, bh=9, label=True):
    img = np.full((h, w, 3), 100, np.uint8)
    if label:                                                          # Lebenszahl (weiß) über dem Balken, wie im Spiel
        cv2.rectangle(img, (x + 10, y - 26), (x + 70, y - 8), (255, 255, 255), -1)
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


class RewardScreen(unittest.TestCase):
    """Grüne Belohnungsbilder (Sternbelohnung 'SELTEN', Tägliche Siege) wurden als Kampf erkannt: grüne Schrift mit schwarzem Rand + orange Fläche."""

    def frame(self):
        img = np.full((664, 1448, 3), (40, 200, 40), np.uint8)                       # leuchtend grüner Hintergrund
        img[:, :] = (50, 230, 60)
        cv2.rectangle(img, (560, 40), (900, 120), (0, 0, 0), -1)                      # schwarz umrandete grüne Schrift
        cv2.rectangle(img, (570, 50), (890, 110), (60, 235, 56), -1)
        cv2.rectangle(img, (560, 130), (900, 330), (30, 140, 250), -1)                # orange Fläche unter dem 'Namen'
        return img

    def test_green_background_is_never_battle(self):
        t = tracker.Tracker()
        img = self.frame()
        for i in range(6):
            res = t.update(img, i * .1)
            self.assertFalse(res['battle'])
            self.assertIsNone(res['me'])

    def test_running_battle_ends_immediately_on_green_screen(self):
        t = tracker.Tracker()
        t.battle, t.streak = True, 5
        res = t.update(self.frame(), 1.0)
        self.assertFalse(res['battle'])

    def test_real_battle_frame_still_starts_battle(self):
        from pathlib import Path
        img = cv2.imread(str(Path(__file__).resolve().parent / 'fixtures' / 'flipper_battle.jpg'))
        t = tracker.Tracker()
        t.update(img, 0.0)
        res = t.update(img, 0.05)
        self.assertTrue(res['battle'])
        self.assertIsNotNone(res['me'])
        self.assertLess(tracker.detect(img)['green_frac'], tracker.GREEN_MAX)


class RealRewardFrame(unittest.TestCase):
    def test_real_star_drop_frame_is_not_a_battle(self):
        from pathlib import Path
        img = cv2.imread(str(Path(__file__).resolve().parent / 'fixtures' / 'reward_star_drop.jpg'))
        t = tracker.Tracker()
        for i in range(5):
            res = t.update(img, i * .05)
        self.assertFalse(res['battle'])
        self.assertGreater(tracker.detect(img)['green_frac'], tracker.GREEN_MAX)

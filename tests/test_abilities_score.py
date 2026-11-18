import unittest
from pathlib import Path

import cv2

from tests.helpers import ROOT  # noqa: F401
import abilities
import score

FIX = Path(__file__).resolve().parent / 'fixtures'


def load(n):
    return cv2.imread(str(FIX / n))


class Abilities(unittest.TestCase):
    def test_super_ready_orange(self):
        self.assertTrue(abilities.ready(load('ready_super_orange.jpg'), 'super'))

    def test_super_not_ready_when_charging_or_grey(self):
        self.assertFalse(abilities.ready(load('super_charging.jpg'), 'super'))           # dunkelblau mit Ring
        self.assertFalse(abilities.ready(load('flipper_battle.jpg'), 'super'))           # weiß/grau

    def test_gadget_green_ready_dark_not(self):
        self.assertTrue(abilities.ready(load('flipper_battle.jpg'), 'gadget'))
        self.assertFalse(abilities.ready(load('super_charging.jpg'), 'gadget'))

    def test_ready_map_hyper_unknown(self):
        m = abilities.ready_map(load('flipper_battle.jpg'))
        self.assertIsNone(m['hyper'])
        self.assertEqual((m['super'], m['gadget']), (False, True))

    def test_fraction_range_and_edges(self):
        for n in ('ready_super_orange.jpg', 'super_charging.jpg', 'flipper_battle.jpg'):
            for b in abilities.BUTTONS:
                self.assertTrue(0.0 <= abilities.fraction(load(n), b) <= 1.0)
        import numpy as np
        self.assertEqual(abilities.fraction(np.zeros((20, 20, 3), np.uint8), 'super'), 0.0)      # zu kleines Bild


class Score(unittest.TestCase):
    def test_zero_zero(self):
        self.assertEqual(score.read_score(load('score_0_0.jpg')), (0, 0))

    def test_one_nil(self):
        self.assertEqual(score.read_score(load('score_1_0.jpg')), (1, 0))

    def test_two_nil(self):
        self.assertEqual(score.read_score(load('score_2_0.jpg')), (2, 0))

    def test_unreadable_gives_none(self):
        import numpy as np
        self.assertEqual(score.read_score(np.zeros((664, 1448, 3), np.uint8)), (None, None))

    def test_injected_ocr(self):
        calls = []

        def fake(img):
            calls.append(1)
            return [('2', .4, .4, .2, .2)]
        self.assertEqual(score.read_digit(load('score_0_0.jpg'), score.LEFT, ocr_fn=fake), 2)
        self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()

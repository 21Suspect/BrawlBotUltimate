import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests.helpers import ROOT
import brawlers
import gamelog



def cell(text, col, row_y):
    return (text, gamelog.COLS[col] - .02, row_y - .015, .04, .03)


class GameLog(unittest.TestCase):
    def test_same_name_tolerates_ocr_errors(self):
        self.assertTrue(gamelog.same_name('Z1Suspect', '21Suspect'))
        self.assertTrue(gamelog.same_name('21 Suspect', '21Suspect'))
        self.assertFalse(gamelog.same_name('Crash mate', '21Suspect'))
        self.assertFalse(gamelog.same_name(None, '21Suspect'))
        self.assertFalse(gamelog.same_name('', ''))

    def test_takedowns_variants_parse(self):
        texts = [cell('3/0', 0, .58), cell('3 | 1', 1, .58), cell('2 \\ 2', 2, .58), cell('Zara', 0, .455), cell('Z1Suspect', 1, .455)]
        st = gamelog.parse_stats(texts)
        self.assertEqual((st['players'][0]['takedowns'], st['players'][0]['tode']), (3, 0))
        self.assertEqual((st['players'][1]['takedowns'], st['players'][1]['tode']), (3, 1))
        self.assertEqual((st['players'][2]['takedowns'], st['players'][2]['tode']), (2, 2))
        self.assertEqual(st['players'][1]['name'], 'Z1Suspect')

    def test_summary_finds_own_row_with_misread_name(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(gamelog, 'GAMES', Path(tmp)), mock.patch.object(gamelog, '_player_name', lambda: '21Suspect'):
            stats = dict(title='SIEG!', mode='BRAWLBALL', map='Spaßspirale', tore_blau=2, tore_rot=0,
                         players=[dict(name='Zara', takedowns=1, tode=0, schaden=10), dict(name='Z1Suspect', takedowns=3, tode=1, schaden=999),
                                  dict(name='Iron', takedowns=0, tode=0, schaden=5)] + [dict(name=None)] * 3)
            gamelog.write_game(stats, None, dict(brawler='Kaze'), [], dict(kampf=dict(id='x', passes=dict(tried=3, ok=2, lost=1))))
            line = (Path(tmp) / 'summary.log').read_text()
            self.assertIn('ich: 3/1 Schaden 999', line)
            self.assertIn('Brawler Kaze', line)
            rec = json.loads(next(Path(tmp).glob('*.json')).read_text())
            self.assertEqual(rec['kampf']['passes']['ok'], 2)


class ViewerControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import signal
        signal.alarm(60)
        sys.path.insert(0, str(ROOT / 'src'))
        import viewer
        cls.viewer = viewer
        signal.alarm(0)

    def fake(self, **kw):
        import motion
        d = dict(screen_key='lobby', tracks=None, safety_v=None, stream=types.SimpleNamespace(orientation=None), motion=motion.MotionEstimator(),
                 navigator=types.SimpleNamespace(steps=[dict(what='tap')]), last_small=None)
        d.update(kw)
        return types.SimpleNamespace(**d)

    def call(self, fake, msg):
        return self.viewer.Delegate.handle_control(fake, msg)

    def test_state(self):
        r = self.call(self.fake(), dict(cmd='state'))
        self.assertEqual((r['ok'], r['screen'], r['battle']), (True, 'lobby', False))

    def test_world_without_and_with_figure(self):
        r = self.call(self.fake(), dict(cmd='world'))
        self.assertEqual((r['ok'], r['me'], r['battle']), (True, None, False))
        r = self.call(self.fake(tracks=dict(me=dict(x=.4, y=.6), hp=1.0)), dict(cmd='world'))
        self.assertEqual((r['me'], r['battle']), ([.4, .6], True))
        self.assertEqual(len(r['total']), 2)

    def test_steps_and_unknown_command(self):
        self.assertEqual(self.call(self.fake(), dict(cmd='steps'))['steps'][0]['what'], 'tap')
        r = self.call(self.fake(), dict(cmd='gibtsnicht'))
        self.assertFalse(r['ok'])
        self.assertIn('unbekannt', r['error'])

    def test_shot_without_image_is_an_error(self):
        r = self.call(self.fake(), dict(cmd='shot'))
        self.assertFalse(r['ok'])

    def test_motion_sampling_command(self):
        frames = [np.zeros((664, 1448, 3), np.uint8)]
        f = self.fake(last_small=frames[0])
        r = self.call(f, dict(cmd='motion', secs=.1))
        self.assertTrue(r['ok'])
        self.assertIsInstance(r['samples'], list)


if __name__ == '__main__':
    unittest.main()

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

sys.path.insert(0, str(ROOT / 'tools'))
import measure_speed as ms                                          # noqa: E402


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


class SpeedTool(unittest.TestCase):
    def sample(self, me, total, t):
        return dict(me=list(me), total=list(total), t=t)

    def test_world_speed_with_following_camera(self):
        """Figur bleibt auf dem Bild stehen, Hintergrund wandert 100 px/s nach links -> Spieler läuft 100 px/s nach rechts."""
        a, b = self.sample((.5, .5), (0, 0), 10.0), self.sample((.5, .5), (-100, 0), 11.0)
        import scene
        self.assertAlmostEqual(ms.speed_from_samples(a, b), 100 / (scene.TILE_W * 1448), places=3)

    def test_world_speed_with_clamped_camera(self):
        a, b = self.sample((.5, .5), (0, 0), 10.0), self.sample((.5 + 100 / 1448, .5), (0, 0), 11.0)
        import scene
        self.assertAlmostEqual(ms.speed_from_samples(a, b), 100 / (scene.TILE_W * 1448), places=3)

    def test_vertical_is_stretched_like_the_game_floor(self):
        import scene
        a, b = self.sample((.5, .5), (0, 0), 0.0), self.sample((.5, .5), (0, -80), 1.0)
        self.assertAlmostEqual(ms.speed_from_samples(a, b), 80 / (scene.TILE_W * 1448 * scene.TILE_VY), places=3)

    def test_missing_figure_or_too_short(self):
        self.assertIsNone(ms.speed_from_samples(dict(me=None, total=[0, 0], t=0), self.sample((.5, .5), (0, 0), 1)))
        self.assertIsNone(ms.speed_from_samples(self.sample((.5, .5), (0, 0), 0), self.sample((.6, .5), (0, 0), .2)))

    def test_measure_current_takes_best_direction(self):
        seq = iter([dict(me=[.5, .5], total=[0, 0], t=0.0), dict(me=[.5, .5], total=[0, 0], t=1.4),            # Richtung 1: Wand, steht
                    dict(me=[.5, .5], total=[0, 0], t=2.0), dict(me=[.5, .5], total=[-120, 0], t=3.4),          # Richtung 2: läuft
                    dict(me=[.5, .5], total=[0, 0], t=4.0), dict(me=[.5, .5], total=[-60, 0], t=5.4)])          # Richtung 3: langsamer
        sent = []

        def send(msg, timeout=0):
            sent.append(msg['cmd'])
            return next(seq) if msg['cmd'] == 'world' else dict(ok=True)
        with mock.patch.object(ms.control, 'send', send), mock.patch.object(ms.time, 'sleep', lambda s: None):
            v = ms.measure_current()
        import scene
        self.assertAlmostEqual(v, 120 / 1.4 / (scene.TILE_W * 1448), places=3)
        self.assertEqual(sent.count('move'), 3)
        self.assertEqual(sent.count('stop'), 3)

    def test_store_writes_speed_with_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / 'brawlers.json'
            shutil.copy(brawlers.PATH, copy)
            with mock.patch.object(brawlers, 'PATH', copy):
                ms.store({'Kaze': 4.1234, 'Fantasie': 3.0, 'Najia': None})
            data = json.loads(copy.read_text())['brawlers']
            self.assertEqual(data['kaze']['speed'], 4.12)
            self.assertEqual(data['kaze']['sources']['speed'], 'game')
            self.assertNotIn('fantasie', data)
            self.assertIsNone(data['najia'].get('speed'))


if __name__ == '__main__':
    unittest.main()

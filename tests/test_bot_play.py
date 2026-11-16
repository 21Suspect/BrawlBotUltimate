import tempfile
import time
import unittest

from tests.helpers import ROOT, at, ball_at, fig, tracks
from tests.test_controls import FakeStream, wait_for
import bot
import controls
import recorder

ME = fig(.5, .8)


class FakeApp:
    def __init__(self):
        self.stream = FakeStream()
        self.tracks = tracks(ME, enemies=[at(ME, 0, -3)], ball=ball_at(ME, 0, -5))
        self.terrain = dict(walls=[], drums=[])
        self.safety_v = 80.0
        self.screen_key = 'battle'


class PlayTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = FakeApp()
        self.b = bot.BotRunner(self.app)
        self.b.cfg = dict(brawler='Bull', autoaim=True)
        self.b.rec = recorder.Recorder(self.tmp.name)

    def tearDown(self):
        self.b.rec.close()
        self.tmp.cleanup()

    def test_play_moves_shoots_and_records_without_blocking(self):
        t = time.perf_counter()
        self.b._play()
        self.assertLess(time.perf_counter() - t, .1)
        log = self.app.stream.log
        self.assertEqual(log[0], {controls.F_MOVE: controls.MOVE_CENTER})                 # Bewegung gestartet
        self.assertTrue(wait_for(lambda: {controls.F_AIM: controls.AIM_CENTER} in log))   # Autoaim-Schuss (Gegner in Reichweite)
        self.assertTrue(self.b.rec.active)
        path = self.b.rec.close()
        meta, rows = recorder.load(path)
        self.assertEqual(meta['brawler'], 'Bull')
        self.assertEqual(len(rows), 1)
        self.assertIn('d', rows[0])

    def test_shot_not_repeated_faster_than_cooldown(self):
        self.b._play()
        n = lambda: sum(1 for x in self.app.stream.log if x.get('1') == controls.AIM_CENTER or x.get(controls.F_AIM) == controls.AIM_CENTER)
        wait_for(lambda: n() >= 1)
        for _ in range(5):
            self.b._play()
        time.sleep(.2)
        self.assertEqual(n(), 1)

    def test_no_me_is_skipped(self):
        self.app.tracks = tracks(None)
        self.b._play()
        self.assertEqual(self.app.stream.log, [])


if __name__ == '__main__':
    unittest.main()

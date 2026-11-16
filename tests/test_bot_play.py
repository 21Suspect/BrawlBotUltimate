import tempfile
import time
import unittest

from tests.helpers import ROOT, at, ball_at, fig, tracks
from concurrent.futures import Future
from tests.test_controls import FakeStream, wait_for


def done():
    f = Future()
    f.set_result(None)
    return f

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


class PassAim(unittest.TestCase):
    def test_pass_uses_manual_aim_even_with_autoaim(self):
        app = FakeApp()
        app.tracks = tracks(ME, mates=[at(ME, 3, -3)], ball=ball_at(ME, 0, -.6))
        b = bot.BotRunner(app)
        b.cfg = dict(brawler='Bull', autoaim=True)
        b._play()
        log = app.stream.log
        self.assertTrue(wait_for(lambda: any(set(e) == {controls.F_AIM} and e[controls.F_AIM] not in (None, controls.AIM_CENTER) for e in log)),
                        'Ziel-Joystick wurde nicht aus der Mitte gezogen')
        pulled = [e[controls.F_AIM] for e in log if set(e) == {controls.F_AIM} and e[controls.F_AIM] not in (None, controls.AIM_CENTER)][0]
        self.assertGreater(pulled[0], controls.AIM_CENTER[0])         # Mitspieler rechts oben
        self.assertLess(pulled[1], controls.AIM_CENTER[1])


class Watchdog(unittest.TestCase):
    """Wächter: tut sich lange nichts, wird in die Mitte getippt."""

    def setUp(self):
        import threading
        self.app = FakeApp()
        self.app.tracks = None
        self.app.navigator = type('Nav', (), dict(lock=threading.Lock(), resets=0, reset_touch=lambda self_: setattr(self_, 'resets', self_.resets + 1)))()
        self.b = bot.BotRunner(self.app)
        self.b.on = True

    def feed(self, screen, times):
        out = []
        for t in times:
            out.append(self.b._watchdog(screen, now=t))
        return out

    def test_taps_center_after_long_inactivity(self):
        calls = []
        self.app.stream.tap = lambda x, y, hold=.06: (calls.append((x, y)), done())[1]
        r = self.feed('unknown', [0.0, 10.0, 39.0, 41.0, 60.0, 81.5])
        self.assertEqual(r, [False, False, False, True, False, True])
        self.assertEqual(calls, [(.5, .5), (.5, .5)])
        self.assertEqual(self.b.stuck_taps, 2)

    def test_progress_resets_timer(self):
        calls = []
        self.app.stream.tap = lambda x, y, hold=.06: (calls.append(1), done())[1]
        self.b._watchdog('unknown', now=0.0)
        self.b._watchdog('menu', now=30.0)                  # Bildschirm gewechselt
        self.assertFalse(self.b._watchdog('menu', now=60.0))
        self.b.matches += 1                                  # neue Runde
        self.assertFalse(self.b._watchdog('menu', now=90.0))
        self.assertTrue(self.b._watchdog('menu', now=131.0))
        self.assertEqual(len(calls), 1)

    def test_busy_navigation_counts_as_progress(self):
        self.app.navigator.lock.acquire()
        self.assertEqual(self.feed('unknown', [0.0, 50.0, 500.0]), [False, False, False])
        self.app.navigator.lock.release()

    def test_waiting_screens_get_more_time(self):
        calls = []
        self.app.stream.tap = lambda x, y, hold=.06: (calls.append(1), done())[1]
        self.assertEqual(self.feed('searching', [0.0, 60.0, 100.0, 121.0]), [False, False, False, True])

    def test_fighting_never_counts_as_stuck(self):
        self.app.tracks = tracks(ME)
        self.assertEqual(self.feed('battle', [0.0, 100.0, 1000.0]), [False, False, False])

    def test_touch_reset_after_repeated_failures(self):
        self.app.stream.tap = lambda x, y, hold=.06: done()
        self.feed('unknown', [0.0, 41.0, 82.0, 123.0])
        self.assertEqual(self.app.navigator.resets, 1)       # erst beim 3. erfolglosen Tipp


class UnknownEscape(unittest.TestCase):
    def setUp(self):
        import threading
        self.calls = []
        self.app = FakeApp()
        def go_lobby(s_):
            return True
        self.app.navigator = type('Nav', (), dict(lock=threading.Lock(), go_lobby=go_lobby, run=lambda s_, fn, *a: self.calls.append(fn.__name__)))()
        self.b = bot.BotRunner(self.app)

    def test_goes_back_after_ten_seconds_of_unknown_screen(self):
        out = [self.b._unknown_escape('unknown', now=t) for t in (0, 5, 9.9, 10.5, 15, 21)]
        self.assertEqual(out, [False, False, False, True, False, True])
        self.assertEqual(self.calls, ['go_lobby', 'go_lobby'])

    def test_known_screen_resets(self):
        self.b._unknown_escape('unknown', now=0)
        self.b._unknown_escape('lobby', now=8)
        self.assertFalse(self.b._unknown_escape('unknown', now=12))
        self.assertEqual(self.calls, [])


if __name__ == '__main__':
    unittest.main()

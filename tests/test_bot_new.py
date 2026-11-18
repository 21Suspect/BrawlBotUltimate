import contextlib
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2

from tests.helpers import at, ball_at, fig, tracks
from tests.test_bot_play import FakeApp
from tests.test_controls import FakeStream, wait_for
import abilities
import bot
import controls
import motion
import recorder

ME = fig(.5, .8)
FIX = Path(__file__).resolve().parent / 'fixtures'


class FakeMotion:
    def __init__(self):
        self.total = [0.0, 0.0]
        self.n_ok = self.n_total = 0

    def step(self, dx=0.0, dy=0.0, ok=True):
        self.total[0] += dx
        self.total[1] += dy
        self.n_total += 1
        self.n_ok += 1 if ok else 0


def make_bot(**cfg):
    app = FakeApp()
    app.motion = FakeMotion()
    app.last_small = None
    b = bot.BotRunner(app)
    b.last['hyper'] = 1e9                                       # Hypercharge-Zeitabstand hier nicht Thema
    b.cfg = dict(brawler='Bull', autoaim=True, **cfg)
    b.rec = recorder.Recorder(tempfile.mkdtemp())
    return b, app


def decision(why='ball holen', **kw):
    d = dict(why=why, move=(0.0, -1.0), shoot=None, carry=False, passing=False, near_d=99.0, ability=False, hurt=False)
    d.update(kw)
    return d


class InputHealth(unittest.TestCase):
    def test_reset_after_failure_streak_and_stop_after_three(self):
        b, app = make_bot()
        calls = []
        app.stream.reset_hid = lambda: (calls.append(1), __import__('concurrent.futures', fromlist=['Future']).Future())[1]
        app.stream.reset_hid = lambda: (calls.append(1), None)[1]
        b.on = True
        ctl = b.ctl
        ctl.fail_streak = bot.INPUT_FAIL_LIMIT
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(b._input_health(10.0))
            self.assertEqual(ctl.fail_streak, 0)
            self.assertTrue(b.on)
            ctl.fail_streak = 99
            b._input_health(30.0)
            self.assertTrue(b.on)
            ctl.fail_streak = 99
            b._input_health(50.0)                              # dritter Neuaufbau innerhalb von 120 s -> Bot hält an
        self.assertFalse(b.on)
        self.assertIn('Eingabe', b.status)
        self.assertEqual(len(calls), 3)

    def test_no_action_below_limit_and_old_recoveries_expire(self):
        b, app = make_bot()
        app.stream.reset_hid = lambda: None
        b.on = True
        b.ctl.fail_streak = bot.INPUT_FAIL_LIMIT - 1
        self.assertFalse(b._input_health(1.0))
        with contextlib.redirect_stdout(io.StringIO()):
            for t in (0.0, 200.0, 400.0):                      # weit auseinander: zählt nicht als wiederholt
                b.ctl.fail_streak = 99
                b._input_health(t)
        self.assertTrue(b.on)

    def test_controls_count_failures_and_success_resets(self):
        s = FakeStream()
        c = controls.LiveControls(s)
        c._fail()
        c._fail()
        self.assertEqual((c.fail_streak, c.fail_total), (2, 2))
        c._ok()
        self.assertEqual(c.fail_streak, 0)
        s.touches = lambda f: None                             # nicht mit dem iPhone verbunden
        c.move_nb(1, 0)                                         # sendet Mitte + Ausschlag: zwei Fehlschläge
        self.assertEqual(c.fail_streak, 2)

    def test_lane_errors_count(self):
        c = controls.LiveControls(FakeStream())
        with contextlib.redirect_stdout(io.StringIO()):
            c._aim.submit(lambda: 1 / 0)
            self.assertTrue(wait_for(lambda: c.fail_streak == 1))
        c._aim.submit(lambda: None)
        self.assertTrue(wait_for(lambda: c.fail_streak == 0))


class StuckDetection(unittest.TestCase):
    def run_ticks(self, b, app, seconds, per_sec=8, dx=0.0, me=ME, mv=(0.0, -1.0)):
        t0 = getattr(self, 't', 100.0)
        n = int(seconds * per_sec)
        res = []
        for i in range(n):
            t = t0 + i / per_sec
            app.motion.step(dx, 0.0)
            res.append(b._check_stuck(t, tracks(me), mv, decision()))
        self.t = t0 + seconds
        return res

    def test_commanded_but_not_moving_triggers_escape(self):
        b, app = make_bot()
        with contextlib.redirect_stdout(io.StringIO()):
            res = self.run_ticks(b, app, 4.0)
        self.assertTrue(any(res))
        self.assertEqual(b.game['stuck'], 1)
        self.assertGreater(b.strat.escape_until, 0)

    def test_moving_world_no_trigger(self):
        """Kamera folgt dem Spieler: Figur bleibt auf dem Bild, der Hintergrund wandert (-dx) -> Weltbewegung."""
        b, app = make_bot()
        res = self.run_ticks(b, app, 5.0, dx=-20.0)           # ~160 px/s = 4,5 Kacheln/s
        self.assertFalse(any(res))

    def test_no_command_no_trigger(self):
        b, app = make_bot()
        t0 = 100.0
        for i in range(60):
            app.motion.step()
            self.assertFalse(b._check_stuck(t0 + i / 8, tracks(ME), None, decision()))

    def test_dithering_directions_are_not_stuck(self):
        """Befehl wechselt ständig die Richtung (Aktionen im Tauziehen): Weltposition ändert sich kaum, ist aber kein Hindernis."""
        b, app = make_bot()
        t0 = 100.0
        for i in range(60):
            app.motion.step()
            mv = (0.0, -1.0) if i % 2 == 0 else (0.0, 1.0)
            self.assertFalse(b._check_stuck(t0 + i / 8, tracks(ME), mv, decision()))
        self.assertEqual(b.game['stuck'], 0)

    def test_unreliable_background_measurement_is_ignored(self):
        b, app = make_bot()
        t0 = 100.0
        for i in range(40):
            app.motion.step(0, 0, ok=False)                    # Messung unsicher (z. B. viel Bewegung im Bild)
            self.assertFalse(b._check_stuck(t0 + i / 8, tracks(ME), (0.0, -1.0), decision()))

    def test_screen_movement_counts_when_camera_is_clamped(self):
        """An der Kartengrenze steht die Kamera: Figur wandert auf dem Bild, Hintergrund nicht."""
        b, app = make_bot()
        t0 = 100.0
        res = []
        for i in range(40):
            app.motion.step()
            me = fig(.3 + .02 * i, .8)
            res.append(b._check_stuck(t0 + i / 8, tracks(me), (1.0, 0.0), decision()))
        self.assertFalse(any(res))

    def test_escape_decision_in_progress_resets_tracking(self):
        b, app = make_bot()
        app.motion.step()
        self.assertFalse(b._check_stuck(1.0, tracks(ME), (0.0, -1.0), decision('befreien')))
        self.assertEqual(len(b._wp), 0)


class FalseBattle(unittest.TestCase):
    """Menü-/Belohnungsbild als Kampf erkannt: Figur steht ewig still, Bot hängt -> Erkennung zurücksetzen."""

    def setup_bot(self):
        b, app = make_bot()
        app.tracker = types.SimpleNamespace(reset=mock.Mock())
        taps = []
        app.stream.tap = lambda x, y, hold=.06: (taps.append((x, y)), __import__('concurrent.futures', fromlist=['Future']).Future())[1]
        fut = __import__('concurrent.futures', fromlist=['Future']).Future()
        fut.set_result(None)
        app.stream.tap = lambda x, y, hold=.06: (taps.append((x, y)), fut)[1]
        app.navigator = types.SimpleNamespace(lock=__import__('threading').Lock(), run=mock.Mock(), leave_result=lambda: None, go_lobby=lambda: None)
        return b, app, taps

    def feed(self, b, seconds, me, stuck_events=3, hz=8):
        out = []
        for i in range(int(seconds * hz)):
            t = 100.0 + i / hz
            if i == 0:
                b._stuck_times = [t - 5 + k for k in range(stuck_events)]
            out.append(b._false_battle(t, tracks(me)))
        return out

    def test_static_figure_with_repeated_stuck_events_resets_detection(self):
        b, app, taps = self.setup_bot()
        with contextlib.redirect_stdout(io.StringIO()):
            res = self.feed(b, 22, fig(.17, .88))
        self.assertTrue(any(res))
        app.tracker.reset.assert_called_once()
        self.assertEqual(taps, [(.5, .5)])
        self.assertEqual(b.false_battles, 1)
        self.assertGreater(b._fb_until, 100.0)

    def test_moving_figure_no_trigger(self):
        b, app, taps = self.setup_bot()
        res = []
        for i in range(8 * 22):
            t = 100.0 + i / 8
            if i == 0:
                b._stuck_times = [t - 3, t - 2, t - 1]
            res.append(b._false_battle(t, tracks(fig(.3 + .005 * (i % 40), .5))))
        self.assertFalse(any(res))

    def test_static_without_stuck_events_no_trigger(self):
        b, app, taps = self.setup_bot()
        self.assertFalse(any(self.feed(b, 22, fig(.5, .5), stuck_events=0)))
        app.tracker.reset.assert_not_called()

    def test_play_ignores_tracks_during_cooldown(self):
        b, app, taps = self.setup_bot()
        app.tracks = tracks(ME, ball=ball_at(ME, 0, -5))
        b._fb_until = 1e12
        with contextlib.redirect_stdout(io.StringIO()):
            b._play()
        self.assertEqual(app.stream.log, [])                           # keine Steuerung


class Abilities(unittest.TestCase):
    def img(self, name):
        return cv2.imread(str(FIX / name))

    def pressed(self, app):
        return [e for e in app.stream.log if set(e) == {controls.F_BTN} and e[controls.F_BTN] is not None]

    def test_super_only_when_ready(self):
        b, app = make_bot()
        app.last_small = self.img('super_charging.jpg')
        d = decision(ability=True)
        self.assertEqual(b._use_abilities(100.0, d), [])
        app.last_small = self.img('ready_super_orange.jpg')
        self.assertEqual(b._use_abilities(101.0, d), ['super'])
        self.assertTrue(wait_for(lambda: self.pressed(app)))
        self.assertEqual(b.game['presses']['super'], 1)

    def test_no_repeat_within_short_gap(self):
        b, app = make_bot()
        app.last_small = self.img('ready_super_orange.jpg')
        d = decision(ability=True)
        self.assertEqual(b._use_abilities(100.0, d), ['super'])
        wait_for(lambda: not b.ctl._btn.busy)
        self.assertEqual(b._use_abilities(100.5, d), [])
        self.assertEqual(b._use_abilities(102.0, d), ['super'])

    def test_gadget_used_when_super_not_ready_and_gadget_green(self):
        b, app = make_bot()
        app.last_small = self.img('flipper_battle.jpg')
        self.assertEqual(b._use_abilities(100.0, decision(ability=True)), ['gadget'])

    def test_nothing_without_ability_flag(self):
        b, app = make_bot()
        app.last_small = self.img('ready_super_orange.jpg')
        self.assertEqual(b._use_abilities(100.0, decision(ability=False)), [])

    def test_without_image_falls_back_to_timers(self):
        b, app = make_bot()
        app.last_small = None
        self.assertEqual(b._use_abilities(100.0, decision(ability=True)), ['super'])


class Passes(unittest.TestCase):
    def test_pass_counted_ok_when_ball_reaches_teammate(self):
        b, app = make_bot()
        d = decision(passing=True, pass_to=(.6, .5))
        b._track_pass(100.0, tracks(ME, ball=ball_at(ME, 0, -1)), d, True)
        self.assertEqual(b.game['passes']['tried'], 1)
        mate = at(ME, 3, -5)
        b._track_pass(101.0, tracks(ME, mates=[mate], ball=dict(x=mate['x'], y=mate['y'], r=.02)), decision(), False)
        self.assertEqual(b.game['passes']['ok'], 1)
        self.assertIsNone(b._pass)

    def test_pass_lost_when_ball_returns_or_times_out(self):
        b, app = make_bot()
        b._track_pass(100.0, tracks(ME, ball=ball_at(ME, 0, -1)), decision(passing=True, pass_to=(.6, .5)), True)
        b._track_pass(101.0, tracks(ME, ball=ball_at(ME, 0, -.5)), decision(), False)       # Ball wieder bei mir
        self.assertEqual(b.game['passes']['lost'], 1)
        b._track_pass(110.0, tracks(ME, ball=ball_at(ME, 0, -1)), decision(passing=True, pass_to=(.6, .5)), True)
        b._track_pass(114.0, tracks(ME, ball=ball_at(ME, 8, -9)), decision(), False)       # nach 4 s nirgends angekommen
        self.assertEqual(b.game['passes']['lost'], 2)

    def test_no_pass_no_count(self):
        b, app = make_bot()
        b._track_pass(100.0, tracks(ME, ball=ball_at(ME, 0, -1)), decision(), True)
        self.assertEqual(b.game['passes'], dict(tried=0, ok=0, lost=0))


class GameSummary(unittest.TestCase):
    def test_effective_cfg_uses_active_brawler_in_lowest_mode(self):
        b, app = make_bot(lowest=True)
        b.active_brawler = 'Kaze'
        self.assertEqual(b.effective_cfg()['brawler'], 'Kaze')
        b.cfg['lowest'] = False
        self.assertEqual(b.effective_cfg()['brawler'], 'Bull')

    def test_new_game_gets_id_and_files_and_sidecar(self):
        b, app = make_bot()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(recorder, 'REPLAYS', Path(tmp)):
            b.rec = recorder.Recorder(tmp)
            app.tracks = tracks(ME, ball=ball_at(ME, 0, -5))
            b._play()
            self.assertNotEqual(b.game['id'], '-')
            self.assertEqual(len(b.game['files']), 1)
            info = b.finish_game('SIEG!')
            self.assertEqual(info['result'], 'SIEG!')
            side = json.loads((Path(tmp) / f"{info['id']}.json").read_text())
            self.assertEqual(side['result'], 'SIEG!')
            self.assertEqual(len(side['replays']), 1)
            self.assertTrue(side['replays'][0].endswith('.jsonl.gz'))
            meta, rows = recorder.load(Path(tmp) / side['replays'][0])
            self.assertEqual(meta['game_id'], info['id'])
            self.assertEqual(len(rows), 1)

    def test_death_counted_only_with_respawn_overlay(self):
        b, app = make_bot()
        overlay = [False]
        app.navigator = types.SimpleNamespace(lock=__import__('threading').Lock(),
                                              texts=lambda: [('Zurück in:', .4, .3, .2, .05)] if overlay[0] else [('Bot 3', .1, .1, .1, .05)])
        clock = [100.0]
        with mock.patch.object(bot.time, 'monotonic', lambda: clock[0]), contextlib.redirect_stdout(io.StringIO()):
            app.tracks = tracks(ME, ball=ball_at(ME, 0, -5))
            b._play()
            app.tracks = tracks(None)                                  # Figur nicht erkannt, aber kein Respawn-Hinweis: kein Tod
            for _ in range(8):
                clock[0] += 1.0
                b._play()
            self.assertEqual(b.game['deaths'], 0)
            overlay[0] = True                                          # jetzt 'Zurück in: 5'
            for _ in range(6):
                clock[0] += 1.0
                b._play()
            self.assertEqual(b.game['deaths'], 1)                      # nur einmal je Leben
            app.tracks = tracks(ME, ball=ball_at(ME, 0, -5))           # wieder da
            clock[0] += 1.0
            b._play()
            app.tracks = tracks(None)
            for _ in range(4):
                clock[0] += 1.0
                b._play()
        self.assertEqual(b.game['deaths'], 2)                          # zweites Leben, Hinweis noch sichtbar

    def test_score_read_and_used_as_lead(self):
        b, app = make_bot()
        app.last_small = cv2.imread(str(FIX / 'score_1_0.jpg'))
        b._update_score(100.0)
        self.assertEqual(b.score, (1, 0))
        self.assertEqual(b._lead(), 1)
        self.assertEqual(b.game['score'], [1, 0])
        b.score = (None, 0)
        self.assertIsNone(b._lead())

    def test_play_prints_at_most_every_five_seconds(self):
        b, app = make_bot()
        app.tracks = tracks(ME, ball=ball_at(ME, 0, -5))
        clock = [100.0]
        buf = io.StringIO()
        with mock.patch.object(bot.time, 'monotonic', lambda: clock[0]), contextlib.redirect_stdout(buf):
            for i in range(120):
                clock[0] += .1
                b._play()
        n = buf.getvalue().count('play hp=')
        self.assertTrue(2 <= n <= 3, n)                         # 12 s -> 2-3 Zeilen (früher 12)

    def test_recording_contains_new_fields(self):
        b, app = make_bot()
        app.tracks = tracks(ME, enemies=[dict(at(ME, 0, -3), stale=True)], ball=ball_at(ME, 0, -5))
        with tempfile.TemporaryDirectory() as tmp:
            b.rec = recorder.Recorder(tmp)
            b._play()
            path = b.rec.close()
            meta, rows = recorder.load(path)
        self.assertIn('score', rows[0])
        self.assertTrue(rows[0]['tr']['enemies'][0].get('stale'))
        self.assertIn('blocked', rows[0]['d'])


if __name__ == '__main__':
    unittest.main()

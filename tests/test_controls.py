import contextlib
import io
import threading
import time
import unittest
from concurrent.futures import Future

from tests.helpers import ROOT  # noqa: F401
import controls


class FakeStream:
    """Wie IPhoneStream.touches: gibt ein Future zurück; auto=False lässt es offen (hängendes iPhone)."""

    def __init__(self, auto=True):
        self.auto, self.log, self._down = auto, [], {}
        self.pending = []

    def touches(self, fingers):
        self.log.append(dict(fingers))
        for i, p in fingers.items():
            if p is None:
                self._down.pop(i, None)
            else:
                self._down[i] = p
        f = Future()
        if self.auto:
            f.set_result(None)
        else:
            self.pending.append(f)
        return f

    def release_all(self):
        return self.touches({i: None for i in range(5)})


def wait_for(cond, t=2.0):
    end = time.monotonic() + t
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(.005)
    return False


class Live(unittest.TestCase):
    def test_move_is_nonblocking_even_if_phone_hangs(self):
        s = FakeStream(auto=False)
        c = controls.LiveControls(s)
        t = time.perf_counter()
        for _ in range(20):
            c.move_nb(1, 0)
        c.stop_nb()
        self.assertLess(time.perf_counter() - t, .2)

    def test_move_sequence_center_then_offsets_then_release(self):
        s = FakeStream()
        c = controls.LiveControls(s)
        c.move_nb(1, 0)
        c.move_nb(0, 1)
        c.stop_nb()
        c.stop_nb()                                            # zweites stop: nichts mehr zu tun
        self.assertEqual(s.log[0], {controls.F_MOVE: controls.MOVE_CENTER})
        self.assertEqual(len(s.log), 4)
        self.assertEqual(s.log[-1], {controls.F_MOVE: None})

    def test_shot_runs_in_lane_and_busy_lane_drops(self):
        s = FakeStream()
        c = controls.LiveControls(s)
        gate = threading.Event()
        orig = c.autoaim_shot
        c.autoaim_shot = lambda hold=.06: (gate.wait(2), orig(hold))
        t = time.perf_counter()
        self.assertTrue(c.autoaim_shot_nb())
        self.assertLess(time.perf_counter() - t, .05)          # kehrt sofort zurück
        self.assertFalse(c.autoaim_shot_nb())                  # Spur belegt -> verworfen
        gate.set()
        self.assertTrue(wait_for(lambda: s.log and s.log[-1] == {controls.F_AIM: None}))
        self.assertTrue(wait_for(lambda: c.autoaim_shot_nb()))

    def test_button_and_aim_lanes_are_independent(self):
        s = FakeStream()
        c = controls.LiveControls(s)
        self.assertTrue(c.shoot_nb(1, 0, hold=.2))
        self.assertTrue(c.press_nb('super'))                   # darf nicht auf den Schuss warten
        self.assertTrue(wait_for(lambda: {controls.F_BTN: controls.BUTTONS['super']} in s.log))

    def test_lane_survives_errors(self):
        c = controls.LiveControls(FakeStream())
        calls = []

        def boom():
            calls.append(1)
            raise RuntimeError('x')
        with contextlib.redirect_stdout(io.StringIO()):          # Traceback der Spur nicht in die Testausgabe
            self.assertTrue(c._aim.submit(boom))
            self.assertTrue(wait_for(lambda: not c._aim.busy))
        self.assertTrue(c._aim.submit(lambda: calls.append(2)))
        self.assertTrue(wait_for(lambda: calls == [1, 2]))


if __name__ == '__main__':
    unittest.main()

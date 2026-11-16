import io
import contextlib
import tempfile
import unittest
from pathlib import Path

from tests.helpers import ROOT, at, ball_at, fig, tracks
import recorder
import strategy

import sys
sys.path.insert(0, str(ROOT / 'tools'))
import replay                                                      # noqa: E402

ME = fig(.5, .8)
WALL = dict(walls=[[(.40, .52), (.60, .52), (.60, .66), (.40, .66)]], drums=[])


def make_recording(folder, n=40):
    rec = recorder.Recorder(folder)
    rec.start(dict(brawler='Bull', autoaim=True), now=0.0)
    st = strategy.Strategy()
    for i in range(n):
        tr = tracks(ME, enemies=[at(ME, 3, -4)], ball=ball_at(ME, 0, -5))
        now = i * .1
        d = st.decide(tr, WALL, dict(brawler='Bull'), now, 70.0)
        rec.add(now, tr, WALL, d, 70.0)
    return rec, rec.close()


class RecorderTest(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec, path = make_recording(tmp)
            self.assertTrue(str(path).endswith('.jsonl.gz'))
            self.assertEqual([p.name for p in Path(tmp).iterdir()], [path.name])       # unkomprimiertes Original entfernt
            meta, rows = recorder.load(path)
            self.assertEqual(meta['brawler'], 'Bull')
            self.assertEqual(len(rows), 40)
            self.assertIsNotNone(rows[0]['terrain'])
            self.assertIsNotNone(rows[39]['terrain'])                                    # Gelände wird weitergereicht
            self.assertEqual(rows[5]['tr']['me'], recorder.pack_tracks(tracks(ME))['me'])

    def test_terrain_written_rarely(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = recorder.Recorder(tmp)
            rec.start(now=0.0)
            for i in range(30):
                rec.add(i * .1, tracks(ME), WALL, None)
            rec.close()
            raw = [r for r in recorder.load(rec.path)[1]]
            self.assertEqual(len(raw), 30)

    def test_inactive_add_is_noop(self):
        recorder.Recorder(tempfile.gettempdir()).add(0, tracks(ME), None, None)


class ReplayTest(unittest.TestCase):
    def test_replay_reproduces_recorded_decisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, path = make_recording(tmp)
            meta, rows = recorder.load(path)
            new = replay.run(rows, dict(brawler='Bull'))
            same = sum(r['d']['why'] == d['why'] for r, d in zip(rows, new))
            self.assertEqual(same, len(rows))                                            # gleiche Taktik -> gleiche Entscheidungen

    def test_cli_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, path = make_recording(tmp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                s = replay.main([str(path)])
            self.assertEqual(s['same_action'], 1.0)
            self.assertIn('Takte', buf.getvalue())

    def test_replay_with_other_attack_direction_differs(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, path = make_recording(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                s = replay.main([str(path), '--attack', '0,1'])
            self.assertIsNotNone(s['toward_goal'])


if __name__ == '__main__':
    unittest.main()

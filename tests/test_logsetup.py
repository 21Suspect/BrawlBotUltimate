import logging
import re
import tempfile
import unittest
from pathlib import Path

from tests.helpers import ROOT  # noqa: F401
import logsetup


class LogSetup(unittest.TestCase):
    def tearDown(self):
        lg = logging.getLogger('brawlbot')
        for h in list(lg.handlers):
            lg.removeHandler(h)
            h.close()

    def test_lines_get_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'app.log'
            lg = logsetup.install(p, stream=False)
            w = logsetup._Stream(lg, logging.INFO)
            w.write('Hallo\nzweite Zeile\nhalbe ')
            w.write('Zeile\n\n')
            text = p.read_text().splitlines()
            self.assertEqual(len(text), 3)
            for line in text:
                self.assertRegex(line, r'^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d ')
            self.assertTrue(text[2].endswith('halbe Zeile'))

    def test_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'app.log'
            lg = logsetup.install(p, max_bytes=2000, backups=2, stream=False)
            for i in range(200):
                lg.info('Zeile %d %s', i, 'x' * 40)
            names = sorted(x.name for x in Path(tmp).iterdir())
            self.assertIn('app.log.1', names)
            self.assertLessEqual(len(names), 3)                      # app.log + 2 Sicherungen
            self.assertLess(p.stat().st_size, 2600)

    def test_stream_api(self):
        w = logsetup._Stream(logging.getLogger('x'), logging.INFO)
        self.assertFalse(w.isatty())
        self.assertEqual(w.write(''), 0)
        w.flush()


if __name__ == '__main__':
    unittest.main()

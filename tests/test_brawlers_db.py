import unittest

from tests.helpers import ROOT  # noqa: F401
import brawlers
import ranges


class Db(unittest.TestCase):
    def test_all_entries_valid(self):
        keys = brawlers.all_keys()
        self.assertGreaterEqual(len(keys), 100)
        for k in keys:
            e = brawlers.get(k)
            self.assertEqual(k, k.lower())
            self.assertIsInstance(e['range'], (int, float))
            self.assertGreater(e['range'], 1)
            self.assertIsInstance(e['over_walls'], bool)
            self.assertIn(e['sources'].get('range'), ('list', 'game', 'web'))
            self.assertIn(e['sources'].get('over_walls'), ('guess', 'game'))
            self.assertEqual(e['name'].lower(), k)

    def test_lookup_is_case_insensitive_and_has_defaults(self):
        self.assertEqual(brawlers.get(' BULL ')['range'], 5.33)
        e = brawlers.get('Fantasiegestalt')
        self.assertFalse(e['known'])
        self.assertEqual(e['range'], brawlers.DEFAULT_RANGE)
        self.assertFalse(e['over_walls'])
        self.assertEqual(brawlers.get(None)['range'], brawlers.DEFAULT_RANGE)

    def test_known_values(self):
        self.assertTrue(brawlers.shoots_over_walls('Tick'))
        self.assertTrue(brawlers.shoots_over_walls('barley'))
        self.assertFalse(brawlers.shoots_over_walls('Bull'))
        self.assertEqual(brawlers.attack_range('el primo'), 3)

    def test_ranges_wrapper_matches(self):
        for k in brawlers.all_keys():
            self.assertEqual(ranges.RANGES[k], brawlers.attack_range(k))
        self.assertEqual(ranges.brawler_names(), brawlers.names())
        self.assertEqual(ranges.attack_range('nope'), ranges.DEFAULT)

    def test_measured_fields_are_plausible_when_present(self):
        for k in brawlers.all_keys():
            e = brawlers.get(k)
            if e['hp'] is not None:
                self.assertTrue(500 < e['hp'] < 20000, (k, e['hp']))
            if e['damage'] is not None:
                self.assertTrue(10 < e['damage'] < 20000, (k, e['damage']))


if __name__ == '__main__':
    unittest.main()

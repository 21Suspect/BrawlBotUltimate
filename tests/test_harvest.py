import json
import sys
import unittest
from pathlib import Path

from tests.helpers import ROOT
import brawlers
import navigator

sys.path.insert(0, str(ROOT / 'tools'))
import harvest_brawlers as hv                                       # noqa: E402

FIX = Path(__file__).resolve().parent / 'fixtures'


def fx(n):
    return [tuple(t) for t in json.loads((FIX / f'ocr_{n}.json').read_text())]


class Clean(unittest.TestCase):
    def test_class(self):
        for raw, want in (('otank', 'Tank'), ('tdamagedealer', 'Damage Dealer'), ('oschütze', 'Schütze'), ('hunterstützer', 'Unterstützer'),
                          ('martillerie', 'Artillerie'), ('kontrolle', 'Kontrolle'), ('assassine', 'Assassine')):
            self.assertEqual(brawlers.clean_class(raw), want, raw)
        self.assertIsNone(brawlers.clean_class('xyz'))
        self.assertIsNone(brawlers.clean_class(None))

    def test_rarity(self):
        for raw, want in (('aythisch', 'mythisch'), ('mvthisch', 'mythisch'), ('legendar', 'legendär'), ('ealsch', 'episch'),
                          ('superselten', 'superselten'), ('ersterbrawler', 'starter'), ('ultra', 'ultra')):
            self.assertEqual(brawlers.clean_rarity(raw), want, raw)
        self.assertIsNone(brawlers.clean_rarity('sc'))

    def test_find_fuzzy(self):
        self.assertEqual(brawlers.find('SIRTUS', .75), 'sirius')
        self.assertEqual(brawlers.find('CORDELTUS', .75), 'cordelius')
        self.assertEqual(brawlers.find('L PRIMO', .75), 'el primo')
        self.assertIsNone(brawlers.find('Fantasiegestalt', .75))


class Parse(unittest.TestCase):
    def test_bibi_page(self):
        st = navigator.parse_detail_stats(fx('detail_bibi'))
        self.assertEqual((st['hp'], st['damage'], st['super'], st['class']), (10000, 2800, 'KAUGUMMIBALL', 'tank'))

    def test_fuzzy_label(self):
        t = [(('ANGRIEF' if x[0] == 'ANGRIFF' else x[0]),) + tuple(x[1:]) for x in fx('detail_bibi')]
        self.assertEqual(navigator.parse_detail_stats(t)['damage'], 2800)

    def test_visible_cards(self):
        names = [c[0] for c in navigator.visible_cards(fx('sorted_lowest'))]
        self.assertEqual(names[0], 'BOLT')
        self.assertIn('MEEPLE', names)
        self.assertNotIn('NEU', names)
        self.assertEqual(len(names), 12)


class Data(unittest.TestCase):
    """Die im Spiel gelesenen Werte in src/brawlers.json (Stand der Auslese)."""

    def test_in_game_brawlers_have_stats(self):
        brawlers.reload()
        locked = {'cosmo', 'najia', 'nori', 'starr nova', 'vince', 'wendy'}          # gesperrt: Spiel zeigt nur Stufe 1
        for k in brawlers.all_keys():
            e = brawlers.get(k)
            if e.get('in_game') is False or k in locked:
                continue
            self.assertTrue(e['hp'] and e['damage'], k)
            self.assertIn(e.get('class'), brawlers.CLASSES, k)
            self.assertIn(e.get('rarity'), brawlers.RARITIES, k)

    def test_spot_checks(self):
        self.assertEqual((brawlers.get('Sirius')['hp'], brawlers.get('Sirius')['damage']), (6800, 2400))
        self.assertEqual((brawlers.get('Mr. P')['hp'], brawlers.get('Mr. P')['damage']), (7400, 1520))
        self.assertEqual(brawlers.get('Bibi')['damage'], 2800)
        self.assertEqual(brawlers.get('Bolt')['class'], 'Tank')

    def test_unavailable_names_not_offered(self):
        self.assertNotIn('Rey', brawlers.names())
        self.assertIn('Rey', brawlers.names(include_unavailable=True))


class Merge(unittest.TestCase):
    def db(self):
        return json.loads(json.dumps(brawlers.reload() and {k: brawlers.get(k) for k in brawlers.all_keys()}))

    def test_merge_sets_fields_and_sources(self):
        db = self.db()
        rec = dict(name='SIRIUS', title='SIRIUS', hp=6800, damage=2400, attack_text='2x 1200', super='SCHATTENBESCHWÖRUNG', power=11,
                   **{'class': 'kontrolle', 'rarity': 'ultra'})
        upd, new, bad = hv.merge([rec], db)
        self.assertEqual((upd, new, bad), (['sirius'], [], []))
        e = db['sirius']
        self.assertEqual((e['hp'], e['damage'], e['power'], e['class'], e['rarity']), (6800, 2400, 11, 'Kontrolle', 'ultra'))
        self.assertEqual(e['sources']['hp'], 'game')
        self.assertEqual(e['super'], 'Schattenbeschwörung')

    def test_locked_brawler_keeps_no_level1_numbers(self):
        db = self.db()
        rec = dict(name='NAJIA', title='NAJIA', hp=3400, damage=300, attack_text='300', super='X', locked=True, **{'class': 'damagedealer', 'rarity': 'mythisch'})
        hv.merge([rec], db)
        self.assertIsNone(db['najia'].get('hp'))
        self.assertEqual(db['najia']['class'], 'Damage Dealer')

    def test_implausible_or_failed_records_rejected(self):
        db = self.db()
        upd, new, bad = hv.merge([dict(name='BOLT', error='x'), dict(name='BOLT', hp=12, damage=5), dict(name='BOLT', hp=10000, damage=2960)], db)
        self.assertEqual(len(bad), 2)
        self.assertEqual(upd, ['bolt'])

    def test_unknown_brawler_is_added_with_guess_defaults(self):
        db = self.db()
        upd, new, bad = hv.merge([dict(name='NEULING', title='NEULING', hp=7000, damage=1500, power=11)], db)
        self.assertEqual(new, ['neuling'])
        self.assertEqual(db['neuling']['sources']['range'], 'guess')


if __name__ == '__main__':
    unittest.main()

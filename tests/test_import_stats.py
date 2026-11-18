import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.helpers import ROOT
import brawlers

sys.path.insert(0, str(ROOT / 'tools'))
import import_brawl_stats as ib                                     # noqa: E402

LIST_HTML = ('<html><body><ul><li><a title="Shelly" class="g" href="/brawlers/shelly"><img/></a></li>'
             '<li><a title="Mr. P" class="g" href="/brawlers/mr._p"><img/></a></li>'
             '<li><a title="Larry &amp; Lawrie" class="g" href="/brawlers/larry_and_lawrie"><img/></a></li></ul></body></html>')


def brawler_html(name, hp, atk, rng, rel, spd, attack='Boom.', sup='Bang.'):
    return (f'<html><body><p>Intro</p><h2>{name} Abilities &amp; Stats</h2><div><span>Health</span><span>{hp}</span><i>D</i>'
            f'<span>Attack</span><span>{atk}</span><i>F</i><span>Attack Range</span><span>{rng} tiles</span><i>B</i>'
            f'<span>Reload Speed</span><span>{rel} s</span><i>C</i><span>Movement Speed</span><span>{spd}</span><i>A</i></div>'
            f'<p>Base stats at power 1</p><h3>Attack</h3><h4>Buckshot</h4><p>{attack}</p><h3>Super</h3><h4>Super Shell</h4><p>{sup}</p></body></html>')


class Parse(unittest.TestCase):
    def test_slugs(self):
        s = ib.slugs_from(LIST_HTML)
        self.assertEqual(s, {'Shelly': 'shelly', 'Mr. P': 'mr._p', 'Larry & Lawrie': 'larry_and_lawrie'})

    def test_brawler_page(self):
        v = ib.parse_brawler_page(brawler_html('Shelly', '3,900', 300, 7.7, 1.5, 800, 'Spread of pellets.', 'Obliterates cover.'))
        self.assertEqual((v['base_hp'], v['base_attack'], v['range'], v['reload'], v['speed_units']), (3900, 300, 7.7, 1.5, 800))
        self.assertEqual(v['attack_text'], 'Spread of pellets.')
        self.assertEqual(v['super_text'], 'Obliterates cover.')

    def test_unparseable_page_gives_empty(self):
        self.assertEqual(ib.parse_brawler_page('<html><body><p>404</p></body></html>'), {})

    def test_collect_from_folder_and_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'list.html').write_text(LIST_HTML)
            (d / 'shelly.html').write_text(brawler_html('Shelly', '3,900', 300, 7.7, 1.5, 800))
            (d / 'mr._p.html').write_text(brawler_html('Mr. P', '4,000', 1520 // 2, 7.0, 1.2, 750))
            web = ib.collect(str(d))
        self.assertEqual(set(web), {'Shelly', 'Mr. P'})                  # fehlende Seite (Larry & Lawrie) wird übersprungen
        db = {'shelly': dict(name='Shelly', range=7.67, sources={}), 'mr. p': dict(name='Mr. P', range=7, sources={})}
        upd, unknown = ib.merge(dict(web, Fantasie={'speed_units': 700}), db)
        self.assertEqual(sorted(upd), ['mr. p', 'shelly'])
        self.assertEqual(unknown, ['Fantasie'])
        e = db['shelly']
        self.assertEqual((e['speed_units'], e['speed'], e['base_hp'], e['base_attack'], e['reload']), (800, 2.67, 3900, 300, 1.5))
        self.assertEqual(e['range'], 7.67)                                # Reichweite aus der Liste bleibt
        self.assertEqual(e['range_web'], 7.7)
        self.assertEqual(e['sources']['speed'], 'web')


class StoredData(unittest.TestCase):
    """Die eingetragenen Werte in src/brawlers.json (Stand des Imports)."""

    def setUp(self):
        brawlers.reload()

    def in_game(self):
        return [k for k in brawlers.all_keys() if brawlers.get(k).get('in_game') is not False]

    def test_every_brawler_has_speed_and_base_stats(self):
        for k in self.in_game():
            e = brawlers.get(k)
            self.assertTrue(e.get('speed_units') and e.get('speed'), k)
            self.assertAlmostEqual(e['speed'], e['speed_units'] / 300, delta=.01, msg=k)
            self.assertTrue(e.get('base_hp') and e.get('base_attack'), k)
            if k not in ('lumi', 'pierce'):                                   # diese beiden haben auf der Seite keine Nachladezeit (Aufladeangriff)
                self.assertTrue(e.get('reload'), k)
            self.assertEqual(e['sources'].get('speed'), 'web')

    def test_known_values(self):
        self.assertEqual(brawlers.get('Shelly')['speed'], 2.67)
        self.assertEqual(brawlers.get('Bolt')['speed'], 1.82)
        self.assertEqual(brawlers.get('Kaze')['speed_units'], 855)

    def test_web_base_hp_matches_game_read_hp_at_power_11(self):
        """Stufe 1 -> 11 verdoppelt Leben: Internetwert x 2 == im Spiel gelesenes Leben (zwei Abweichungen: Balance-Änderungen)."""
        checked = bad = 0
        for k in self.in_game():
            e = brawlers.get(k)
            if e.get('hp') and e.get('power') == 11 and e.get('base_hp'):
                checked += 1
                bad += abs(e['base_hp'] * 2 - e['hp']) > 5
        self.assertGreater(checked, 70)
        self.assertLessEqual(bad, 4)

    def test_ranges_follow_web_where_they_differed(self):
        for k in self.in_game():
            e = brawlers.get(k)
            if e.get('range_web') is not None:
                self.assertLessEqual(abs(e['range'] - e['range_web']), ib.RANGE_TOLERANCE + 1e-9, k)
        self.assertEqual(brawlers.attack_range('Kaze'), 2.7)
        self.assertEqual(brawlers.get('Kaze')['range_list'], 6.67)
        self.assertEqual(brawlers.get('Kaze')['sources']['range'], 'web')
        self.assertEqual(brawlers.attack_range('Bull'), 5.33)             # kein Unterschied: Liste bleibt (genauere Nachkommastellen)
        self.assertEqual(brawlers.get('Bull')['sources']['range'], 'list')

    def test_apply_web_ranges_function(self):
        db = {'a': dict(range=8.0, range_web=3.0, sources={}), 'b': dict(range=7.67, range_web=7.7, sources={}), 'c': dict(range=5.0, sources={})}
        self.assertEqual(ib.apply_web_ranges(db), ['a'])
        self.assertEqual((db['a']['range'], db['a']['range_list'], db['a']['sources']['range']), (3.0, 8.0, 'web'))
        self.assertEqual(db['b']['range'], 7.67)
        self.assertEqual(ib.apply_web_ranges(db), [])                     # zweites Mal: nichts mehr zu ändern


if __name__ == '__main__':
    unittest.main()

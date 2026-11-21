"""Brawler knowledge base from the game files (src/kit.py) and how the planner uses it."""
import unittest

from tests import helpers  # noqa: F401  (search path src/)
import kit
import planner

HAVE = bool(kit.kit('colt'))


@unittest.skipUnless(HAVE, 'data/game not extracted')
class Kits(unittest.TestCase):
    def test_attack_kinds_from_the_game(self):
        self.assertEqual(kit.kit('Barley')['attack']['kind'], 'lob')
        self.assertTrue(kit.kit('Barley')['attack']['over_walls'])
        self.assertEqual(kit.kit('Shelly')['attack']['kind'], 'cone')
        self.assertEqual(kit.kit('Colt')['attack']['kind'], 'projectile')
        self.assertAlmostEqual(kit.kit('Colt')['attack']['projectile_speed'], 13.333, places=2)
        self.assertEqual(kit.kit('Mico')['attack']['kind'], 'melee')

    def test_super_kinds(self):
        self.assertEqual(kit.kit('Bull')['super']['kind'], 'dash_engage')
        self.assertFalse(kit.kit('Bull')['super']['over_walls'])                    # a charge, not a jump
        self.assertTrue(kit.kit('Piper')['super']['over_walls'])                     # jump bomb
        self.assertTrue(kit.kit('Mico')['super']['over_walls'])                      # fly jump
        self.assertEqual(kit.kit('Poco')['super']['kind'], 'heal_team')
        self.assertEqual(kit.kit('Mortis')['super']['kind'], 'damage_aimed')        # 'health' in the text is not a heal
        self.assertEqual(kit.kit('Colt')['super']['range'], 11.0)
        self.assertTrue(kit.kit('Colt')['super']['breaks_walls'])

    def test_gadget_categories(self):
        g = {x['name']: x for x in kit.kit('Colt')['gadgets']}
        self.assertEqual(g['SPEEDLOADER']['aim'], 'aimed')                          # hand profile said 'self buff': the game says aimed shots
        self.assertEqual(g['SPEEDLOADER']['cooldown_s'], 15.0)
        cats = {x['name']: x['category'] for x in kit.kit('Barley')['gadgets']}
        self.assertEqual(cats['HERBAL TONIC'], 'heal_team')
        self.assertEqual({x['name']: x['category'] for x in kit.kit('Shelly')['gadgets']}['FAST FORWARD'], 'mobility')


@unittest.skipUnless(HAVE, 'data/game not extracted')
class PlannerKit(unittest.TestCase):
    def test_profile_uses_game_numbers(self):
        p = planner.Planner()
        prof = p.profile('Colt')
        self.assertAlmostEqual(prof['attack']['projectile_speed'], 13.333, places=2)
        self.assertEqual(len(prof['gadgets']), 2)
        self.assertEqual(prof['super']['kind'], 'damage_aimed')
        self.assertEqual(p.profile('Barley')['attack']['aim'], 'lob')

    def test_equipped_gadget_pick(self):
        gs = planner.Planner().profile('Shelly')['gadgets']
        self.assertEqual(planner.Planner._equipped_gadget_from(gs, 1)['name'], 'FAST FORWARD')
        self.assertEqual(planner.Planner._equipped_gadget_from(gs, 'Clay Pigeons')['name'], 'CLAY PIGEONS')
        self.assertIsNone(planner.Planner._equipped_gadget_from(gs, None))

    def test_heal_gadget_only_when_hurt(self):
        p = planner.Planner()
        me = dict(x=.5, y=.6, rx=.03, ry=.04)
        enemy = dict(x=.5, y=.45, rx=.03, ry=.04, hp=1.0, id=1)
        tr = dict(me=me, mates=[], enemies=[enemy], ball=None, hp=.9, cam=(0.0, 0.0))
        cfg = dict(brawler='Poco', attack=(0.0, -1.0), gadget='Tuning Fork')
        d = p.decide(tr, dict(walls=[]), cfg, 10.0)
        self.assertFalse(any(u['button'] == 'gadget' for u in d['use']))
        tr['hp'] = .3
        d = planner.Planner().decide(tr, dict(walls=[]), cfg, 10.0)
        self.assertTrue(any(u['button'] == 'gadget' for u in d['use']))


if __name__ == '__main__':
    unittest.main()

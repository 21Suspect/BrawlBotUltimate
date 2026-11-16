import math
import unittest

from tests.helpers import at, ball_at, fig, strategy, tracks

ME = fig(.5, .8)
CFG = dict(brawler='bull')            # Nahkämpfer (5,33 Kacheln)
CFG_RANGED = dict(brawler='brock')    # Fernkämpfer (9 Kacheln)


def decide(tr, terrain=None, cfg=CFG, now=100.0, safety=80.0, st=None):
    st = st or strategy.Strategy()
    return st.decide(tr, terrain, cfg, now, safety)


class Attack(unittest.TestCase):
    def test_carry_runs_to_enemy_goal_on_top(self):
        d = decide(tracks(ME, ball=ball_at(ME, 0, -.6)))
        self.assertEqual(d['why'], 'ball -> tor')
        self.assertTrue(d['carry'])
        self.assertLess(d['move'][1], -.5)                     # nach oben (Bildschirm)

    def test_fetch_ball_when_alone(self):
        d = decide(tracks(ME, ball=ball_at(ME, 3, -5)))
        self.assertEqual(d['why'], 'ball holen')
        self.assertGreater(d['move'][0], 0)
        self.assertLess(d['move'][1], 0)

    def test_search_goes_up_without_targets(self):
        d = decide(tracks(ME))
        self.assertEqual(d['why'], 'suche')
        self.assertLess(d['move'][1], 0)

    def test_shoots_enemy_in_range(self):
        d = decide(tracks(ME, enemies=[at(ME, 0, -3)]))
        self.assertIsNotNone(d['shoot'])
        self.assertTrue(d['ability'])

    def test_no_shot_out_of_range(self):
        d = decide(tracks(ME, enemies=[at(ME, 0, -12)]), cfg=CFG)
        self.assertIsNone(d['shoot'])

    def test_flee_when_hurt(self):
        d = decide(tracks(ME, enemies=[at(ME, 0, -3)], hp=.2))
        self.assertEqual(d['why'], 'flucht')
        self.assertGreater(d['move'][1], 0)                    # weg vom Gegner (er steht oben)


class Defense(unittest.TestCase):
    def test_enemy_carrier_ranged_blocks_on_own_goal_side(self):
        enemy = at(ME, 4, -4)
        ball = ball_at(ME, 4, -3.7)                            # Ball klebt am Gegner, ich bin weiter weg
        d = decide(tracks(ME, enemies=[enemy], ball=ball), cfg=CFG_RANGED)
        self.assertTrue(d['why'].startswith('verteidigen'), d['why'])
        self.assertIsNotNone(d['dest'])
        self.assertGreater(d['dest'][1], -4)                   # Blockpunkt liegt unterhalb (zum eigenen Tor) des Trägers

    def test_enemy_carrier_melee_charges(self):
        enemy = at(ME, 2, -3)
        ball = ball_at(ME, 2, -2.8)
        d = decide(tracks(ME, enemies=[enemy], ball=ball), cfg=CFG)
        self.assertTrue(d['why'].startswith('verteidigen'), d['why'])
        self.assertLess(d['move'][1], 0)                       # ran an den Träger (er steht oben)

    def test_contested_ball_is_not_defense_when_i_am_closer(self):
        enemy = at(ME, 4, -4)
        ball = ball_at(ME, 1, -1)
        d = decide(tracks(ME, enemies=[enemy], ball=ball))
        self.assertFalse(d['why'].startswith('verteidigen'))


class Support(unittest.TestCase):
    def test_escort_ball_carrying_mate_ahead_of_him(self):
        mate = at(ME, 0, -6)
        ball = ball_at(ME, 0, -6.3)
        d = decide(tracks(ME, mates=[mate], ball=ball))
        self.assertEqual(d['why'], 'begleiten')
        self.assertLess(d['move'][1], 0)

    def test_no_escort_when_enemy_near_ball(self):
        mate = at(ME, 0, -6)
        ball = ball_at(ME, 0, -6.3)
        d = decide(tracks(ME, mates=[mate], enemies=[at(ME, 1, -7)], ball=ball))
        self.assertNotEqual(d['why'], 'begleiten')


class Walls(unittest.TestCase):
    WALL = dict(walls=[[(.40, .52), (.60, .52), (.60, .66), (.40, .66)]], drums=[])

    def test_straight_without_wall(self):
        d = decide(tracks(ME, ball=ball_at(ME, 0, -5)))
        self.assertAlmostEqual(d['move'][0], 0, places=2)

    def test_detours_around_wall_by_astar(self):
        tr = tracks(ME, ball=ball_at(ME, 0, -5))
        d = decide(tr, terrain=self.WALL)
        self.assertEqual(d['why'], 'ball holen')
        ang = math.degrees(math.atan2(d['move'][1], d['move'][0]))
        self.assertGreater(abs(abs(ang) - 90), 10, f'läuft in die Mauer: {d["move"]}')
        # nach ein paar Takten ist der Spieler an der Mauer vorbei und kommt zum Ball
        me, st = dict(ME), strategy.Strategy()
        for i in range(120):
            d = st.decide(tracks(me, ball=ball_at(ME, 0, -5)), self.WALL, CFG, 100 + i * .1, 80)
            mv = d['move']
            n = math.hypot(*mv) or 1
            step = .3
            me = fig(me['x'] + mv[0] / n * step * strategy.TW, me['y'] + mv[1] / n * step * strategy.TW * strategy.VY * strategy.FY)
            bx = ball_at(ME, 0, -5)
            if math.hypot((bx['x'] - me['x']) / strategy.TW, (bx['y'] - me['y']) / (strategy.TW * strategy.VY * strategy.FY)) < 1.5:
                break
            self.assertFalse(.40 < me['x'] < .60 and .52 < me['y'] < .66, f'Schritt {i}: in der Mauer bei {me}')
        else:
            self.fail('Ball nie erreicht')


class WallShots(unittest.TestCase):
    # Mauer zwischen mir (.5,.8) und einem Gegner 5 Kacheln darüber
    WALL = dict(walls=[[(.40, .56), (.60, .56), (.60, .64), (.40, .64)]], drums=[])

    def enemy(self):
        return [at(ME, 0, -5)]

    def test_no_shot_through_wall_for_projectile_brawler(self):
        d = decide(tracks(ME, enemies=self.enemy()), terrain=self.WALL, cfg=dict(brawler='brock'))
        self.assertIsNone(d['shoot'])
        self.assertTrue(d['blocked'])

    def test_thrown_attack_shoots_over_wall(self):
        d = decide(tracks(ME, enemies=self.enemy()), terrain=self.WALL, cfg=dict(brawler='tick'))
        self.assertIsNotNone(d['shoot'])

    def test_shoots_with_clear_line(self):
        d = decide(tracks(ME, enemies=self.enemy()), terrain=dict(walls=[], drums=[]), cfg=dict(brawler='brock'))
        self.assertIsNotNone(d['shoot'])
        self.assertFalse(d['blocked'])

    def test_wall_next_to_target_does_not_block(self):
        wall = dict(walls=[[(.40, .46), (.60, .46), (.60, .52), (.40, .52)]], drums=[])     # direkt am Gegner (5 Kacheln = y .51)
        d = decide(tracks(ME, enemies=self.enemy()), terrain=wall, cfg=dict(brawler='brock'))
        self.assertIsNotNone(d['shoot'])

    def test_second_enemy_with_clear_line_is_shot(self):
        side = at(ME, 5, -2.0)                                  # rechts oben, an der Mauer vorbei
        d = decide(tracks(ME, enemies=[at(ME, 0, -5), side]), terrain=self.WALL, cfg=dict(brawler='brock'))
        self.assertIsNotNone(d['shoot'])
        self.assertGreater(d['shoot'][0], 1)

    def test_seeks_line_of_sight_around_wall(self):
        d = decide(tracks(ME, enemies=self.enemy()), terrain=self.WALL, cfg=dict(brawler='brock'))
        self.assertEqual(d['why'], 'sichtlinie')
        self.assertGreater(abs(d['move'][0]), .3)               # läuft um die Mauer, nicht hinein


class Passing(unittest.TestCase):
    BALL = staticmethod(lambda: ball_at(ME, 0, -.6))                 # Ball am Spieler -> carry

    def test_passes_to_teammate_even_with_autoaim(self):
        mate = at(ME, 3, -4)
        d = decide(tracks(ME, mates=[mate], ball=self.BALL()), cfg=dict(brawler='bull', autoaim=True))
        self.assertTrue(d['carry'])
        self.assertTrue(d['passing'])
        self.assertAlmostEqual(d['shoot'][0], 3, delta=.2)             # Richtung Mitspieler (nach rechts oben)
        self.assertAlmostEqual(d['shoot'][1], -4, delta=.2)

    def test_picks_closest_teammate(self):
        near, far = at(ME, -2, -3), at(ME, 4, -5)
        d = decide(tracks(ME, mates=[far, near], ball=self.BALL()), cfg=dict(brawler='brock'))
        self.assertLess(d['shoot'][0], 0)                              # der nähere steht links

    def test_wall_in_the_way_tries_next_teammate_then_goal(self):
        wall = dict(walls=[[(.40, .56), (.60, .56), (.60, .64), (.40, .64)]], drums=[])
        blocked_mate = at(ME, 0, -5)                                   # hinter der Mauer
        clear_mate = at(ME, 6, -1.5)
        d = decide(tracks(ME, mates=[blocked_mate, clear_mate], ball=self.BALL()), terrain=wall, cfg=dict(brawler='brock'))
        self.assertTrue(d['passing'])
        self.assertGreater(d['shoot'][0], 3)
        d = decide(tracks(ME, mates=[blocked_mate], ball=self.BALL()), terrain=wall, cfg=dict(brawler='brock'))
        self.assertFalse(d['passing'])

    def test_no_teammate_shoots_at_goal(self):
        d = decide(tracks(ME, ball=self.BALL()), cfg=dict(brawler='bull'))
        self.assertFalse(d['passing'])
        self.assertEqual(d['shoot'], (0.0, -1.0))

    def test_never_kicks_the_ball_at_an_enemy(self):
        d = decide(tracks(ME, enemies=[at(ME, 0, -9)], ball=self.BALL()), cfg=dict(brawler='brock'))
        if d['shoot']:
            self.assertEqual(d['shoot'], (0.0, -1.0))                  # nur Richtung Tor, nicht auf den Gegner

    def test_teammate_too_far_or_too_close_is_not_a_target(self):
        for mate in (at(ME, 0, -.5), at(ME, 0, -14)):
            d = decide(tracks(ME, mates=[mate], ball=self.BALL()), cfg=dict(brawler='bull'))
            self.assertFalse(d['passing'])

    def test_no_pass_without_ball(self):
        d = decide(tracks(ME, mates=[at(ME, 2, -3)], ball=ball_at(ME, 5, -9)), cfg=dict(brawler='bull'))
        self.assertFalse(d['passing'])


class Misc(unittest.TestCase):
    def test_attack_direction_configurable(self):
        d = decide(tracks(ME, ball=ball_at(ME, 0, -.6)), cfg=dict(brawler='bull', attack=[0, 1]))
        self.assertGreater(d['move'][1], .5)

    def test_decision_has_all_keys(self):
        d = decide(tracks(ME, enemies=[at(ME, 3, 0)], ball=ball_at(ME, 5, 5)))
        for k in ('move', 'shoot', 'why', 'carry', 'near_d', 'ability', 'hurt', 'dest'):
            self.assertIn(k, d)


if __name__ == '__main__':
    unittest.main()

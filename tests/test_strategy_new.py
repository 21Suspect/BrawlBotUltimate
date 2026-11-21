import math
import unittest

from tests.helpers import at, ball_at, fig, strategy, tracks

ME = fig(.5, .8)


def decide(tr, terrain=None, cfg=None, now=100.0, safety=80.0, ctx=None, st=None):
    st = st or strategy.Strategy()
    return st.decide(tr, terrain, cfg or dict(brawler='bull'), now, safety, ctx)


class FleeByBrawler(unittest.TestCase):
    """Fliehen ab einem Lebensanteil, der vom Brawler abhängt (Leben aus der Datenbank): zerbrechlich früher, Tank später."""

    def flee_at(self, brawler, hp, lead=0):
        d = decide(tracks(ME, enemies=[at(ME, 0, -3)], hp=hp), cfg=dict(brawler=brawler), ctx=dict(lead=lead))
        return d['why'] == 'flucht'

    def test_fragile_flees_earlier_than_tank(self):
        # Nani: 5000 HP (zerbrechlich), Frank: 13600 HP (Tank)
        self.assertTrue(self.flee_at('nani', .40))
        self.assertFalse(self.flee_at('frank', .40))
        self.assertTrue(self.flee_at('frank', .25))

    def test_leading_is_more_careful_trailing_is_bolder(self):
        self.assertFalse(self.flee_at('bull', .35, lead=0))
        self.assertTrue(self.flee_at('bull', .35, lead=1))
        self.assertFalse(self.flee_at('bull', .30, lead=-1))

    def test_unknown_brawler_uses_default(self):
        self.assertTrue(self.flee_at('fantasie', .2))


class Outnumbered(unittest.TestCase):
    def test_retreats_towards_mate_when_outnumbered(self):
        enemies = [at(ME, 0, -4), at(ME, 2, -4), at(ME, -2, -4)]
        mate = at(ME, -3, 4)
        d = decide(tracks(ME, enemies=enemies, mates=[mate], hp=.8))
        self.assertEqual(d['why'], 'rückzug')
        self.assertGreater(d['move'][1], 0)                                   # weg von den Gegnern (sie stehen oben)

    def test_retreats_towards_own_goal_without_mate(self):
        enemies = [at(ME, 0, -4), at(ME, 2, -4)]
        d = decide(tracks(ME, enemies=enemies, hp=.6))
        self.assertEqual(d['why'], 'rückzug')
        self.assertGreater(d['move'][1], 0)

    def test_equal_numbers_still_fight(self):
        enemies = [at(ME, 0, -4), at(ME, 2, -4)]
        mates = [at(ME, -2, -2), at(ME, 2, 0)]
        d = decide(tracks(ME, enemies=enemies, mates=mates, hp=.9))
        self.assertNotEqual(d['why'], 'rückzug')

    def test_ball_carrier_does_not_retreat(self):
        enemies = [at(ME, 0, -4), at(ME, 2, -4)]
        d = decide(tracks(ME, enemies=enemies, ball=ball_at(ME, 0, -.6), hp=.6))
        self.assertNotEqual(d['why'], 'rückzug')


class StaleEnemies(unittest.TestCase):
    def test_stale_enemy_not_shot_but_counts_for_flee(self):
        e = dict(at(ME, 0, -3), stale=True)
        d = decide(tracks(ME, enemies=[e], hp=.2))
        self.assertIsNone(d['shoot'])                                         # nicht gerade sichtbar: kein Schuss
        self.assertEqual(d['why'], 'flucht')                                  # Flucht berücksichtigt ihn trotzdem
        self.assertEqual(d['near_d'], 99.0)

    def test_fresh_enemy_is_shot(self):
        d = decide(tracks(ME, enemies=[at(ME, 0, -3)], hp=1.0))
        self.assertIsNotNone(d['shoot'])


class PassScoring(unittest.TestCase):
    BALL = staticmethod(lambda: ball_at(ME, 0, -.6))

    def test_prefers_teammate_ahead_over_slightly_closer_one_behind(self):
        behind = at(ME, 0, 2.5)                                               # 2,5 Kacheln hinter mir
        ahead = at(ME, 2, -3.5)                                               # ~4 Kacheln vor mir
        d = decide(tracks(ME, mates=[behind, ahead], ball=self.BALL()), cfg=dict(brawler='brock'))
        self.assertTrue(d['passing'])
        self.assertLess(d['shoot'][1], 0)

    def test_far_backwards_teammate_is_never_a_target(self):
        behind = at(ME, 0, 5)
        d = decide(tracks(ME, mates=[behind], ball=self.BALL()), cfg=dict(brawler='brock'))
        self.assertFalse(d['passing'])

    def test_pass_target_reported(self):
        mate = at(ME, 3, -3)
        d = decide(tracks(ME, mates=[mate], ball=self.BALL()), cfg=dict(brawler='brock'))
        self.assertAlmostEqual(d['pass_to'][0], mate['x'], places=2)


class Escape(unittest.TestCase):
    def test_escape_overrides_movement_for_a_while(self):
        st = strategy.Strategy()
        tr = tracks(ME, ball=ball_at(ME, 0, -6))
        d0 = st.decide(tr, None, dict(brawler='bull'), 100.0, 80.0)
        self.assertEqual(d0['why'], 'ball holen')
        ev = st.start_escape(100.0, d0['move'])
        d1 = st.decide(tr, None, dict(brawler='bull'), 100.5, 80.0)
        self.assertEqual(d1['why'], 'befreien')
        dot = d1['move'][0] * ev[0] + d1['move'][1] * ev[1]
        self.assertGreater(dot, .9)
        d2 = st.decide(tr, None, dict(brawler='bull'), 101.5, 80.0)           # nach 1,2 s wieder normal
        self.assertEqual(d2['why'], 'ball holen')

    def test_escape_direction_is_roughly_perpendicular_and_alternates(self):
        st = strategy.Strategy()
        a = st.start_escape(0, (0.0, -1.0))
        b = st.start_escape(10, (0.0, -1.0))
        for v in (a, b):
            self.assertLess(abs(v[1]), .35)                                   # quer zur gewollten Richtung (oben)
        self.assertNotEqual(round(a[0]), round(b[0]))                         # beim zweiten Mal die andere Seite

    def test_escape_avoids_walls(self):
        st = strategy.Strategy()
        wall_right = dict(walls=[[(.51, .6), (.7, .6), (.7, .9), (.51, .9)]], drums=[])
        mask = st._walls(wall_right)
        v = st.start_escape(0, (0.0, -1.0), mask, ME)
        self.assertLess(v[0], 0)                                              # rechts ist die Mauer: nach links


class TurnLimit(unittest.TestCase):
    def test_same_action_turns_immediately(self):
        """Live gesehen: freier Ball hinter dem Spieler -> sofort umdrehen (früher ~0,7 s Drehlimit; die Ball-Verfolgung springt nicht mehr)."""
        st = strategy.Strategy()
        d = st.decide(tracks(ME, ball=ball_at(ME, 0, -6)), None, dict(brawler='bull'), 100.0, 80.0)       # Ball oben -> laufe nach oben
        self.assertEqual(d['why'], 'ball holen')
        d = st.decide(tracks(ME, ball=ball_at(ME, 0, 6)), None, dict(brawler='bull'), 100.07, 80.0)       # Ball jetzt unten
        self.assertEqual(d['why'], 'ball holen')
        self.assertGreater(d['move'][1], 0)                                                               # sofort nach unten

    def test_action_switch_turns_gradually(self):
        """Wechsel zwischen Aktionen (Ball holen -> suchen) wird weiter gedämpft: kein Hin und Her."""
        st = strategy.Strategy()
        st.decide(tracks(ME, ball=ball_at(ME, 0, -6)), None, dict(brawler='bull'), 100.0, 80.0)
        a0 = -math.pi / 2
        d = st.decide(tracks(ME), None, dict(brawler='bull'), 100.07, 80.0)                               # Ball weg -> andere Aktion
        a1 = math.atan2(d['move'][1], d['move'][0])
        self.assertLessEqual(abs(math.remainder(a1 - a0, math.tau)), strategy.TURN_RATE * .07 + 1e-6)

    def test_flee_is_not_limited(self):
        st = strategy.Strategy()
        st.decide(tracks(ME, ball=ball_at(ME, 0, -6)), None, dict(brawler='bull'), 100.0, 80.0)
        d = st.decide(tracks(ME, enemies=[at(ME, 0, 3)], hp=.1), None, dict(brawler='bull'), 100.07, 80.0)
        self.assertEqual(d['why'], 'flucht')
        self.assertLess(d['move'][1], 0)                                                                  # sofort weg vom Gegner (er steht unten)

    def test_long_pause_resets_limit(self):
        st = strategy.Strategy()
        st.decide(tracks(ME, ball=ball_at(ME, 0, -6)), None, dict(brawler='bull'), 100.0, 80.0)
        d = st.decide(tracks(ME, ball=ball_at(ME, 0, 6)), None, dict(brawler='bull'), 105.0, 80.0)
        self.assertGreater(d['move'][1], 0)


class FleeHold(unittest.TestCase):
    def test_flee_is_held_for_a_second(self):
        st = strategy.Strategy()
        e = [at(ME, 0, -3)]
        d = st.decide(tracks(ME, enemies=e, hp=.2), None, dict(brawler='bull'), 100.0, 80.0)
        self.assertEqual(d['why'], 'flucht')
        d = st.decide(tracks(ME, enemies=e, hp=.9), None, dict(brawler='bull'), 100.5, 80.0)               # Leben kurz „besser“ gelesen
        self.assertEqual(d['why'], 'flucht')
        d = st.decide(tracks(ME, enemies=e, hp=.9), None, dict(brawler='bull'), 101.5, 80.0)
        self.assertNotEqual(d['why'], 'flucht')

    def test_flee_uses_threat_centroid(self):
        st = strategy.Strategy()
        d = st.decide(tracks(ME, enemies=[at(ME, -3, -3), at(ME, 3, -3)], hp=.1), None, dict(brawler='bull'), 100.0, 80.0)
        self.assertLess(abs(d['move'][0]), .3)                                                            # beide links/rechts: gerade zurück
        self.assertGreater(d['move'][1], 0)


class ClassicMode(unittest.TestCase):
    """cfg['classic']: Taktik wie vor den Änderungen (zum Vergleichen)."""

    def test_no_retreat_no_stale_no_turn_limit(self):
        enemies = [at(ME, 0, -4), at(ME, 2, -4), at(ME, -2, -4)]
        d = decide(tracks(ME, enemies=enemies, hp=.8), cfg=dict(brawler='bull', classic=True))
        self.assertNotEqual(d['why'], 'rückzug')
        d = decide(tracks(ME, enemies=[dict(at(ME, 0, -3), stale=True)], hp=.2), cfg=dict(brawler='bull', classic=True))
        self.assertNotEqual(d['why'], 'flucht')                                   # gemerkte Gegner existieren im Vergleichsmodus nicht
        st = strategy.Strategy()
        st.decide(tracks(ME, ball=ball_at(ME, 0, -6)), None, dict(brawler='bull', classic=True), 100.0, 80.0)
        d = st.decide(tracks(ME, ball=ball_at(ME, 0, 6)), None, dict(brawler='bull', classic=True), 100.07, 80.0)
        self.assertGreater(d['move'][1], 0)                                       # sofort umgedreht

    def test_fixed_flee_threshold(self):
        d = decide(tracks(ME, enemies=[at(ME, 0, -3)], hp=.40), cfg=dict(brawler='nani', classic=True))
        self.assertNotEqual(d['why'], 'flucht')                                   # neue Taktik würde bei Nani (zerbrechlich) hier fliehen
        d = decide(tracks(ME, enemies=[at(ME, 0, -3)], hp=.30), cfg=dict(brawler='nani', classic=True))
        self.assertEqual(d['why'], 'flucht')


class LeadContext(unittest.TestCase):
    def test_ctx_optional_and_none_lead(self):
        d = strategy.Strategy().decide(tracks(ME, ball=ball_at(ME, 0, -4)), None, dict(brawler='bull'), 1.0, 80.0)
        self.assertEqual(d['why'], 'ball holen')
        d = decide(tracks(ME, ball=ball_at(ME, 0, -4)), ctx=dict(lead=None))
        self.assertEqual(d['why'], 'ball holen')


if __name__ == '__main__':
    unittest.main()

"""Map data from the game files (data/game): map identification, localization, goals in both orientations, bouncing kick paths,
lobby map name, and the planner's goal shot on the real grid."""
import math
import unittest

from tests import helpers  # noqa: F401  (search path src/)
import camera
import maploc
import navigator
import planner

HAVE = bool(maploc.maps().get('Laserball_3'))


def localized(key, cam, flip=False):
    loc = maploc.MapLocalizer(key, flip=flip)
    loc.cam = cam
    loc.flip_votes = [flip] * 30
    loc.score = .7
    return loc


@unittest.skipUnless(HAVE, 'data/game not extracted')
class MapData(unittest.TestCase):
    def test_names_and_modes(self):
        self.assertEqual(maploc.find_map('Volltrefferpark'), 'Laserball_3')
        self.assertEqual(maploc.find_map('Voltreferpark'), 'Laserball_3')            # OCR slip
        self.assertEqual(maploc.find_map('Pinball Dreams'), 'Laserball_9')           # English name
        self.assertIsNone(maploc.find_map('BRAWLBALL'))                              # the mode line is not a map
        self.assertGreater(len(maploc.keys_for_mode('Brawl Ball')), 50)
        self.assertGreater(len(maploc.keys_for_mode('Juwelenjagd')), 50)
        self.assertIn('F', maploc.BUSH)
        self.assertIn('J', maploc.BLOCKING)
        self.assertNotIn('J', maploc.VISIBLE)
        self.assertIn('W', maploc.WATER)

    def test_lobby_map_from_ocr_texts(self):
        texts = [('BRAWLBALL', .517, .870, .10, .04), ('Volltrefferpark', .517, .921, .10, .03), ('SPIELEN', .79, .86, .1, .05)]
        self.assertEqual(navigator.lobby_map(texts, 'Brawl Ball'), 'Laserball_3')

    def test_identify_synthetic_view(self):
        truth = localized('Laserball_3', (10.5, 24.0))
        walls = [truth.wall_polys(codes=maploc.VISIBLE, margin=0)]
        ranked = maploc.identify(walls, maploc.keys_for_mode('Brawl Ball'))
        self.assertEqual(ranked[0][1], 'Laserball_3')
        loc = maploc.MapLocalizer('Laserball_3')
        r = None
        for _ in range(3):
            r = loc.update(walls[0])
        self.assertIsNotNone(r)
        self.assertLess(abs(r['cam'][0] - 10.5) + abs(r['cam'][1] - 24.0), .6)

    def test_goals_follow_the_view_orientation(self):
        for flip in (False, True):
            loc = localized('Laserball_9', (10.5, 16.0), flip)
            self.assertLess(loc.enemy_goal()[1], loc.own_goal()[1])                  # enemy goal always at the top of the view
            self.assertTrue(loc.in_goal(10.5, 2.0))
            self.assertTrue(loc.in_goal(10.5, 31.0, own=True))
            self.assertFalse(loc.in_goal(10.5, 16.0))

    def test_kick_path_scores_and_bounces(self):
        loc = localized('Laserball_3', (10.5, 16.0))
        self.assertTrue(loc.kick_path(10.5, 5.0, 0, -1)['goal'])                     # in front of the goal, straight in
        far = loc.kick_path(10.5, 9.5, 0, -1)                                        # behind the wall that shields the goal
        self.assertFalse(far['goal'])
        self.assertGreater(far['bounces'], 0)
        self.assertGreater(loc.ray_free(10.5, 20.0, 0, -1, 20), 5)                  # bushes do not stop the ball
        self.assertLess(loc.ray_free(10.5, 9.5, 0, -1, 20), 2.5)

    def test_figure_inside_wall(self):
        loc = localized('Laserball_3', (10.5, 16.0))
        cx, cy = loc.to_screen(10.5, 7.5)                                            # middle of the 5-crate row
        self.assertTrue(loc.inside_wall(cx, cy))
        ox, oy = loc.to_screen(10.5, 12.5)
        self.assertFalse(loc.inside_wall(ox, oy))


@unittest.skipUnless(HAVE, 'data/game not extracted')
class PlannerUsesMap(unittest.TestCase):
    def _tr(self, loc, mx, my):
        sx, sy = loc.to_screen(mx, my)
        me = dict(x=sx, y=sy, rx=.03, ry=.04)
        eg, og = loc.enemy_goal(), loc.own_goal()
        ball = dict(x=sx, y=sy + .01, r=.012, state='held', owner='me', free=False)
        return dict(me=me, mates=[], enemies=[], ball=ball, hp=1.0, cam=(0.0, 0.0), loc=loc, me_map=(mx, my),
                    goal_vec=(eg[0] - mx, eg[1] - my), own_goal_vec=(og[0] - mx, og[1] - my),
                    map=dict(key=loc.key, stable=True))

    def test_shoots_into_goal_from_the_scoring_zone(self):
        loc = localized('Laserball_3', (10.5, 9.0))
        p = planner.Planner()
        d = p.decide(self._tr(loc, 10.5, 5.5), dict(walls=[]), dict(brawler='colt', attack=(0.0, -1.0)), 10.0)
        self.assertEqual(d['why'], 'shoot_goal')
        self.assertLess(d['shoot'][1], 0)

    def test_carries_to_the_goal_mouth_not_straight_up(self):
        loc = localized('Laserball_3', (10.5, 14.0))
        p = planner.Planner()
        d = p.decide(self._tr(loc, 3.5, 13.5), dict(walls=[]), dict(brawler='colt', attack=(0.0, -1.0)), 10.0)
        self.assertNotEqual(d['why'], 'shoot_goal')
        self.assertGreater(d['dest'][0], 3.0)                                        # the goal is to the right of us (col 10.5)


if __name__ == '__main__':
    unittest.main()

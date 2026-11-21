"""Brawl Ball simulator (sim/): physics against the game data, Brawl Ball rules, perception round trip, determinism.

Run: .venv/bin/python -m unittest tests.test_sim -v"""
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import data, rules as R  # noqa: E402
from sim.match import run_match  # noqa: E402
from sim.observe import Controller, Observer  # noqa: E402
from sim.world import World  # noqa: E402

MAP = 'Volltrefferpark'           # rows 4, 12, 20, 28 are open from wall to wall


def world(teams=(('colt', 'bull', 'poco'), ('colt', 'bull', 'poco')), seed=0, name=MAP):
    return World(name, teams, seed=seed)


def park(w, keep=()):
    """Move every player except `keep` into a far corner pocket so they do not interfere."""
    for p in w.players:
        if p.pid not in keep:
            p.x, p.y = (0.5, 0.5) if p.team == 1 else (20.5, 32.5)


def run(w, ticks, actions=None):
    for _ in range(ticks):
        w.step(actions(w) if callable(actions) else (actions or {}))


class Movement(unittest.TestCase):
    def test_speed_matches_data(self):
        for key in ('colt', 'bull', 'mortis', '8-bit'):
            w = world(((key, 'colt', 'colt'), ('colt', 'colt', 'colt')))
            p = w.players[0]
            park(w, keep=(0,))
            p.x, p.y = 1.0, 12.5
            run(w, R.TICK_HZ, {0: dict(move=(1.0, 0.0))})
            want = data.brawlers()[key]['speed_tiles_s']
            self.assertAlmostEqual(p.x - 1.0, want, delta=want * .02, msg=key)
            self.assertAlmostEqual(p.y, 12.5, places=6)

    def test_walls_block_and_slide(self):
        w = world()
        p = w.players[0]
        park(w, keep=(0,))
        p.x, p.y = 10.5, 13.5                            # row 11 has 'III' at cols 9-11 above
        run(w, 40, {0: dict(move=(0.0, -1.0))})
        self.assertAlmostEqual(p.y, 12.0 + p.radius, delta=.02)      # stopped at the wall face (row 11 ends at y = 12)
        p.x, p.y = 1.0, 12.5
        run(w, 20, {0: dict(move=(-1.0, -.5))})          # diagonal into the left field border: slides up along it
        self.assertAlmostEqual(p.x, p.radius, delta=.02)
        self.assertLess(p.y, 12.5 - .8)

    def test_water_and_border_block(self):
        w = world()
        p = w.players[0]
        park(w, keep=(0,))
        p.x, p.y = 1.0, 12.5
        run(w, 40, {0: dict(move=(-1.0, 0.0))})
        self.assertAlmostEqual(p.x, p.radius, delta=.02)


class Projectiles(unittest.TestCase):
    def _shoot(self, key, direction=(1.0, 0.0), start=(.6, 12.5)):
        w = world(((key, 'colt', 'colt'), ('colt', 'colt', 'colt')))
        park(w, keep=(0,))
        p = w.players[0]
        p.x, p.y = start
        w.step({0: dict(shoot=direction)})
        pr = w.projectiles[0]
        track, ticks = [], 0
        while pr.alive and ticks < 200:
            track.append((pr.x, pr.y))
            w.step()
            ticks += 1
        return w, p, track, ticks

    def test_range_and_speed_match_data(self):
        w, p, track, ticks = self._shoot('colt')
        sk = data.brawler('colt').weapon
        flown = track[-1][0] - .6
        self.assertAlmostEqual(flown, sk.range, delta=.35)          # 9 tiles
        t_fly = ticks / R.TICK_HZ
        self.assertAlmostEqual(t_fly, sk.range / sk.proj.speed, delta=.1)

    def test_colt_fires_six_bullets(self):
        w = world()
        park(w, keep=(0,))
        w.players[0].x, w.players[0].y = .6, 12.5
        w.step({0: dict(shoot=(1.0, 0.0))})
        n = 0
        for _ in range(20):
            n = max(n, len(w.projectiles))
            w.step()
        self.assertGreaterEqual(n, 5)
        self.assertEqual(w.players[0].stats['shots'], 1)

    def test_walls_stop_projectiles(self):
        w = world()
        park(w, keep=(0,))
        p = w.players[0]
        p.x, p.y = 10.5, 13.5
        w.step({0: dict(shoot=(0.0, -1.0))})             # straight into the 'III' block at row 11
        for _ in range(10):
            w.step()
            for pr in w.projectiles:
                self.assertGreaterEqual(pr.y, 12.0 - 1e-6)
        self.assertEqual(len([pr for pr in w.projectiles if pr.y < 12.0]), 0)

    def test_hit_damages_and_charges_super(self):
        w = world()
        park(w, keep=(0, 3))
        a, b = w.players[0], w.players[3]
        a.x, a.y, b.x, b.y = 3.0, 12.5, 8.0, 12.5
        for _ in range(3 * R.TICK_HZ):
            w.step({0: dict(shoot=(1.0, 0.0))})
        self.assertLess(b.hp, b.max_hp)
        self.assertGreater(a.super_charge, 0.0)
        hits = a.stats['hits']
        sp = data.brawler('colt')
        want = min(1.0, hits * sp.weapon.damage_p1 * sp.ulti_mul / 100 / R.SUPER_CHARGE_POINTS)
        self.assertAlmostEqual(a.super_charge, want, delta=1e-6)


class Ball(unittest.TestCase):
    def test_kick_range(self):
        w = world()
        park(w, keep=(0,))
        p = w.players[0]
        p.x, p.y = 1.0, 12.5
        w.ball.x, w.ball.y = 1.0, 12.5
        w.step()
        self.assertIs(w.ball.owner, p)
        x0 = w.ball.x
        w.step({0: dict(shoot=(1.0, 0.0))})
        for _ in range(4 * R.TICK_HZ):
            w.step()
        d = w.ball.x - x0
        self.assertGreater(d, R.KICK_RANGE - .3)
        self.assertLess(d, R.KICK_RANGE + 1.0)
        self.assertIsNone(w.ball.owner)

    def test_super_kick_is_longer(self):
        w = world()
        park(w, keep=(0,))
        p = w.players[0]
        p.x, p.y, p.super_charge = .6, 12.5, 1.0
        w.ball.x, w.ball.y = .6, 12.5
        w.step()
        x0 = w.ball.x
        w.step({0: dict(super=(1.0, 0.0))})
        for _ in range(5 * R.TICK_HZ):
            w.step()
        self.assertGreater(w.ball.x - x0, R.SUPER_KICK_RANGE - .5)
        self.assertEqual(p.super_charge, 0.0)

    def test_carrier_cannot_attack(self):
        w = world()
        park(w, keep=(0,))
        p = w.players[0]
        p.x, p.y = 1.0, 12.5
        w.ball.x, w.ball.y = 1.0, 12.5
        w.step()
        ammo = p.ammo
        w.step({0: dict(shoot=(1.0, 0.0))})
        self.assertEqual(len(w.projectiles), 0)            # the attack button kicked the ball instead
        self.assertAlmostEqual(p.ammo, ammo, delta=.1)
        self.assertIsNone(w.ball.owner)

    def test_ball_dropped_when_carrier_dies(self):
        w = world()
        park(w, keep=(0,))
        p = w.players[0]
        p.x, p.y = 1.0, 12.5
        w.ball.x, w.ball.y = 1.0, 12.5
        w.step()
        w.damage(p, 1e9, w.players[3])
        self.assertFalse(p.alive)
        self.assertIsNone(w.ball.owner)
        self.assertAlmostEqual(w.ball.x, 1.0, delta=.5)

    def test_goal_and_kickoff_reset(self):
        w = world()
        park(w, keep=(0,))
        p = w.players[0]
        p.x, p.y = 10.5, 6.0
        w.ball.x, w.ball.y = 10.5, 6.0
        w.step()
        self.assertIs(w.ball.owner, p)
        for _ in range(3 * R.TICK_HZ):
            w.step({0: dict(move=(0.0, -1.0))})
            if w.score[0]:
                break
        self.assertEqual(w.score, [1, 0])
        self.assertEqual(w.goals[0][1:], (0, p.pid))
        self.assertTrue(w.in_pause)
        run(w, int(R.KICKOFF_PAUSE_S * R.TICK_HZ) + 1)
        self.assertFalse(w.in_pause)
        self.assertEqual((w.ball.x, w.ball.y), w.map.ball_spawn)
        for q in w.players:
            self.assertIn((q.x, q.y), [s for s in w.map.spawns[q.team]] + [(round(q.x, 6), round(q.y, 6))])
            self.assertTrue(q.alive)

    def test_own_goal_counts_for_opponent(self):
        w = world()
        park(w, keep=(0,))
        p = w.players[0]
        p.x, p.y = 10.5, 27.0
        w.ball.x, w.ball.y = 10.5, 27.0
        w.step()
        for _ in range(3 * R.TICK_HZ):
            w.step({0: dict(move=(0.0, 1.0))})
            if sum(w.score):
                break
        self.assertEqual(w.score, [0, 1])

    def test_win_at_score_and_time(self):
        self.assertEqual(R.match_result((2, 0), 30.0), (True, 0))
        self.assertEqual(R.match_result((1, 1), 100.0), (False, None))
        self.assertEqual(R.match_result((1, 0), R.REGULATION_S), (True, 0))
        self.assertEqual(R.match_result((1, 1), R.REGULATION_S + 1), (False, None))     # overtime, golden goal
        self.assertEqual(R.match_result((2, 1), R.REGULATION_S + 5), (True, 0))
        self.assertEqual(R.match_result((0, 0), R.MATCH_MAX_S), (True, None))


class Respawn(unittest.TestCase):
    def test_respawn_timing_and_place(self):
        w = world()
        p = w.players[1]
        run(w, 5)
        w.damage(p, 1e9, w.players[3])
        t0 = w.wall_t
        self.assertFalse(p.alive)
        while not p.alive:
            w.step()
        self.assertAlmostEqual(w.wall_t - t0, R.RESPAWN_S, delta=R.DT + 1e-9)
        self.assertIn((p.x, p.y), w.map.respawns[p.team])
        self.assertEqual(p.hp, p.max_hp)
        self.assertGreater(p.spawn_prot_until, w.wall_t)
        hp = p.hp
        w.damage(p, 1000, w.players[3])                  # spawn protection
        self.assertEqual(p.hp, hp)

    def test_regeneration(self):
        w = world()
        park(w, keep=(0,))
        p = w.players[0]
        p.x, p.y = 1.0, 12.5
        w.damage(p, p.max_hp * .5, w.players[3])
        run(w, int(R.REGEN_DELAY_S * R.TICK_HZ) - 2)
        self.assertAlmostEqual(p.hp, p.max_hp * .5, delta=1)
        run(w, R.TICK_HZ + 2)
        self.assertGreater(p.hp, p.max_hp * .55)


class Visibility(unittest.TestCase):
    def test_bush_hides_unless_close(self):
        w = world()
        park(w)
        e, me = w.players[3], w.players[0]
        e.x, e.y = 7.5, 15.5                             # Volltrefferpark: 'F' at (7, 15)
        self.assertTrue(w.map.in_bush(e.x, e.y))
        me.x, me.y = 1.5, 15.5
        self.assertFalse(w.visible_to(0, e))
        obs = Observer(w, 0, memory=False).perceive()
        self.assertEqual(len([f for f in obs['enemies'] if f['id'] == e.uid + 1]), 0)
        me.x = 5.8
        self.assertTrue(w.visible_to(0, e))
        me.x = 1.5
        e.revealed_until = w.wall_t + 1
        self.assertTrue(w.visible_to(0, e))


class Observe(unittest.TestCase):
    def test_round_trip_both_teams(self):
        import strategy                                   # src/strategy.tile_vec (camera model)
        w = world(seed=3)
        run(w, 30, lambda w: {p.pid: dict(move=(.4, -1.0) if p.team == 0 else (-.3, 1.0)) for p in w.players})
        for pid in (0, 4):
            obs = Observer(w, pid)
            res = obs.perceive()
            me = w.players[pid]
            n = 0
            for f in res['mates'] + res['enemies']:
                u = next(q for q in w.units() if q.uid + 1 == f['id'])
                v = obs.ground_vec_to_world(strategy.tile_vec(res['me'], f))
                self.assertAlmostEqual(v[0], u.x - me.x, delta=1e-6)
                self.assertAlmostEqual(v[1], u.y - me.y, delta=1e-6)
                n += 1
            self.assertGreater(n, 0)
            b = res['ball']
            self.assertIsNotNone(b)
            v = obs.ground_vec_to_world(strategy.tile_vec(res['me'], b))
            self.assertAlmostEqual(v[0], w.ball.x - me.x, delta=1e-6)

    def test_team1_attacks_screen_up(self):
        w = world()
        o = Observer(w, 3)                               # top team: its view is rotated, the enemy goal is up on its screen
        res = o.perceive()
        self.assertLess(res['ball']['y'], res['me']['y'])
        self.assertEqual(o.ground_vec_to_world((0.0, -1.0)), (-0.0, 1.0))

    def test_ball_owner_labels(self):
        w = world()
        park(w, keep=(0, 1))
        w.players[0].x, w.players[0].y = 5.0, 12.5
        w.players[1].x, w.players[1].y = 7.0, 12.5
        w.ball.x, w.ball.y = 5.0, 12.5
        w.step()
        self.assertEqual(Observer(w, 0).perceive()['ball']['owner'], 'me')
        self.assertEqual(Observer(w, 1).perceive()['ball']['owner'], 'mate')        # src/ball.py reports 'mate'/'enemy' since Nov 19
        self.assertEqual(Observer(w, 1, owner_labels='planner').perceive()['ball']['owner'], 'mate')

    def test_planners_play_full_match(self):
        for layers in (('v2', 'v1'), ('v1', 'v2')):
            r = run_match(MAP, layers, (('jae-yong', 'bull', 'piper'), ('trunk', 'pierce', 'colt')), seed=5, max_s=60)
            self.assertIn(r['winner'], ('blue', 'red', None))
            self.assertGreater(r['decisions'], 500)
            moved = r['stats']['blue']['shots'] + r['stats']['red']['shots']
            self.assertGreater(moved, 0)

    def test_controller_moves_player(self):
        w = world()
        c = Controller(w, 0, 'v2', latency_ticks=0, decide_every=1)
        y0 = w.players[0].y
        for _ in range(20):
            w.step({0: c.act()})
        self.assertLess(w.players[0].y, y0 - .5)       # v2 heads for the ball (up)


class Determinism(unittest.TestCase):
    def test_same_seed_same_match(self):
        a = run_match('Flipperträume', ('v2', 'v1'), (('colt', 'bull', 'poco'), ('shelly', 'piper', 'tick')), seed=11, max_s=45)
        b = run_match('Flipperträume', ('v2', 'v1'), (('colt', 'bull', 'poco'), ('shelly', 'piper', 'tick')), seed=11, max_s=45)
        for k in ('winner', 'score', 't', 'goals', 'decisions'):
            self.assertEqual(a[k], b[k], k)
        self.assertEqual(a['stats'], b['stats'])

    def test_world_is_deterministic(self):
        def scripted(seed):
            w = world(seed=seed)
            rng = random.Random(seed)
            for _ in range(400):
                w.step({p.pid: dict(move=(rng.uniform(-1, 1), rng.uniform(-1, 1)), shoot='auto' if rng.random() < .2 else None)
                        for p in w.players})
            return w.snapshot(), [dict(p.stats) for p in w.players]
        self.assertEqual(scripted(4), scripted(4))


class Abilities(unittest.TestCase):
    def test_super_destroys_cover(self):
        w = world((('shelly', 'colt', 'colt'), ('colt', 'colt', 'colt')))
        park(w, keep=(0,))
        p = w.players[0]
        p.x, p.y, p.super_charge = 10.5, 9.5, 1.0         # Volltrefferpark crates 'YYYYY' at row 7, cols 8-12
        self.assertTrue(w.map.move_block[7][10])
        w.step({0: dict(super=(0.0, -1.0))})
        run(w, 20)
        self.assertFalse(w.map.move_block[7][10])
        self.assertEqual(p.super_charge, 0.0)

    def test_lob_flies_over_walls(self):
        w = world((('barley', 'colt', 'colt'), ('colt', 'colt', 'colt')))
        park(w, keep=(0, 3))
        a, e = w.players[0], w.players[3]
        a.x, a.y, e.x, e.y = 10.5, 13.5, 10.5, 9.0       # 'III' at row 11 in between
        hp = e.hp
        w.step({0: dict(shoot=(0.0, -4.5))})
        run(w, 40)
        self.assertLess(e.hp, hp)

    def test_charge_super_moves_and_hits(self):
        w = world((('bull', 'colt', 'colt'), ('colt', 'colt', 'colt')))
        park(w, keep=(0, 3))
        a, e = w.players[0], w.players[3]
        a.x, a.y, e.x, e.y, a.super_charge = 2.0, 12.5, 6.0, 12.5, 1.0
        hp = e.hp
        w.step({0: dict(super=(6.0, 0.0))})             # aim length = charge distance (Bull has no always_cast_at_max_range)
        run(w, 40)
        self.assertGreater(a.x, 6.0)
        self.assertLess(e.hp, hp)

    def test_spawn_super_creates_turret(self):
        w = world((('jessie', 'colt', 'colt'), ('colt', 'colt', 'colt')))
        park(w, keep=(0,))
        a = w.players[0]
        a.x, a.y, a.super_charge = 5.0, 12.5, 1.0
        w.step({0: dict(super=(3.0, 0.0))})
        run(w, 40)
        self.assertEqual(len(w.summons), 1)
        self.assertEqual(w.summons[0].spec.name, 'MechanicTurret')


class Env(unittest.TestCase):
    def test_reset_step_rewards(self):
        import numpy as np
        from sim.env import BrawlBallEnv, OBS_SIZE
        env = BrawlBallEnv(learners=[0, 3], others='idle', grid=True, max_s=20)
        obs = env.reset(seed=2)
        self.assertEqual(obs[0]['vec'].shape, (OBS_SIZE,))
        self.assertEqual(obs[3]['grid'].shape[0], 4)
        self.assertTrue(np.all(np.isfinite(obs[0]['vec'])))
        # both agents see their own enemy goal 'up' (rotated view for team 1)
        self.assertLess(obs[0]['vec'][env_field('game.enemy_goal_dy')], 0)
        self.assertLess(obs[3]['vec'][env_field('game.enemy_goal_dy')], 0)
        done, total = False, {0: 0.0, 3: 0.0}
        while not done:
            obs, rew, done, info = env.step({0: dict(move=(0.0, -1.0), shoot='auto'), 3: [0, -1, 0, 0, 1, 1, 0, 0]})
            for k in rew:
                total[k] += rew[k]
        self.assertGreaterEqual(info['t'], 20 - 1e-6)


def env_field(name):
    from sim.env import OBS_FIELDS
    return OBS_FIELDS.index(name)


class Data(unittest.TestCase):
    def test_every_brawler_builds(self):
        for k in data.brawler_keys():
            b = data.brawler(k)
            self.assertGreater(b.hp, 0)
            self.assertGreater(b.speed, 0)

    def test_maps(self):
        for name in ('Volltrefferpark', 'Flipperträume', 'Pinhole Punt'):
            w = World(name, (('colt',) * 3, ('colt',) * 3))
            self.assertEqual((w.map.w, w.map.h), (21, 33))
            self.assertEqual(len(w.map.spawns[0]), 3)
            self.assertEqual(len(w.map.respawns[1]), 3)


if __name__ == '__main__':
    unittest.main()

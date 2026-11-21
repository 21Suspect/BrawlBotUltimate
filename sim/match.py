"""Run one simulated match between two decision layers (used by tools/sim_match.py, tools/sim_render.py and the tests).

    res = run_match('Volltrefferpark', ('v2', 'v1'), (['colt', 'bull', 'poco'], ['shelly', 'piper', 'trunk']), seed=3)

'blue' = side A (layers[0], brawlers[0]), 'red' = side B. swap=True puts blue at the top (world team 1) to cancel map/side bias."""
import random
import time

from . import rules as R
from .observe import Controller, TerrainCache
from .world import World


def run_match(map_name, layers=('v2', 'v1'), brawlers=(('colt', 'bull', 'poco'), ('colt', 'bull', 'poco')), seed=0, swap=False,
              decide_every=2, latency_ticks=2, owner_labels='perception', walls='all', world=None, on_tick=None, max_s=None,
              bush_mask=False):
    """Returns dict(winner='blue'|'red'|None, score=(blue, red), t, stats per side, ...). on_tick(world, controllers) is called each tick."""
    random.seed(seed)                                   # planners use the global random module (strafe timing)
    teams = (list(brawlers[1]), list(brawlers[0])) if swap else (list(brawlers[0]), list(brawlers[1]))
    if world is None:
        world = World(map_name, teams, seed=seed)
    else:
        world.team_keys = [teams[0], teams[1]]
        world.reset(seed)
    side_of_team = {0: 'red' if swap else 'blue', 1: 'blue' if swap else 'red'}
    layer_of_side = dict(blue=layers[0], red=layers[1])
    cache = {0: TerrainCache(world, walls, bush_mask), 1: None}
    cache[1] = cache[0]
    ctls = [Controller(world, p.pid, layer_of_side[side_of_team[p.team]], decide_every=decide_every, latency_ticks=latency_ticks,
                       owner_labels=owner_labels, walls=walls, terrain_cache=cache[p.team], bush_mask=bush_mask) for p in world.players]
    t0 = time.perf_counter()
    limit = max_s or (R.MATCH_MAX_S + 60)
    errors = 0
    while not world.done and world.t < limit:
        acts = {}
        for c in ctls:
            try:
                acts[c.pid] = c.act()
            except Exception:
                errors += 1
                if errors <= 1:
                    raise
        world.step(acts)
        if on_tick is not None:
            on_tick(world, ctls)
    wall = time.perf_counter() - t0
    stats = {'blue': _side_stats(world, [p for p in world.players if side_of_team[p.team] == 'blue']),
             'red': _side_stats(world, [p for p in world.players if side_of_team[p.team] == 'red'])}
    sc = {side_of_team[0]: world.score[0], side_of_team[1]: world.score[1]}
    winner = None if world.winner is None else side_of_team[world.winner]
    return dict(winner=winner, score=(sc['blue'], sc['red']), t=world.t, sim_s=world.wall_t, wall_s=wall, stats=stats, seed=seed, swap=swap,
                map=world.map.id, goals=[(t, side_of_team[team], pid) for t, team, pid in world.goals],
                decisions=sum(c.n_decide for c in ctls), brawlers=dict(blue=list(brawlers[0]), red=list(brawlers[1])))


def _side_stats(world, players):
    keys = ('goals', 'assists', 'takedowns', 'deaths', 'damage', 'damage_taken', 'heal', 'ball_ticks', 'shots', 'hits', 'kicks', 'passes',
            'supers', 'gadgets', 'pickups')
    out = {k: sum(p.stats[k] for p in players) for k in keys}
    out['ball_s'] = out.pop('ball_ticks') * R.DT
    return out

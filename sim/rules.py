"""Brawl Ball rules and global constants for the simulator, each with its source.

`exact`: read from data/game (file noted). `est`: documented estimate (game code, not in the tables) - see sim/README.md.
Values that the data agent may add later (data/game/rules.json) override the estimates here when present."""
from . import data

TICK_HZ = 20                                   # exact: units.json ticks_per_second (50 ms logic tick)
DT = 1.0 / TICK_HZ

_mode = data.brawl_ball().get('mode', {})
_ball = data.brawl_ball().get('ball', {})
_rules = data.load('rules') or {}              # optional file from the data agent (additive); used when present


def _r(key, default):
    """rules.json override (flat key or nested under 'brawl_ball'), else the default."""
    v = _rules.get(key, (_rules.get('brawl_ball') or {}).get(key) if isinstance(_rules.get('brawl_ball'), dict) else None)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else default


TEAM_SIZE = int(_mode.get('team_size', 3))                 # exact: brawl_ball.json mode.team_size
SCORE_TO_WIN = int(_mode.get('max_score', 2))              # exact: mode.max_score
RESPAWN_S = float(_mode.get('respawn_seconds', 7))         # exact: mode.respawn_seconds
REGULATION_S = float(_r('regulation_s', 150.0))            # est/brief: 2:30 match clock
MATCH_MAX_S = float(_mode.get('battle_ticks', 210))        # exact value, interpretation est: BattleTicks=210 -> 2:30 + 1:00 overtime cap
GOLDEN_GOAL = bool(_mode.get('golden_goal', True))         # exact: mode.golden_goal (overtime: first goal wins)
CARRIER_CAN_ATTACK = bool(_mode.get('allow_attack_while_carrying', False))   # exact: carrier's attack = kick

BALL_RADIUS = float(_ball.get('collision_radius_tiles', .4))                    # exact
KICK_RANGE = float((_ball.get('kick') or {}).get('range_tiles', 8.0))          # exact
SUPER_KICK_RANGE = float((_ball.get('super_kick') or {}).get('range_tiles', 12.0))   # exact
BALL_SPEED = float(((_ball.get('kick') or {}).get('projectiles') or [{}])[0].get('speed_tiles_s', 8.33))   # exact
KICK_COOLDOWN_S = .25                          # exact: DummySkillForLaserBall cooldown_ms 250
BALL_ROLL_TAU = .06                            # est: after the kick distance the ball rolls out with this time constant (~0.5 tile)
BALL_STOP_SPEED = .3                           # est: tiles/s below which a rolling ball stops
REPICK_S = .5                                  # est: the kicker cannot catch his own kick for this long
PICKUP_DIST = None                             # None = carrier radius + ball radius (touch)
KICKOFF_PAUSE_S = float(_r('kickoff_pause_s', 3.0))      # est: freeze after a goal (celebration) before the kickoff
GOAL_LINE_INSET = .5                           # est: ball centre this far past the outer edge of the goal-mouth row = goal

SPAWN_PROTECTION_S = 60 / TICK_HZ              # exact: status_effects_logic SpawnProtection DurationTicks 60, cancelled on attack/gadget
REGEN_DELAY_S = float(_r('regen_delay_s', 3.0))          # est: no healing until 3 s without attacking or taking damage
REGEN_FRAC_S = float(_r('regen_frac_per_s', .13))        # est: then 13 % of max hp per second
SUPER_CHARGE_POINTS = float(_r('super_charge_points', 4000.0))   # est: super is full after damage_p1 * UltiChargeMul/100 sums to this
                                               #      (DamageForUlti/UltiChargeMul are exact; the 4000 full-bar constant is code-side)
REVEAL_DIST = float(_r('bush_reveal_tiles', 2.0))        # est: an enemy in a bush is visible to a team that has a brawler this close
REVEAL_ATTACK_S = 1.0                          # est: attacking from a bush reveals for this long
REVEAL_HIT_S = .5                              # est: taking damage in a bush reveals for this long
HYPERCHARGE = False                            # not simulated ('hyper' button = no-op)

GADGET_USES = 3                                # est: gadget charges per match
SLOW_FACTOR = .3                               # est: generic slow (status effects named *Slow*) = -30 % speed
STUN_S = .5                                    # est: generic stun of knockback effects
KNOCKBACK_TILES = 2.0                          # est: generic knockback distance (gadget/super kind 'knockback' without data)
SHIELD_FRAC = .3                               # est: generic shield = 30 % damage reduction
SHIELD_S = 3.0
HEAL_FRAC = .3                                 # est: generic heal = 30 % of max hp
AREA_TICK_S = .5                               # est: damage-over-time areas apply every 0.5 s
DASH_HIT_RADIUS = .9                           # est: a dash/charge hits enemies within this distance of the path


def goal_scored(m, bx, by):
    """Team that scores (0 = bottom team attacking the top goal, 1 = top team) if the ball centre (bx, by) is in a goal, else None.
    m: world.MapGrid (goal geometry from brawl_ball.json: pocket_cols, mouth_row)."""
    for side, team in (('top', 0), ('bottom', 1)):
        g = m.goals.get(side)
        if not g:
            continue
        c0, c1 = g['pocket_cols']
        if not (c0 <= bx < c1 + 1):
            continue
        if side == 'top' and by < g['mouth_row'] + 1 - GOAL_LINE_INSET:
            return team
        if side == 'bottom' and by > g['mouth_row'] + GOAL_LINE_INSET:
            return team
    return None


def match_result(score, t):
    """(done, winner) for score (team0, team1) at match time t (s). winner: 0, 1 or None (draw / still running)."""
    a, b = score
    if a >= SCORE_TO_WIN or b >= SCORE_TO_WIN:
        return True, 0 if a > b else 1
    if t >= REGULATION_S:
        if a != b:
            return True, 0 if a > b else 1
        if not GOLDEN_GOAL or t >= MATCH_MAX_S:
            return True, None
    return False, None


def in_overtime(score, t):
    return t >= REGULATION_S and score[0] == score[1]

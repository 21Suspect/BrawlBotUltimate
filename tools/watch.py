"""Live match watcher: polls the running app (control 'live', 2x per second) and prints one line per EVENT - for a human or for Claude's
Monitor tool - plus a short status line every 10 s of battle. Everything is also saved to logs/live/watch-<date>.jsonl.

  .venv/bin/python tools/watch.py                 # until stopped
  .venv/bin/python tools/watch.py --status 5      # status line every 5 s

Events: START (match recognised: brawler, planner, map) / END (summary: length, plans, health, aim) / NO-START (our brawler is on screen but
the bot has not started the match for > 2.5 s) / IDLE (in a match, no movement command for > 3 s) / STUCK (moving command, no motion for
> 3 s) / LOST-ME (> 2 s without our brawler) / APP-DOWN (no answer from the app)."""
import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
import control  # noqa: E402


def say(msg):
    print(time.strftime('%H:%M:%S ') + msg, flush=True)


def shot(tag):
    """Save the app's current frame (control 'shot') so the problem can be looked at; returns the path or ''."""
    try:
        path = str(ROOT / 'logs' / 'live' / f"{time.strftime('%H%M%S')}-{tag}.jpg")
        r = control.send({'cmd': 'shot', 'path': path}, timeout=5)
        return r.get('path', '') if r.get('ok') else ''
    except Exception:
        return ''


END_AFTER_S = 12.0                 # no battle this long = match over (goal pauses / kick-off resets are shorter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--status', type=float, default=10.0)
    ap.add_argument('--every', type=float, default=.5)
    a = ap.parse_args()
    out_dir = ROOT / 'logs' / 'live'
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / f"watch-{time.strftime('%Y%m%d')}.jsonl", 'a')
    battle, t_start, last_status = False, None, 0.0
    no_battle_since, idle_since, still_since, lost_since, flagged = None, None, None, None, set()
    plans, hps, me_pos = collections.Counter(), [], collections.deque(maxlen=12)
    down = 0
    while True:
        now = time.time()
        try:
            s = control.send({'cmd': 'live'}, timeout=5)
            if down:
                say(f'APP-UP again after {down} failed polls')
            down = 0
        except Exception as exc:
            down += 1
            if down in (4, 40):
                say(f'APP-DOWN no answer from the app ({type(exc).__name__})')
            time.sleep(1.0)
            continue
        log.write(json.dumps(s, default=str) + '\n')
        bot = s.get('bot') or {}
        dec = bot.get('decision') or {}
        ctx = dec.get('ctx') or {}
        me = s.get('me')
        if s.get('battle') and not battle:
            battle, t_start = True, now
            plans.clear(), hps.clear(), me_pos.clear(), flagged.clear()
            say(f"START brawler={bot.get('brawler')} planner={bot.get('planner')} map={s.get('maploc')} game={bot.get('game_id')}")
        elif not s.get('battle') and battle:
            if no_battle_since is None:
                no_battle_since = now
            if now - no_battle_since > END_AFTER_S:          # a goal pause (kick-off reset) is shorter
                battle = False
                dur = now - t_start - END_AFTER_S
                top = ', '.join(f'{k} {v * 100 // max(1, sum(plans.values()))}%' for k, v in plans.most_common(5))
                aim = bot.get('aim') or {}
                say(f"END after {dur:.0f}s planner={bot.get('planner')} deaths={bot.get('deaths')} stuck={bot.get('stuck')} "
                    f"hp_avg={sum(hps) / len(hps) if hps else 0:.2f} plans: {top} | aim shots={aim.get('shots')} checked={aim.get('checked')} "
                    f"hits={aim.get('hits')} kappa={aim.get('kappa')} presses={bot.get('presses')}")
        if s.get('battle'):
            no_battle_since = None
        if not s.get('battle'):
            hint = s.get('me_hint_age')
            if bot.get('on') and hint is not None and hint < 1.5 and s.get('screen') not in ('lobby', 'result', 'result_rewards'):
                if 'nostart' not in flagged:
                    flagged.add('nostart')
                    no_start_t = now
                elif now - no_start_t > 2.5 and 'nostart_said' not in flagged:
                    flagged.add('nostart_said')
                    say(f"NO-START our brawler is on screen (model) but the match is not started (screen={s.get('screen')}, bot={bot.get('status')}) {shot('nostart')}")
            else:
                flagged.discard('nostart')
                flagged.discard('nostart_said')
            time.sleep(a.every)
            continue
        why = dec.get('why')
        if why:
            plans[why] += 1
        if s.get('hp') is not None:
            hps.append(s['hp'])
        # lost me
        if not me:
            lost_since = lost_since or now
            if now - lost_since > 2.0 and 'lost' not in flagged:
                flagged.add('lost')
                say(f"LOST-ME no own brawler for > 2 s {shot('lost')}")
        else:
            lost_since = None
            flagged.discard('lost')
            me_pos.append((now, me['x'], me['y'], s.get('cam') or (0, 0)))
        mv = dec.get('move')
        moving_cmd = bool(mv) and math.hypot(*mv) > 1e-3
        if not moving_cmd and bot.get('on'):
            idle_since = idle_since or now
            if now - idle_since > 3.0 and 'idle' not in flagged:
                flagged.add('idle')
                say(f"IDLE no movement command for > 3 s (plan={why}, status={bot.get('status')}) {shot('idle')}")
        else:
            idle_since = None
            flagged.discard('idle')
        if moving_cmd and len(me_pos) >= 6:
            (t0, x0, y0, c0), (t1, x1, y1, c1) = me_pos[0], me_pos[-1]
            moved = math.hypot((x1 * 1448 - c1[0]) - (x0 * 1448 - c0[0]), (y1 * 664 - c1[1]) - (y0 * 664 - c0[1]))
            if t1 - t0 > 2.5 and moved < 12:
                still_since = still_since or now
                if 'still' not in flagged:
                    flagged.add('still')
                    say(f"STUCK moving command but no motion for {t1 - t0:.1f}s (plan={why}) {shot('stuck')}")
            else:
                still_since = None
                flagged.discard('still')
        if now - last_status >= a.status:
            last_status = now
            b = s.get('ball') or {}
            say(f"status t={now - t_start:.0f}s plan={ctx.get('plan') or why} hp={s.get('hp') if s.get('hp') is None else round(s['hp'], 2)} "
                f"E={len(s.get('enemies') or [])} M={len(s.get('mates') or [])} ball={b.get('state')}/{b.get('owner')} "
                f"aim_p={dec.get('aim_p')} thr={dec.get('aim_thr')} ammo={ctx.get('ammo')} U={ctx.get('U')}")
        time.sleep(a.every)


if __name__ == '__main__':
    main()

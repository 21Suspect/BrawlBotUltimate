"""Kampf bewerten: aus einer Aufzeichnung (logs/replays/*.jsonl.gz) einen Bericht mit Kennzahlen und auffälligen Stellen machen.

  .venv/bin/python tools/judge.py                                # letzte Aufzeichnung
  .venv/bin/python tools/judge.py logs/replays/20261119-1830.jsonl.gz [--json] [--all-flags]
  .venv/bin/python tools/judge.py --last 10 --summary            # Kennzahlen der letzten 10 Aufzeichnungen zusammen

Kennzahlen
  Zeitanteile je Aktion, Schüsse (auto/manuell/Pass/Ball), verschwendete Schüsse (kein Gegner in Reichweite), geschätzte Treffer
  (Gegner-Lebensbalken sinkt innerhalb 0,8 s nach dem Schuss), Reaktionszeit (Gegner kommt in Reichweite -> erster Schuss),
  erlittener Schaden je Aktion, Zappeln, Festhängen, Verzögerung Bild -> Entscheidung.
Auffällige Stellen (mit Zeit und dem nächsten Schlüsselbild aus logs/replays/<game_id>/):
  low_hp_push      wenig Leben, läuft trotzdem auf einen nahen Gegner zu
  carry_into_enemy mit Ball direkt in einen Gegner
  hit_while_passive Schaden genommen, während der Bot nicht kämpft/flieht (Ball holen, begleiten, suchen)
  flip_flop        >= 4 Aktionswechsel in 2 s
  idle             >= 1,5 s ohne Laufbefehl
  stuck            Festhänge-Erkennung hat ausgelöst
  death            Figur > 2 s verschwunden (mit Lage der letzten 3 s)
  slow             Bild -> Entscheidung > 150 ms"""
import argparse
import collections
import glob
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))
import ranges                     # noqa: E402
import replay_metrics             # noqa: E402
import strategy                   # noqa: E402

PASSIVE = ('ball', 'begleiten', 'suche', 'zuletzt')


def _d(a, b):
    return math.hypot(*strategy.tile_vec(a, b))


def judge(path):
    meta, rows = replay_metrics.load_rows(path)
    meta = meta or {}
    rng = ranges.attack_range(meta.get('brawler'))
    rep = dict(file=Path(path).name, brawler=meta.get('brawler'), game_id=meta.get('game_id'), range=rng, ticks=len(rows))
    if len(rows) < 3:
        return rep, []
    flags = []
    act_t = collections.Counter()
    shots = collections.Counter()
    wasted = 0
    dmg_by = collections.Counter()
    lat = [r['lat'] for r in rows if r.get('lat') is not None]
    react = []
    in_range_since = None
    pending_shots = []                                               # (t, Ziel-id, hp davor)
    hits = misses = 0
    switches = collections.deque()
    last_move_t = rows[0]['t']
    push_since = None
    for i, (a, b) in enumerate(zip(rows, rows[1:])):
        dt = b['t'] - a['t']
        if not (0 < dt < .5):
            if dt >= 2.0:
                flags.append(dict(t=a['t'], kind='death', note=_death_note(rows, i)))
            continue
        tr, d = b['tr'], b.get('d') or {}
        why = (d.get('why') or '').split(' ')[0]
        act_t[why] += dt
        me = tr.get('me')
        en = [e for e in tr.get('enemies') or [] if not e.get('stale')]
        near = min((_d(me, e) for e in en), default=99.0) if me else 99.0
        # Schüsse
        if b.get('shot'):
            shots[b['shot']] += 1
            if b['shot'] in ('auto', 'manual') and near > rng * 1.05:
                wasted += 1
            tgt = min(en, key=lambda e: _d(me, e), default=None) if me else None
            if tgt is not None and tgt.get('id') is not None and tgt.get('hp') is not None and b['shot'] in ('auto', 'manual'):
                pending_shots.append((b['t'], tgt['id'], tgt['hp']))
        for ps in list(pending_shots):
            e = next((e for e in en if e.get('id') == ps[1]), None)
            if e is not None and e.get('hp') is not None and e['hp'] < ps[2] - .04:
                hits += 1
                pending_shots.remove(ps)
            elif b['t'] - ps[0] > .8:
                misses += 1
                pending_shots.remove(ps)
        # Reaktion: Gegner kommt in Reichweite -> erster Schuss
        if near <= rng:
            if in_range_since is None:
                in_range_since = b['t']
            if b.get('shot') and in_range_since is not None and in_range_since >= 0:
                react.append(b['t'] - in_range_since)
                in_range_since = -1.0                               # bis der Gegner wieder aus der Reichweite ist
        else:
            in_range_since = None
        # Schaden
        ha, hb = a['tr'].get('hp'), tr.get('hp')
        if ha is not None and hb is not None and hb < ha - .03:
            dmg_by[why] += ha - hb
            if why in PASSIVE and near < rng + 2:
                flags.append(dict(t=b['t'], kind='hit_while_passive', note=f'{why}, -{(ha - hb) * 100:.0f} % Leben, Gegner {near:.1f} Kacheln'))
        # wenig Leben und trotzdem drauf zu
        ctx = d.get('ctx') or {}
        mv = d.get('move')
        hp_flee = ctx.get('hp_flee', .35)
        if me and en and mv and hb is not None and hb < hp_flee and near < 6:
            e = min(en, key=lambda e: _d(me, e))
            v = strategy.tile_vec(me, e)
            n1, n2 = math.hypot(*v), math.hypot(*mv)
            if n1 > 0 and n2 > 0 and (v[0] * mv[0] + v[1] * mv[1]) / (n1 * n2) > .5:
                push_since = push_since if push_since is not None else b['t']
                if b['t'] - push_since > .5 and not (flags and flags[-1]['kind'] == 'low_hp_push' and b['t'] - flags[-1]['t'] < 3):
                    flags.append(dict(t=b['t'], kind='low_hp_push', note=f'Leben {hb * 100:.0f} %, Gegner {near:.1f} Kacheln, Aktion {why}'))
            else:
                push_since = None
        else:
            push_since = None
        if d.get('carry') and me and mv:
            for e in en:
                v = strategy.tile_vec(me, e)
                n1, n2 = math.hypot(*v), math.hypot(*mv)
                if n1 < 2.5 and n2 > 0 and (v[0] * mv[0] + v[1] * mv[1]) / (max(n1, 1e-6) * n2) > .7:
                    if not (flags and flags[-1]['kind'] == 'carry_into_enemy' and b['t'] - flags[-1]['t'] < 3):
                        flags.append(dict(t=b['t'], kind='carry_into_enemy', note=f'Gegner {n1:.1f} Kacheln voraus'))
                    break
        # Zappeln
        if why != (a.get('d') or {}).get('why', '').split(' ')[0]:
            switches.append(b['t'])
            while switches and b['t'] - switches[0] > 2.0:
                switches.popleft()
            if len(switches) >= 4 and not (flags and flags[-1]['kind'] == 'flip_flop' and b['t'] - flags[-1]['t'] < 2):
                flags.append(dict(t=b['t'], kind='flip_flop', note='4 Aktionswechsel in 2 s'))
        # Stillstand
        if mv:
            last_move_t = b['t']
        elif b['t'] - last_move_t > 1.5 and not (flags and flags[-1]['kind'] == 'idle' and b['t'] - flags[-1]['t'] < 3):
            flags.append(dict(t=b['t'], kind='idle', note='kein Laufbefehl seit 1,5 s'))
        if b.get('stuck'):
            flags.append(dict(t=b['t'], kind='stuck', note=f'Aktion {why}'))
        if b.get('lat') is not None and b['lat'] > 150:
            flags.append(dict(t=b['t'], kind='slow', note=f'{b["lat"]} ms'))
    total = sum(act_t.values()) or 1.0
    rep.update(seconds=round(total, 1),
               actions={k: round(100 * v / total, 1) for k, v in act_t.most_common()},
               shots=dict(shots), wasted_shots=wasted, hit_rate=None if hits + misses == 0 else round(hits / (hits + misses), 2),
               hits=hits, misses=misses,
               reaction_s=None if not react else round(sorted(react)[len(react) // 2], 2),
               damage_taken={k: round(v, 2) for k, v in dmg_by.most_common()},
               latency_ms=None if not lat else dict(median=sorted(lat)[len(lat) // 2], p90=sorted(lat)[int(.9 * len(lat))]),
               flags=dict(collections.Counter(f['kind'] for f in flags)))
    kf = _keyframes(meta.get('game_id'))
    for f in flags:
        f['frame'] = _nearest(kf, f['t'])
    return rep, flags


def _death_note(rows, i):
    t = rows[i]['t']
    win = [r for r in rows[:i + 1] if t - r['t'] <= 3.0]
    hp = [r['tr'].get('hp') for r in win if r['tr'].get('hp') is not None]
    acts = collections.Counter((r.get('d') or {}).get('why', '').split(' ')[0] for r in win)
    ne = max((len(r['tr'].get('enemies') or []) for r in win), default=0)
    return f'letzte 3 s: Leben {hp[0] * 100:.0f}->{hp[-1] * 100:.0f} %, bis zu {ne} Gegner, Aktionen {dict(acts)}' if hp else f'Aktionen {dict(acts)}'


def _keyframes(game_id):
    if not game_id:
        return []
    out = []
    for p in sorted((ROOT / 'logs' / 'replays' / str(game_id)).glob('*.jpg')):
        try:
            out.append((float(p.name.split('_')[0]), str(p.relative_to(ROOT))))
        except ValueError:
            pass
    return out


def _nearest(kf, t):
    if not kf:
        return None
    return min(kf, key=lambda k: abs(k[0] - t))[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='*')
    ap.add_argument('--last', type=int, default=1)
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--summary', action='store_true', help='nur zusammengefasste Kennzahlen')
    ap.add_argument('--all-flags', action='store_true')
    a = ap.parse_args(argv)
    files = a.files or sorted(glob.glob(str(ROOT / 'logs' / 'replays' / '*.jsonl*')))[-a.last:]
    reports = []
    for f in files:
        rep, flags = judge(f)
        reports.append((rep, flags))
    if a.json:
        print(json.dumps([dict(r, flag_list=fl) for r, fl in reports], indent=1, ensure_ascii=False))
        return reports
    if a.summary:
        agg = collections.Counter()
        for r, _fl in reports:
            for k, v in (r.get('flags') or {}).items():
                agg['flag_' + k] += v
            agg['seconds'] += r.get('seconds') or 0
            agg['hits'] += r.get('hits') or 0
            agg['misses'] += r.get('misses') or 0
            agg['wasted'] += r.get('wasted_shots') or 0
            agg['shots'] += sum((r.get('shots') or {}).values())
        mins = max(agg['seconds'] / 60, 1e-6)
        print(f'{len(reports)} Aufzeichnungen, {mins:.1f} min')
        print(f"  Treffer ~{agg['hits']}/{agg['hits'] + agg['misses']}  verschwendete Schüsse {agg['wasted']}/{agg['shots']}")
        for k, v in sorted(agg.items()):
            if k.startswith('flag_'):
                print(f'  {k[5:]:18s} {v / mins:.2f} pro Minute')
        return reports
    for rep, flags in reports:
        print(f"== {rep['file']}  Brawler {rep.get('brawler')}  Reichweite {rep.get('range')}  {rep.get('seconds')} s")
        for k in ('actions', 'shots', 'wasted_shots', 'hit_rate', 'reaction_s', 'damage_taken', 'latency_ms', 'flags'):
            print(f'  {k:14s} {rep.get(k)}')
        show = flags if a.all_flags else flags[:25]
        for f in show:
            print(f"  {f['t']:7.2f}s  {f['kind']:18s} {f['note']}" + (f"  [{f['frame']}]" if f.get('frame') else ''))
        if len(flags) > len(show):
            print(f'  … {len(flags) - len(show)} weitere (--all-flags)')
    return reports


if __name__ == '__main__':
    main()

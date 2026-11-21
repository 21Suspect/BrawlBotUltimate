"""Live-Daten der laufenden App lesen (statt Bildschirmaufnahme): Wahrnehmung, Ball, Bot-Entscheidung, Zeiten.

  .venv/bin/python tools/live.py                 # einmal, lesbar
  .venv/bin/python tools/live.py --watch 30      # 30 s lang 4x/s, kompakte Zeilen
  .venv/bin/python tools/live.py --watch 120 --save logs/live/run1.jsonl   # zusätzlich alles als JSON-Zeilen sichern
  .venv/bin/python tools/live.py --summary logs/live/run1.jsonl           # Auswertung einer gesicherten Aufnahme"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import control  # noqa: E402


def line(s):
    if not s.get('battle'):
        return f"{s.get('screen')}  bot={s['bot']['status']}"
    me, b, d = s.get('me'), s.get('ball'), (s['bot'].get('decision') or {})
    en = ' '.join(f"E{e.get('id')}({e['x']:.2f},{e['y']:.2f} hp{(e.get('hp') or 0):.1f}{' S' if e.get('spawn') else ''}{' st' if e.get('stale') else ''})" for e in s['enemies'])
    ma = ' '.join(f"M{m.get('id')}({m['x']:.2f},{m['y']:.2f})" for m in s['mates'])
    ball = f"ball {b['state']}/{b.get('owner')}/{'free' if b.get('free') else 'held' if b.get('free') is False else '?'} ({b['x']:.2f},{b['y']:.2f})" if b else 'ball -'
    lat = '' if s.get('frame_t') is None else f" lag{(s['t'] - s['frame_t']) * 1000:.0f}ms"
    return (f"hp{(s.get('hp') or 0):.2f} me({me['x']:.2f},{me['y']:.2f}) | {en} | {ma} | {ball} | {d.get('why')} "
            f"carry={d.get('carry')} | {s['analysis_hz']}Hz {s['analysis_ms']}ms{lat}") if me else 'tot/kein Spieler'


def summary(path):
    rows = [json.loads(l) for l in open(path)]
    bat = [r for r in rows if r.get('battle')]
    c = collections.Counter()
    for r in bat:
        c['me'] += bool(r.get('me'))
        b = r.get('ball')
        c['ball_' + (b['state'] if b else 'none')] += 1
        c['why_' + str(((r['bot'].get('decision') or {}).get('why') or '').split(' ')[0])] += 1
    print(f'{len(rows)} Proben, {len(bat)} im Kampf')
    for k, v in sorted(c.items()):
        print(f'  {k:22s} {100.0 * v / max(1, len(bat)):5.1f} %')
    if bat:
        print('  Analyse Hz (Median)', sorted(r['analysis_hz'] for r in bat)[len(bat) // 2], ' ms', sorted(r['analysis_ms'] for r in bat)[len(bat) // 2])
        print('  Ballwechsel', bat[-1]['ball_switches'] - bat[0]['ball_switches'], ' verworfen', bat[-1]['dropped'], ' Sammlung', bat[-1]['hardcases'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--watch', type=float, default=0)
    ap.add_argument('--hz', type=float, default=4)
    ap.add_argument('--save')
    ap.add_argument('--summary')
    a = ap.parse_args()
    if a.summary:
        return summary(a.summary)
    if not a.watch:
        print(json.dumps(control.send({'cmd': 'live'}, timeout=5), indent=1, ensure_ascii=False, default=str))
        return
    out = open(a.save, 'a') if a.save else None
    if out:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
    end = time.time() + a.watch
    while time.time() < end:
        try:
            s = control.send({'cmd': 'live'}, timeout=5)
        except OSError as exc:
            print('App nicht erreichbar:', exc)
            time.sleep(1)
            continue
        print(time.strftime('%H:%M:%S'), line(s), flush=True)
        if out:
            out.write(json.dumps(s, default=str) + '\n')
            out.flush()
        time.sleep(1.0 / a.hz)


if __name__ == '__main__':
    main()

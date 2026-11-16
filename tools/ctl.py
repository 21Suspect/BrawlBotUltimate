"""Befehle an die laufende App, mit Wartezeiten und Schnappschüssen (Entwicklungshilfe).
Beispiel: .venv/bin/python tools/ctl.py tap:.097:.452 wait:2.5 shot:brawlers drag:.8:.5:.3:.5 wait:1 shot:b2
Schnappschüsse landen in logs/shots/<name>.jpg; 'state' gibt den erkannten Bildschirm aus."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import control

shots = Path(__file__).resolve().parent.parent / 'logs' / 'shots'
shots.mkdir(parents=True, exist_ok=True)
for item in sys.argv[1:]:
    op, *a = item.split(':')
    if op == 'wait':
        time.sleep(float(a[0]))
    elif op == 'tap':
        control.send({'cmd': 'tap', 'x': float(a[0]), 'y': float(a[1])})
    elif op == 'drag':
        control.send({'cmd': 'drag', 'x': float(a[0]), 'y': float(a[1]), 'x2': float(a[2]), 'y2': float(a[3]),
                      'duration': float(a[4]) if len(a) > 4 else .5})
    elif op == 'type':
        control.send({'cmd': 'type', 'text': a[0].replace('\\n', '\n')})
    elif op == 'shot':
        print('shot', control.send({'cmd': 'shot', 'path': str(shots / f'{a[0]}.jpg')}).get('path'), flush=True)
    elif op in ('mode', 'brawler', 'lowest', 'lobby', 'testmatch', 'quit', 'leavetest'):
        print(op, control.send({'cmd': op, 'name': a[0] if a else '', 'tab': a[1] if len(a) > 1 else None}, timeout=170), flush=True)
    elif op in ('move', 'shoot', 'aim'):
        control.send({'cmd': op, 'dx': float(a[0]), 'dy': float(a[1])})
    elif op in ('stop', 'tapshot', 'aimoff', 'gadget', 'super', 'hyper', 'release'):
        control.send({'cmd': op})
    elif op == 'state':
        r = control.send({'cmd': 'state'})
        print('state', r.get('screen'), flush=True)

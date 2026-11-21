"""Bildschirm-Erkennung um eigene Schnappschüsse erweitern (z. B. ein anderes Konto/anderer Brawler im Hauptmenü sieht anders aus).

  .venv/bin/python tools/ctl.py shot:mein_menue                     # Schnappschuss vom iPhone
  .venv/bin/python tools/add_screen_ref.py logs/shots/mein_menue.jpg lobby
  .venv/bin/python tools/add_screen_ref.py --list

Klassen: siehe screens.NAMES (lobby, brawlers, events, result, searching, …). Schreibt src/screen_refs.npz (die laufende App lädt sie beim nächsten Start)."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import screens  # noqa: E402


def add(path, cls):
    img = cv2.imread(str(path))
    if img is None:
        sys.exit(f'Bild nicht lesbar: {path}')
    d = dict(np.load(screens.REFS, allow_pickle=False))
    classes = [str(c) for c in d['classes']]
    if cls not in classes:
        if cls not in screens.NAMES:
            sys.exit(f'unbekannte Klasse {cls!r}; bekannt: {", ".join(screens.NAMES)}')
        classes.append(cls)
    f = screens.feature(img)
    d['X'] = np.vstack([d['X'], f[None].astype(d['X'].dtype)])
    d['y'] = np.append(d['y'], classes.index(cls)).astype(d['y'].dtype)
    d['classes'] = np.array(classes)
    np.savez_compressed(screens.REFS, **d)
    print(f'{path} -> {cls}; jetzt {len(d["y"])} Referenzen. Prüfung:', screens.ScreenClassifier().classify(img))


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] == '--list':
        print(', '.join(f'{k} ({v})' for k, v in screens.NAMES.items()))
    elif len(sys.argv) == 3:
        add(sys.argv[1], sys.argv[2])
    else:
        print(__doc__)

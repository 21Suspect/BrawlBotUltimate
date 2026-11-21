"""Farbbereich für einen neuen Kartenstil messen (z. B. Wüsten-Büsche) und in src/palettes.json eintragen.

  .venv/bin/python tools/calibrate_colors.py logs/shots/wueste.jpg --box 400 200 470 260 --name bush desert          # nur anzeigen
  .venv/bin/python tools/calibrate_colors.py logs/shots/wueste.jpg --box 400 200 470 260 --name bush desert --add    # eintragen

--box: Rechteck in Bildpunkten des Schnappschusses (ctl.py shot:name, 1448x664), das nur die Objektart zeigt (z. B. mitten im Busch).
Bereich = 3.-97. Perzentil je Kanal, etwas erweitert. Danach mit --check prüfen, wie viel vom Bild getroffen wird."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PAL = ROOT / 'src' / 'palettes.json'


def measure(img, box, pad=(3, 20, 20)):
    x0, y0, x1, y1 = box
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lo = np.percentile(hsv, 3, axis=0) - pad
    hi = np.percentile(hsv, 97, axis=0) + pad
    lo, hi = np.clip(lo, 0, [180, 255, 255]).astype(int).tolist(), np.clip(hi, 0, [180, 255, 255]).astype(int).tolist()
    return lo, hi


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('image')
    ap.add_argument('--box', nargs=4, type=int, required=True)
    ap.add_argument('--name', nargs=2, required=True, metavar=('ART', 'STIL'))
    ap.add_argument('--add', action='store_true')
    a = ap.parse_args(argv)
    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f'Bild nicht lesbar: {a.image}')
    lo, hi = measure(img, a.box)
    hit = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), tuple(lo), tuple(hi))
    print(f'{a.name[0]}/{a.name[1]}: lo={lo} hi={hi}  trifft {100 * (hit > 0).mean():.1f} % des Bildes')
    out = Path(a.image).with_suffix('.mask.jpg')
    cv2.imwrite(str(out), cv2.addWeighted(img, .5, cv2.cvtColor(hit, cv2.COLOR_GRAY2BGR), .5, 0))
    print('Kontrollbild:', out)
    if a.add:
        d = json.loads(PAL.read_text())
        d.setdefault(a.name[0], {})[a.name[1]] = [lo, hi]
        PAL.write_text(json.dumps(d, indent=1, ensure_ascii=False))
        print('eingetragen in', PAL)


if __name__ == '__main__':
    main()

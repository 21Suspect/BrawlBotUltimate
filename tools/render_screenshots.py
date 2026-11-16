"""Erzeugt die README-Bilder ohne iPhone: (1) Erkennungs-Overlay auf einem gespeicherten Kampfbild, (2) das Bot-Fenster.

  .venv/bin/python tools/render_screenshots.py [kampfbild.jpg] [ausgabeordner]

(1) nutzt dieselben Erkenner wie die App (tracker, scene, pathing, ranges) und zeichnet im Stil des Live-Overlays: Mauern, Tonnen,
Figuren mit Trefferoval, Wege mit Abständen in Kacheln, Reichweite, Ball, Sicherheit/Leben. (2) baut das echte Cocoa-Fenster
(botui.BotPanel) mit einer Attrappe der App und fotografiert es (nur macOS, mit .venv)."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

import cv2                                                         # noqa: E402
import numpy as np                                                 # noqa: E402

import pathing                                                     # noqa: E402
import ranges                                                      # noqa: E402
import scene                                                       # noqa: E402
import tracker                                                     # noqa: E402

S = 2                                                              # Ausgabe in doppelter Auflösung
FIG_COL = {'me': (0, 255, 0), 'mates': (255, 160, 0), 'enemies': (0, 0, 255)}      # BGR wie tracker.COLORS
LABEL = {'me': 'Ich', 'mates': 'Team', 'enemies': 'Gegner'}


def analyse(img, brawler='Bull'):
    """Wie viewer.update_tracks: Tracker (2 Bilder = Kampf an), Gelände, Ball, Abstände, Wege, Leben, Sicherheit."""
    h, w = img.shape[:2]
    tk = tracker.Tracker()
    res = tk.update(img, 0.0)
    res = tk.update(img, 0.05)
    hsv = tk.hsv
    terrain = dict(walls=scene.find_walls(img, hsv), drums=scene.find_drums(img, hsv))
    res['ball'] = scene.find_ball(img, hsv)
    res['dist'] = scene.distances(res, w, h)
    res['paths'] = pathing.plan(terrain, res, w, h) if res['me'] else None
    if res['paths']:
        for kind in ('mates', 'enemies'):
            res['dist'][kind] = [p['dist'] for p in res['paths'][kind]]
    res['hp'] = scene.me_hp(hsv, res['me'], w, h) if res['me'] else None
    res['safety'] = scene.safety(res['dist']['mates'], res['dist']['enemies'], res['hp']) if res['me'] else None
    res['terrain'], res['brawler'] = terrain, brawler
    return res


def _tag(out, text, cx, cy, fg, bg, scale=.6, pad=5):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale * S / 2, 1)
    x0, y0 = int(cx - tw / 2 - pad), int(cy - th / 2 - pad)
    ov = out.copy()
    cv2.rectangle(ov, (x0, y0), (x0 + tw + 2 * pad, y0 + th + base + 2 * pad), bg, -1)
    cv2.addWeighted(ov, .78, out, .22, 0, out)
    cv2.putText(out, text, (x0 + pad, y0 + th + pad), cv2.FONT_HERSHEY_SIMPLEX, scale * S / 2, fg, 1, cv2.LINE_AA)


def draw(img, res):
    h, w = img.shape[:2]
    out = cv2.resize(img, (w * S, h * S), interpolation=cv2.INTER_CUBIC)
    W, H = w * S, h * S
    P = lambda fx, fy: (int(fx * W), int(fy * H))
    lay = out.copy()
    for poly in res['terrain']['walls']:                                           # Mauern: weiß, halbtransparent
        cv2.fillPoly(lay, [np.array([P(*p) for p in poly], np.int32)], (255, 255, 255))
    for d in res['terrain']['drums']:                                              # Tonnen: lila
        cv2.ellipse(lay, P(d['x'], d['y']), (max(4, int(d['rx'] * W)), max(3, int(d['ry'] * H))), 0, 0, 360, (255, 90, 190), -1)
    for kind, f in tracker.figures(res):
        cv2.ellipse(lay, P(f['x'], f['y']), (max(4, int(f['rx'] * W)), max(3, int(f['ry'] * H))), 0, 0, 360, FIG_COL[kind], -1)
    cv2.addWeighted(lay, .2, out, .8, 0, out)
    for poly in res['terrain']['walls']:
        cv2.polylines(out, [np.array([P(*p) for p in poly], np.int32)], True, (255, 255, 255), S, cv2.LINE_AA)
    for d in res['terrain']['drums']:
        cv2.ellipse(out, P(d['x'], d['y']), (max(4, int(d['rx'] * W)), max(3, int(d['ry'] * H))), 0, 0, 360, (255, 90, 190), S, cv2.LINE_AA)
    me = res['me']
    if me:
        mx, my = P(me['x'], me['y'])
        rr = ranges.attack_range(res['brawler']) * scene.TILE_W * W                 # Reichweite als dünne Ellipse (Bodenebene)
        cv2.ellipse(out, (mx, my), (int(rr), int(rr * scene.TILE_VY)), 0, 0, 360, (255, 255, 255), 1, cv2.LINE_AA)
        paths = res.get('paths') or {}
        for kind in ('mates', 'enemies'):
            for f, dd, pp in zip(res[kind], res['dist'][kind], paths.get(kind) or [None] * len(res[kind])):
                pts = [P(*p) for p in pp['pts'][1:-1]] if pp and not pp['direct'] else []
                pts = [(mx, my)] + pts + [P(f['x'], f['y'])]
                cv2.polylines(out, [np.array(pts, np.int32)], False, FIG_COL[kind], S, cv2.LINE_AA)
                mid = pts[len(pts) // 2] if len(pts) % 2 else ((pts[len(pts) // 2 - 1][0] + pts[len(pts) // 2][0]) // 2,
                                                              (pts[len(pts) // 2 - 1][1] + pts[len(pts) // 2][1]) // 2)
                _tag(out, f'{dd:.1f}', mid[0], mid[1], (255, 255, 255), (0, 0, 0))
    for kind, f in tracker.figures(res):
        c = P(f['x'], f['y'])
        rx, ry = max(4, int(f['rx'] * W)), max(3, int(f['ry'] * H))
        cv2.ellipse(out, c, (rx, ry), 0, 0, 360, FIG_COL[kind], 2 * S, cv2.LINE_AA)
        cv2.circle(out, c, 3 * S, FIG_COL[kind], -1, cv2.LINE_AA)
        _tag(out, LABEL[kind], c[0], c[1] + ry + 9 * S, (0, 0, 0), FIG_COL[kind], .55)
    if res.get('ball'):
        b = res['ball']
        bx, by = P(b['x'], b['y'])
        cv2.circle(out, (bx, by), int(b['r'] * W) + 3 * S, (255, 255, 255), 2 * S, cv2.LINE_AA)
        bd = res['dist'].get('ball')
        _tag(out, 'Ball' + (f' {bd:.1f}' if bd is not None else ''), bx, by - int(b['r'] * W) - 12 * S, (0, 0, 0), (255, 255, 255))
    sf = res['safety']
    if sf is None:
        txt, col = 'Sicherheit  -', (200, 200, 200)
    else:
        txt = f'Sicherheit  {sf:.0f} %' + (f'  |  Leben {res["hp"] * 100:.0f} %' if res['hp'] is not None else '')
        col = (60, 70, 235) if sf < 35 else (40, 190, 255) if sf < 65 else (110, 220, 70)                       # BGR
    _tag(out, txt, W / 2, 16 * S, (0, 0, 0), col, .85, 8)
    _tag(out, f'Kampf  |  Gegner {len(res["enemies"])}  |  Team {len(res["mates"])}  |  Kacheln', 175 * S, H - 14 * S, (255, 255, 255), (0, 0, 0), .7, 7)
    return out


def panel_png(path, cfg=None):
    """Das echte Bot-Fenster (botui.BotPanel) mit Attrappe der App als PNG (2x)."""
    from AppKit import (NSApplication, NSBitmapImageRep, NSColor, NSGraphicsContext, NSPNGFileType, NSCalibratedRGBColorSpace, NSRectFill, NSAppearance)
    from Foundation import NSMakeSize
    import botui

    class FakeBot:
        on, matches, trophies, status = False, 0, None, 'aus'
        cfg = {}

        def set_config(self, c):
            pass

    class FakeApp:
        settings = {'bot': dict(test=False, mode='Brawlball', brawler='Bull', trophies='', autoaim=True, **(cfg or {}))}
        bot = FakeBot()

        def save_setting(self, k, v):
            pass

    NSApplication.sharedApplication()
    p = botui.BotPanel.alloc().initWithApp_(FakeApp())
    v = p.win.contentView()
    b = v.bounds()
    rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None, int(b.size.width * 2), int(b.size.height * 2), 8, 4, True, False, NSCalibratedRGBColorSpace, 0, 0)
    rep.setSize_(NSMakeSize(b.size.width, b.size.height))                                 # 2x Pixeldichte
    NSAppearance.setCurrentAppearance_(p.win.effectiveAppearance())                        # helle/dunkle Darstellung wie im Fenster
    ctx = NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep)                         # Fensterhintergrund (sonst transparent)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.setCurrentContext_(ctx)
    ctx.graphicsPort()
    NSColor.windowBackgroundColor().setFill()
    NSRectFill(((0, 0), (b.size.width * 2, b.size.height * 2)))
    NSGraphicsContext.restoreGraphicsState()
    v.cacheDisplayInRect_toBitmapImageRep_(b, rep)
    rep.representationUsingType_properties_(NSPNGFileType, {}).writeToFile_atomically_(str(path), True)
    p.timer.invalidate()


if __name__ == '__main__':
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'logs' / 'shots' / 'g2.jpg'
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'docs' / 'screenshots'
    dst.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(src))
    res = analyse(img)
    cv2.imwrite(str(dst / 'tracking.jpg'), draw(img, res), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print('tracking.jpg: ich', bool(res['me']), 'team', len(res['mates']), 'gegner', len(res['enemies']), 'mauern', len(res['terrain']['walls']),
          'tonnen', len(res['terrain']['drums']), 'ball', bool(res['ball']), 'sicherheit', res['safety'] and round(res['safety']))
    panel_png(dst / 'settings.png')
    print('settings.png', (dst / 'settings.png').stat().st_size, 'bytes')

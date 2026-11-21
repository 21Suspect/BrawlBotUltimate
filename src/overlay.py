"""Debug overlay: what the bot sees and decides, as drawing primitives in screen fractions.

The same primitives are drawn live in the app (viewer.draw_overlay -> CALayers) and onto saved frames (draw_cv -> OpenCV), so every
keyframe / hard case can be inspected with exactly what the bot believed at that moment.

Shows: every figure (team colour, id, HP fill, model confidence, SPAWN / SHIELD / BUSH tags, faint if only remembered), the ball with its
state (free = white, held = yellow with holder, predicted = grey dashed 'memory'), our range ring in true perspective (camera model, game-data
range), the planned move direction, the aim line to the (lead) aim point and the target, remembered invisible obstacles, and a header with
the plan and the competing utilities."""
import math

import cv2
import numpy as np

import camera

TEAM = {'me': (60, 220, 90), 'mates': (70, 160, 255), 'enemies': (240, 70, 60), 'spawn': (160, 160, 160)}   # RGB


def _ring(center, radius_tiles, n=48):
    gx, gy = camera.ground(center['x'], center['y'])
    return [camera.screen(gx + radius_tiles * math.cos(a), gy + radius_tiles * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def _ground_point(me, v, scale=1.0):
    return camera.offset(me, v[0] * scale, v[1] * scale)


def build(tr, dec=None, info=None):
    """tr: perception result (tracks); dec: planner decision (move, shoot, ctx, target_id, why); info: dict(range, super_range, bumps,
    cam, vision, planner, hz, ms). -> list of primitives: dict(kind=poly|line|ellipse|text, ...), coordinates in screen fractions."""
    info = info or {}
    out = []
    me = tr.get('me')
    for kind in ('mates', 'enemies'):
        for f in tr.get(kind) or []:
            col = TEAM['spawn'] if f.get('spawn') else TEAM[kind]
            faint = bool(f.get('stale'))
            out.append(dict(kind='ellipse', c=(f['x'], f['y']), r=(f.get('rx', .03), f.get('ry', .04)), color=col,
                            width=1 if faint else 2, fill=0 if faint else .14, dashed=faint))
            tags = []
            if f.get('id') is not None:
                tags.append(f"#{f['id']}")
            if f.get('hp') is not None:
                tags.append(f"{f['hp'] * 100:.0f}%")
            if f.get('conf') is not None and not faint:
                tags.append(f"c{f['conf']:.2f}")
            if f.get('spawn'):
                tags.append('SPAWN')
            if f.get('shield'):
                tags.append('SHIELD')
            if f.get('in_bush'):
                tags.append('BUSH')
            if faint:
                tags.append('memory')
            out.append(dict(kind='text', at=(f['x'], f['y'] + f.get('ry', .04) + .02), text=' '.join(tags), color=col, size=9))
            if f.get('hp') is not None and not faint:                              # small HP bar under the label
                x0, y = f['x'] - .02, f['y'] + f.get('ry', .04) + .045
                out.append(dict(kind='line', pts=[(x0, y), (x0 + .04, y)], color=(40, 40, 40), width=4))
                out.append(dict(kind='line', pts=[(x0, y), (x0 + .04 * f['hp'], y)], color=col, width=4))
    for f in (tr.get('spawns') or {}).get('mates', []) if isinstance(tr.get('spawns'), dict) else []:     # own spawns (turrets, shadows)
        out.append(dict(kind='ellipse', c=(f['x'], f['y']), r=(f.get('rx', .03), f.get('ry', .04)), color=TEAM['spawn'], width=1, fill=.08))
        out.append(dict(kind='text', at=(f['x'], f['y'] + f.get('ry', .04) + .02), text='own spawn', color=TEAM['spawn'], size=8))
    if me:
        out.append(dict(kind='ellipse', c=(me['x'], me['y']), r=(me.get('rx', .03), me.get('ry', .04)), color=TEAM['me'], width=2, fill=.14))
        hp = tr.get('hp')
        out.append(dict(kind='text', at=(me['x'], me['y'] + me.get('ry', .04) + .02),
                        text='ME' + (f' {hp * 100:.0f}%' if hp is not None else ''), color=TEAM['me'], size=10))
        if info.get('range'):
            out.append(dict(kind='poly', pts=_ring(me, info['range']), color=(255, 255, 255), width=1, fill=0, closed=True))
        if info.get('super_range') and abs(info['super_range'] - (info.get('range') or 0)) > .3:
            out.append(dict(kind='poly', pts=_ring(me, info['super_range']), color=(255, 200, 60), width=1, fill=0, closed=True, dashed=True))
    b = tr.get('ball')
    if b:
        st = b.get('state')
        col = (255, 220, 60) if st == 'held' else (170, 170, 170) if st in ('predicted', 'memory') else (255, 255, 255)
        r = max(b.get('r') or .012, .008) * 1.6
        out.append(dict(kind='ellipse', c=(b['x'], b['y']), r=(r, r * 1448 / 664), color=col, width=2, fill=0, dashed=st != 'seen' and st != 'held'))
        lab = 'BALL ' + ('free' if b.get('free') else f"held:{b.get('owner')}" if st == 'held' else st or '')
        out.append(dict(kind='text', at=(b['x'], b['y'] - r * 2.6), text=lab, color=col, size=9))
    if me and dec:
        mv = dec.get('move')
        if mv and math.hypot(*mv) > 1e-6:
            n = math.hypot(*mv)
            out.append(dict(kind='line', pts=[(me['x'], me['y']), _ground_point(me, (mv[0] / n, mv[1] / n), 1.6)], color=(60, 255, 120),
                            width=3, arrow=True))
        sh = dec.get('shoot')
        if sh and math.hypot(*sh) > 1e-6:
            col = (255, 230, 80) if dec.get('carry') or dec.get('passing') else (255, 90, 90)
            tgt = _ground_point(me, sh)
            out.append(dict(kind='line', pts=[(me['x'], me['y']), tgt], color=col, width=2, dashed=dec.get('aim_mode') == 'auto'))
            out.append(dict(kind='ellipse', c=tgt, r=(.008, .017), color=col, width=2, fill=0))
        tid = dec.get('target_id')
        for f in tr.get('enemies') or []:
            if tid is not None and f.get('id') == tid:
                out.append(dict(kind='ellipse', c=(f['x'], f['y']), r=(f.get('rx', .03) * 1.5, f.get('ry', .04) * 1.5), color=(255, 90, 90), width=3, fill=0))
    for bx, by in info.get('bumps') or []:                                        # remembered invisible obstacles (world px -> screen)
        cam = info.get('cam') or (0, 0)
        sx, sy = (bx + cam[0]) / 1448.0, (by + cam[1]) / 664.0
        if 0 <= sx <= 1 and 0 <= sy <= 1:
            out.append(dict(kind='line', pts=[(sx - .01, sy - .02), (sx + .01, sy + .02)], color=(255, 140, 0), width=3))
            out.append(dict(kind='line', pts=[(sx - .01, sy + .02), (sx + .01, sy - .02)], color=(255, 140, 0), width=3))
    mp = tr.get('map')
    if mp:                                                                         # map localization: goal mouths from the game's grid
        for key, col, lab in (('goal_enemy', (255, 90, 90), 'ENEMY GOAL'), ('goal_own', (90, 150, 255), 'OUR GOAL')):
            g = tr.get(key)
            if g and -.02 <= g[0] <= 1.02 and -.02 <= g[1] <= 1.02:
                out.append(dict(kind='ellipse', c=g, r=(.03, .045), color=col, width=2, fill=0, dashed=not mp.get('stable')))
                out.append(dict(kind='text', at=(g[0], g[1] + .07), text=lab, color=col, size=9))
            elif g and me:                                                         # off screen: arrow at the screen edge towards it
                ex, ey = min(.97, max(.03, g[0])), min(.93, max(.07, g[1]))
                out.append(dict(kind='text', at=(ex, ey), text=lab + (' ^' if g[1] < 0 else ' v' if g[1] > 1 else ''), color=col, size=9))
    ctx = (dec or {}).get('ctx') or {}
    head = []
    if ctx.get('plan'):
        u = ctx.get('U') or {}
        head.append('plan ' + ctx['plan'] + '  |  ' + '  '.join(f'{k} {v:.2f}' for k, v in list(u.items())[:4]))
    elif dec and dec.get('why'):
        head.append('action ' + dec['why'])
    bits = []
    for k, fmt in (('hp', 'hp {:.0%}'), ('ammo', 'ammo {:.1f}'), ('threat', 'threat {:.2f}'), ('near', 'nearest {:.1f}t'), ('ball', 'ball {:.1f}t')):
        if ctx.get(k) is not None:
            bits.append(fmt.format(ctx[k]))
    if mp:
        bits.append(f"map {mp.get('name')} {mp.get('score', 0):.2f}" + ('' if mp.get('stable') else '?'))
    for k in ('vision', 'planner'):
        if info.get(k):
            bits.append(f'{k} {info[k]}')
    if info.get('hz') is not None:
        bits.append(f"{info['hz']:.0f} Hz {info.get('ms', 0):.0f} ms")
    if bits:
        head.append('  ·  '.join(bits))
    for i, line in enumerate(head):
        out.append(dict(kind='text', at=(.5, .035 + .04 * i), text=line, color=(255, 255, 255), size=12, bg=True))
    return out


def draw_cv(img, prims):
    """Draw primitives onto a BGR image (OpenCV) – for saved frames and offline checks."""
    h, w = img.shape[:2]
    out = img.copy()
    P = lambda p: (int(p[0] * w), int(p[1] * h))
    bgr = lambda c: (int(c[2]), int(c[1]), int(c[0]))
    for p in prims:
        col = bgr(p['color'])
        if p['kind'] == 'ellipse':
            c, r = P(p['c']), (max(2, int(p['r'][0] * w)), max(2, int(p['r'][1] * h)))
            if p.get('fill'):
                ov = out.copy()
                cv2.ellipse(ov, c, r, 0, 0, 360, col, -1)
                out = cv2.addWeighted(ov, p['fill'], out, 1 - p['fill'], 0)
            cv2.ellipse(out, c, r, 0, 0, 360, col, p.get('width', 1), lineType=cv2.LINE_AA)
        elif p['kind'] in ('line', 'poly'):
            pts = np.array([P(q) for q in p['pts']], np.int32)
            if p.get('arrow') and len(pts) == 2:
                cv2.arrowedLine(out, tuple(pts[0]), tuple(pts[1]), col, p.get('width', 1), tipLength=.25, line_type=cv2.LINE_AA)
            else:
                cv2.polylines(out, [pts], bool(p.get('closed')), col, p.get('width', 1), lineType=cv2.LINE_AA)
        elif p['kind'] == 'text':
            scale = p.get('size', 10) / 22.0
            (tw, th), _ = cv2.getTextSize(p['text'], cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            x, y = P(p['at'])
            x -= tw // 2
            if p.get('bg'):
                cv2.rectangle(out, (x - 4, y - th - 4), (x + tw + 4, y + 4), (0, 0, 0), -1)
            cv2.putText(out, p['text'], (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)
    return out

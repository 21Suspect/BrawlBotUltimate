"""Top-down OpenCV rendering of a sim world (debugging): grid, walls, bushes, water, goals, players with team colour/hp/ammo/super,
projectiles, areas, summons, the ball and an info line. Used by tools/sim_render.py."""
import math

import cv2
import numpy as np

TEAM_BGR = {0: (230, 140, 40), 1: (60, 60, 230)}           # team 0 blue (bottom start), team 1 red
TILE_BGR = dict(wall=(70, 150, 200), bush=(60, 140, 60), water=(160, 110, 40), invisible=(90, 90, 90), floor=(200, 215, 225),
                floor2=(190, 205, 215))


def draw(world, px=22, ctls=None, side_names=None, note=None):
    """BGR image of the current world state. ctls: list of observe.Controller (adds each player's current plan/why)."""
    m = world.map
    W, H = m.w * px, m.h * px
    top = 26
    img = np.zeros((H + top, W, 3), np.uint8)
    img[:] = (40, 40, 40)
    for j in range(m.h):
        for i in range(m.w):
            x0, y0 = i * px, j * px + top
            code = m.codes[j][i]
            col = TILE_BGR['floor'] if (i + j) % 2 else TILE_BGR['floor2']
            if m.move_block[j][i]:
                col = TILE_BGR['water'] if not m.proj_block[j][i] else (TILE_BGR['wall'] if m.visible[j][i] else TILE_BGR['invisible'])
            elif m.bush[j][i]:
                col = TILE_BGR['bush']
            cv2.rectangle(img, (x0, y0), (x0 + px - 1, y0 + px - 1), col, -1)
            if code in 'MXYCTNBI' and m.move_block[j][i]:
                cv2.rectangle(img, (x0, y0), (x0 + px - 1, y0 + px - 1), (40, 90, 130), 1)
    for side, team in (('top', 0), ('bottom', 1)):          # goal line
        g = m.goals.get(side)
        if g:
            c0, c1 = g['pocket_cols']
            y = (g['mouth_row'] + .5) * px + top
            cv2.line(img, (c0 * px, int(y)), ((c1 + 1) * px, int(y)), (255, 255, 255), 1)
    P = lambda x, y: (int(round(x * px)), int(round(y * px)) + top)
    for a in world.areas:
        cv2.circle(img, P(a.x, a.y), int(a.radius * px), TEAM_BGR[a.team], 1)
    for s in world.summons:
        c = P(s.x, s.y)
        cv2.rectangle(img, (c[0] - 6, c[1] - 6), (c[0] + 6, c[1] + 6), TEAM_BGR[s.team], -1)
        _bar(img, c[0], c[1] - 10, s.hp / s.max_hp, 16)
    for pr in world.projectiles:
        cv2.circle(img, P(pr.x, pr.y), max(2, int(pr.radius * px)), TEAM_BGR[pr.team], -1)
    plans = {}
    for c in ctls or []:
        d = c.last_d or {}
        why = (d.get('ctx') or {}).get('plan') or d.get('why') or ''
        plans[c.pid] = f"{c.layer_name}:{why}"[:18]
    for p in world.players:
        c = P(p.x, p.y)
        if not p.alive:
            cv2.drawMarker(img, c, TEAM_BGR[p.team], cv2.MARKER_TILTED_CROSS, 10, 2)
            continue
        r = int(p.radius * px)
        cv2.circle(img, c, r, TEAM_BGR[p.team], -1)
        if p.spawn_prot_until > world.wall_t:
            cv2.circle(img, c, r + 3, (255, 255, 255), 1)
        f = p.facing
        cv2.line(img, c, (int(c[0] + f[0] * r * 1.6), int(c[1] + f[1] * r * 1.6)), (20, 20, 20), 2)
        _bar(img, c[0], c[1] - r - 7, p.hp / p.max_hp, 22)
        cv2.rectangle(img, (c[0] - 11, c[1] - r - 4), (c[0] - 11 + int(22 * p.ammo / max(1, p.spec.weapon.ammo)), c[1] - r - 3), (0, 170, 255), -1)
        if p.super_charge >= 1.0:
            cv2.circle(img, (c[0] + r + 3, c[1] - r), 3, (0, 220, 255), -1)
        label = p.spec.key[:6] + (' ' + plans[p.pid] if p.pid in plans else '')
        cv2.putText(img, label, (c[0] - 20, c[1] + r + 11), cv2.FONT_HERSHEY_SIMPLEX, .32, (0, 0, 0), 1, cv2.LINE_AA)
    b = world.ball
    cv2.circle(img, P(b.x, b.y), int(b.radius * px), (255, 255, 255), -1)
    cv2.circle(img, P(b.x, b.y), int(b.radius * px), (0, 0, 0), 1)
    names = side_names or {0: 'team0', 1: 'team1'}
    txt = f"t={world.t:5.1f}s  {names[0]} {world.score[0]} : {world.score[1]} {names[1]}"
    if world.in_pause:
        txt += '  GOAL'
    if note:
        txt += '  ' + note
    cv2.putText(img, txt, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _bar(img, cx, y, frac, w):
    x0 = cx - w // 2
    cv2.rectangle(img, (x0, y), (x0 + w, y + 3), (30, 30, 30), -1)
    col = (60, 200, 60) if frac > .5 else (0, 200, 255) if frac > .25 else (40, 40, 230)
    cv2.rectangle(img, (x0, y), (x0 + int(w * max(0.0, min(1.0, frac))), y + 3), col, -1)


def draw_view(obs_res, size=(724, 332)):
    """The perception dict drawn on a blank 'screen' (what the decision layer sees): walls, figures, ball."""
    W, H = size
    img = np.full((H, W, 3), 210, np.uint8)
    terr = obs_res.get('terrain') or {}
    for poly in terr.get('bush_polys') or []:
        cv2.fillPoly(img, [np.array([[p[0] * W, p[1] * H] for p in poly], np.int32)], (80, 160, 80))
    for poly in terr.get('walls') or []:
        cv2.fillPoly(img, [np.array([[p[0] * W, p[1] * H] for p in poly], np.int32)], (70, 150, 200))
    for kind, col in (('mates', (230, 140, 40)), ('enemies', (60, 60, 230))):
        for f in obs_res.get(kind) or []:
            c = (int(f['x'] * W), int(f['y'] * H))
            cv2.ellipse(img, c, (int(f['rx'] * W), int(f['ry'] * H)), 0, 0, 360, col, 1 if f.get('stale') else -1)
    me = obs_res.get('me')
    if me:
        cv2.ellipse(img, (int(me['x'] * W), int(me['y'] * H)), (int(me['rx'] * W), int(me['ry'] * H)), 0, 0, 360, (40, 200, 40), -1)
    b = obs_res.get('ball')
    if b:
        cv2.circle(img, (int(b['x'] * W), int(b['y'] * H)), max(3, int(b['r'] * W / 1448)), (255, 255, 255), -1)
    return img

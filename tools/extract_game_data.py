#!/usr/bin/env python3
"""Extract ground-truth game data (brawlers, attacks, supers, gadgets, rules, maps, texts, sprites) from a Brawl Stars .ipa.

Usage
-----
    python3 -I tools/extract_game_data.py /path/to/com.supercell.laser_vXX.ipa            # all data tables
    python3 -I tools/extract_game_data.py IPA --sprites                                    # + decoded textures/sprites
    python3 -I tools/extract_game_data.py IPA --out data/game --keep-temp /tmp/ipa_unpacked

Writes into data/game/ (default, relative to the repository):
  base tables  : characters.json, skills.json, projectiles.json, area_effects.json, gadgets.json, star_powers.json,
                 hypercharges.json, maps.json, brawl_ball.json, locations.json, modes.json, tiles.json, units.json,
                 texts_de_en.json, ui_strings.json, inventory.json, binary.json, raw/<table>.json
  mechanics    : attacks.json, supers.json, gadgets_params.json, star_powers_params.json, hypercharges_params.json,
                 status_effects.json, movement.json, rules.json, map_visuals.json, coverage.md
  --sprites    : sprites/<category>/*.png + sprites.json
  README.md (generated documentation of all files, units and assumptions).

Dependencies
------------
* Data tables: Python >= 3.9 standard library only (zipfile, csv, json, plistlib, struct, hashlib).
* --sprites (optional): zstandard, texture2ddecoder, Pillow  (pip install zstandard texture2ddecoder Pillow; a venv is fine).
  Without them the flag is skipped with a warning.

Safety
------
The IPA comes from a third-party source and is treated as untrusted DATA: it is opened as a zip, only the needed
members (res/csv_logic, res/csv_client, res/localization, Info.plist, res/fingerprint.json and, with --sprites, a few
res/sc/*.sc files plus the res/sc3d/*.sctx/.glb files referenced by the tables) are extracted into a fresh temporary
directory with sanitised paths (no absolute paths, no '..', no symlinks). Nothing from the package is ever executed or
loaded as code; textures are parsed byte-wise. The main executable is only read to report Mach-O header metadata
(architecture, size, LC_ENCRYPTION_INFO cryptid) - no disassembly.
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import math
import os
import plistlib
import re
import shutil
import stat
import struct
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / 'data' / 'game'
BRAWLERS_JSON = REPO / 'src' / 'brawlers.json'

TILE = 300            # game units per tile (character Speed 750 = 2.5 tiles/s; skill CastingRange 27 = 9 tiles)
SUBTILE = 100         # skills.csv CastingRange / carryables *SubTiles are in 1/3 tile = 100 units
TICK_MS = 50          # logic tick (20 ticks/s): *Ticks columns, 'ticksAsSeconds' text placeholders
POWER11_MUL = 2.0     # hp/damage at power 11 = base * (1 + 0.1 * 10)

NEEDED_DIRS = ('res/csv_logic/', 'res/csv_client/', 'res/localization/')
NEEDED_FILES = ('Info.plist', 'res/fingerprint.json')
BB_MODES = ('BrawlBall', 'BrawlBall5v5', 'BrawlBall2v2', 'BrawlBallV2')

RES_DESCRIPTIONS = {
    'csv_logic': 'game-logic tables as plain-text CSV (characters, skills, projectiles, maps, locations, modes, cards, ...)',
    'csv_client': 'client-side tables (animations, sounds, effects, client globals, health bars, ...)',
    'localization': 'texts per language: texts.csv = EN, de.csv = DE, ..., texts_patch.csv = overrides (all languages)',
    'sc': '2D assets (UI, effects, level tiles, face parts) in Supercell SC v5 containers: flatbuffer metadata + zstd payload with KTX1/ASTC atlases',
    'sc3d': "3D models (.glb with a proprietary 'FLA2' flatbuffer chunk instead of glTF JSON), .sctx textures (ASTC, zstd), a few .png, .shader",
    'fx': 'particle/effect definitions (*._bin, binary)',
    'sfx': 'sound effects (.ogg) + one .sfk',
    'music': 'music (.ogg)',
    'fmodstudio': 'FMOD Studio sound banks',
    'font': 'fonts (ttf/otf, debug bitmap font)',
    'image': 'misc PNG images (range indicator, beams, ...)',
    'badge': 'club badge textures (png)',
    'json': 'per-brawler bone/ragdoll physics and humanoid rig descriptions (JSON)',
    'toml': 'UI layout files (.ui)',
    'shader': 'GLSL shaders (vsh/fsh)',
    'movie': 'intro video (mp4)',
    'ecc': 'integrity data for executable sections (not analysed)',
    'laserbox': 'fallback maintenance HTML page',
    'migration': 'empty',
    'fingerprint.json': 'asset manifest: file list with SHA-1 per file + asset version',
    'supercell_id_config.json': 'Supercell ID configuration',
}

# Map characters that are NOT in tiles.csv. The mapping of these object codes lives in the game code, so the
# meaning below is INFERRED from where they appear (mode statistics, symmetry), not read from a table.
MAP_OBJECT_CODES = {
    '1': 'team 1 spawn (bottom team in the map grid)',
    '2': 'team 2 spawn (top team)',
    '3': 'extra spawn point (showdown / trio / third team)',
    '4': 'power-cube box (showdown; map_spawn_points Code 4 = LootBox)',
    '5': 'mode-specific object (robo rumble / large showdown)',
    '6': 'team 1 respawn point (Brawl Ball: inside the own goal pocket, bottom)',
    '7': 'team 2 respawn point (top goal pocket)',
    '8': 'mode objective spawn (ball / gem mine / hot zone / safe); absent = map centre',
    '0': 'tutorial / training objects',
    '9': 'arena / rampage object',
    'K': 'paired special tile (with L; e.g. teleporter / jump pad pair)',
    'L': 'paired special tile (with K)',
    'g': 'mode-specific object (siege, invasion, BrawlBallV2, dodgeball ...)',
}


# ----------------------------------------------------------------------------------------------- IPA handling
def app_prefix(zf):
    for n in zf.namelist():
        m = re.match(r'^(Payload/[^/]+\.app/)', n)
        if m:
            return m.group(1)
    raise SystemExit('no Payload/*.app in archive')


def is_symlink(info):
    return stat.S_ISLNK(info.external_attr >> 16)


def safe_target(dest, rel):
    p = PurePosixPath(rel)
    if p.is_absolute() or any(part in ('..', '') for part in p.parts):
        raise ValueError('unsafe member path: %r' % rel)
    out = dest.joinpath(*p.parts)
    if os.path.commonpath([str(out.resolve()), str(dest.resolve())]) != str(dest.resolve()):
        raise ValueError('member escapes destination: %r' % rel)
    return out


def extract_members(zf, prefix, dest, want_dirs, want_files):
    n = 0
    for info in zf.infolist():
        if not info.filename.startswith(prefix) or info.is_dir() or is_symlink(info):
            continue
        rel = info.filename[len(prefix):]
        if not (rel.startswith(want_dirs) or rel in want_files):
            continue
        out = safe_target(dest, rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, open(out, 'wb') as dst:
            shutil.copyfileobj(src, dst)
        n += 1
    return n


def inventory(zf, prefix):
    top = collections.defaultdict(lambda: [0, 0])
    res = collections.defaultdict(lambda: {'files': 0, 'bytes': 0, 'ext': collections.Counter()})
    total = [0, 0]
    for info in zf.infolist():
        if info.is_dir() or not info.filename.startswith(prefix):
            continue
        rel = info.filename[len(prefix):]
        parts = rel.split('/')
        total[0] += 1
        total[1] += info.file_size
        key = parts[0] if len(parts) == 1 else parts[0] + '/'
        top[key][0] += 1
        top[key][1] += info.file_size
        if parts[0] == 'res' and len(parts) >= 2:
            d = parts[1]
            r = res[d]
            r['files'] += 1
            r['bytes'] += info.file_size
            ext = os.path.splitext(parts[-1])[1].lower() or '(none)'
            r['ext'][ext] += 1
    others = [n for n in zf.namelist() if not n.startswith(prefix) and not n.endswith('/')]
    return {
        'app_dir': prefix,
        'total_files': total[0], 'total_bytes': total[1],
        'top_level': {k: {'files': v[0], 'bytes': v[1]} for k, v in sorted(top.items(), key=lambda kv: -kv[1][1])},
        'res': {k: {'files': v['files'], 'bytes': v['bytes'], 'mb': round(v['bytes'] / 1e6, 1),
                    'extensions': dict(v['ext'].most_common(8)), 'description': RES_DESCRIPTIONS.get(k, '')}
                for k, v in sorted(res.items(), key=lambda kv: -kv[1]['bytes'])},
        'outside_app': others,
    }


CPU = {0x0100000C: 'arm64', 12: 'arm', 0x01000007: 'x86_64', 7: 'x86', 0x0200000C: 'arm64_32'}


def macho_slice(data, off):
    """Header + load commands of one Mach-O slice: cpu, filetype, LC_ENCRYPTION_INFO(_64)."""
    magic = data[off:off + 4]
    if magic == b'\xcf\xfa\xed\xfe':
        hsize, bits = 32, 64
    elif magic == b'\xce\xfa\xed\xfe':
        hsize, bits = 28, 32
    else:
        return {'error': 'unknown magic %s' % magic.hex()}
    cputype, _sub, filetype, ncmds, sizeofcmds = struct.unpack_from('<iiIII', data, off + 4)
    enc = None
    p = off + hsize
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from('<II', data, p)
        if cmd in (0x21, 0x2C):
            cryptoff, cryptsize, cryptid = struct.unpack_from('<III', data, p + 8)
            enc = {'cmd': 'LC_ENCRYPTION_INFO_64' if cmd == 0x2C else 'LC_ENCRYPTION_INFO',
                   'cryptoff': cryptoff, 'cryptsize': cryptsize, 'cryptid': cryptid}
        p += cmdsize
    return {'arch': CPU.get(cputype & 0xFFFFFFFF, hex(cputype & 0xFFFFFFFF)), 'bits': bits,
            'filetype': filetype, 'ncmds': ncmds, 'encryption': enc}


def macho_info(data):
    magic = data[:4]
    if magic in (b'\xca\xfe\xba\xbe', b'\xca\xfe\xba\xbf'):
        n = struct.unpack_from('>I', data, 4)[0]
        slices = []
        for i in range(n):
            if magic == b'\xca\xfe\xba\xbe':
                cpu, _s, offset, size, _a = struct.unpack_from('>iiIII', data, 8 + 20 * i)
            else:
                cpu, _s, offset, size, _a, _r = struct.unpack_from('>iiQQII', data, 8 + 32 * i)
            s = macho_slice(data, offset)
            s['offset'], s['size'] = offset, size
            slices.append(s)
        return {'fat': True, 'slices': slices}
    return {'fat': False, 'slices': [macho_slice(data, 0)]}


def binary_meta(zf, prefix, root):
    plist = plistlib.loads((root / 'Info.plist').read_bytes())
    exe = plist.get('CFBundleExecutable', '')
    info = zf.getinfo(prefix + exe)
    data = zf.read(info)
    mi = macho_info(data)
    keys = ('CFBundleIdentifier', 'CFBundleDisplayName', 'CFBundleShortVersionString', 'CFBundleVersion',
            'MinimumOSVersion', 'DTPlatformVersion', 'DTXcode', 'UIDeviceFamily')
    fp = {}
    fpp = root / 'res' / 'fingerprint.json'
    if fpp.exists():
        f = json.loads(fpp.read_text(encoding='utf-8'))
        fp = {'asset_version': f.get('version'), 'sha': f.get('sha'), 'files': len(f.get('files', []))}
    outside = [n for n in zf.namelist() if not n.startswith(prefix) and not n.endswith('/')]
    return {
        'info_plist': {k: plist.get(k) for k in keys},
        'executable': {'name': exe, 'bytes': info.file_size,
                       'architectures': [s.get('arch') for s in mi['slices']], 'macho': mi,
                       'encrypted': any((s.get('encryption') or {}).get('cryptid') for s in mi['slices'])},
        'fingerprint': fp,
        'notes': ['Only Mach-O header/load-command metadata was read; the executable was not disassembled or run.',
                  'cryptid 0 = FairPlay encryption not active (decrypted dump). Archive entries outside the app: %s'
                  % ', '.join(outside)],
    }


def verify_fingerprint(root):
    """SHA-1 of every extracted table vs res/fingerprint.json (detects modified data files)."""
    fpp = root / 'res' / 'fingerprint.json'
    if not fpp.exists():
        return {'checked': 0, 'mismatch': [], 'note': 'no fingerprint.json'}
    fp = {f['file']: f['sha'] for f in json.loads(fpp.read_text(encoding='utf-8')).get('files', [])}
    checked, bad, unlisted = 0, [], []
    for p in sorted((root / 'res').rglob('*')):
        if not p.is_file() or p.name == 'fingerprint.json':
            continue
        rel = p.relative_to(root / 'res').as_posix()
        if rel not in fp:
            unlisted.append(rel)
            continue
        checked += 1
        if hashlib.sha1(p.read_bytes()).hexdigest() != fp[rel]:
            bad.append(rel)
    return {'checked': checked, 'mismatch': bad, 'not_in_fingerprint': unlisted}


# ----------------------------------------------------------------------------------------------- CSV handling
def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.reader(f))
    headers = rows[0]
    types = [t.strip().lower() for t in rows[1]] if len(rows) > 1 else []
    types += ['string'] * (len(headers) - len(types))
    return headers, types, rows[2:]


def conv(v, t):
    if v == '':
        return None
    if t == 'int':
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return v
    if t == 'boolean':
        return v.strip().lower() == 'true'
    return v


def table(path):
    """Supercell CSV: row 0 = column names, row 1 = types; a row with an empty first column continues the
    previous entry (array values). Returns a list of dicts; columns with continuation values become lists."""
    headers, types, rows = read_csv(path)
    groups = []
    for row in rows:
        row = row + [''] * (len(headers) - len(row))
        if row[0] != '' or not groups:
            groups.append([row])
        else:
            groups[-1].append(row)
    out = []
    for g in groups:
        d = {}
        for i, h in enumerate(headers):
            vals = [conv(r[i], types[i]) for r in g]
            if len(g) > 1 and any(v is not None for v in vals[1:]):
                d[h] = vals
            elif vals[0] is not None:
                d[h] = vals[0]
        out.append(d)
    return out


def index(rows, key='Name'):
    out = {}
    for r in rows:
        k = r.get(key)
        if isinstance(k, str) and k not in out:
            out[k] = r
    return out


def first(v):
    return v[0] if isinstance(v, list) else v


# ----------------------------------------------------------------------------------------------- texts
def load_texts(loc):
    def two_col(p):
        out = {}
        if not p.exists():
            return out
        _h, _t, rows = read_csv(p)
        for r in rows:
            if len(r) >= 2 and r[0]:
                out[r[0]] = r[1]
        return out
    en, de = two_col(loc / 'texts.csv'), two_col(loc / 'de.csv')
    patched = 0
    pp = loc / 'texts_patch.csv'
    if pp.exists():
        h, _t, rows = read_csv(pp)
        ie, idd = h.index('EN'), h.index('DE')
        for r in rows:
            if not r or not r[0]:
                continue
            if len(r) > ie and r[ie]:
                en[r[0]] = r[ie]
            if len(r) > idd and r[idd]:
                de[r[0]] = r[idd]
            patched += 1
    return en, de, patched


def norm_text(s):
    s = re.sub(r'<[^>]*>', ' ', s or '').replace('\\n', ' ').replace('\n', ' ')
    s = s.replace('‘', "'").replace('’', "'")
    return re.sub(r'\s+', ' ', s).strip(' :').upper()


# UI literals the bot reads today (German); matched against all DE texts (case/punctuation-insensitive)
BOT_DE_LITERALS = ['AUSWÄHLEN', 'WEITER', 'SPIELEN', 'NIEDERLAGE', 'SIEG!', 'SIEG', 'UNENTSCHIEDEN',
                   'Wenigste Trophäen', 'Meiste Trophäen', 'Neu laden', 'Spiel neu laden', 'Zurück in',
                   'Verbindungstrennung durch Inaktivität', "LOS GEHT'S", 'TESTSPIEL', 'Spielersuche',
                   'Match beginnt in', 'BRAWLBALL', 'RANGLISTE', 'GRATIS', 'TAGESSERIE', 'Erneut versuchen',
                   'ABBRECHEN', 'BEREIT', 'EINFORDERN', 'SCHLIESSEN', 'ZURÜCK', 'BESTÄTIGEN',
                   'Teamkamerad zurück in', 'hat ein Tor geschossen!', 'Verlängerung!', 'SHOP', 'BRAWLER',
                   'Trophäen', 'Inaktivitätswarnung! Bitte bewege deinen Brawler!', 'SELTEN', 'SUPERSELTEN',
                   'EPISCH', 'MYTHISCH', 'LEGENDÄR', 'Juwelenjagd', 'Kopfgeldjagd', 'Tresorraub', 'Solo-Showdown',
                   'Duo-Showdown', 'Heißer Bereich', 'K.-o.']
UI_TID_GROUPS = collections.OrderedDict([
    ('buttons', r'^TID_(OK|CANCEL|CLOSE|CONTINUE|GO|BATTLE|BACK|CONFIRM|CLAIM|RETRY|YES|NO|DONE|NEXT|SKIP|SELECT|'
                r'PLAY|EXIT|LEAVE|READY|OPEN|COLLECT|UPGRADE|BUY)$'),
    ('battle_end', r'^TID_BATTLE_END_'),
    ('battle_hud', r'^TID_(RESPAWNING|TEAM_MATE_RESPAWNING|GOAL|GOAL_MATCH_OVER|OVERTIME|BATTLE_INTRO_.*|AFK_.*|'
                   r'VICTORY_LABEL|DEFEAT_LABEL|DRAW_LABEL|LASER_BALL_.*)$'),
    ('matchmaking', r'^TID_(MATCHMAKING_.*|MATCHMAKE_.*|PLAYERS_IN_MM)$'),
    ('brawler_select', r'^TID_(HERO_SORTING_.*|SELECT_HERO_.*|HERO_INFO_SKIN_ACTIVATE|STAR_POWERS_PICK)$'),
    ('friendly_game', r'^TID_(SELECT_LOCATION_.*|BATTLE_LOG_FRIENDLY|TEAM_TYPE_INFO_.*)$'),
    ('errors_popups', r'^TID_(ERROR_POP_UP_.*|INFO_SERVER_ERROR.*)$'),
    ('game_modes', r'^TID_GAME_MODE_\d+$'),
    ('event_slots', r'^TID_EVENT_SLOT_NAME_\d+$'),
    ('class_archetypes', r'^TID_CLASS_ARCHETYPE_[A-Z_]+$'),
    ('rarities', r'^TID_RARITY_(HEADER|NAME)_\d+(_UPPER)?$'),
])


# ----------------------------------------------------------------------------------------------- summaries
def ms_to_s(v):
    return None if v is None else round(v / 1000.0, 3)


def projectile_summary(p):
    if not p:
        return None
    sp = p.get('Speed')
    out = {
        'name': p['Name'],
        'speed_units_s': sp, 'speed_tiles_s': None if sp is None else round(sp / TILE, 3),
        'radius_units': p.get('Radius', 0), 'radius_tiles': round((p.get('Radius') or 0) / TILE, 3),
        'lob': bool(p.get('Indirect')), 'constant_fly_time': bool(p.get('ConstantFlyTime')),
        'gravity': p.get('Gravity'),
        'pierces_characters': bool(p.get('PiercesCharacters')), 'pierces_walls': bool(p.get('PiercesEnvironment')),
        'passes_walls': bool(p.get('PassesEnvironment')), 'bouncing': bool(p.get('IsBouncing')),
        'boomerang_type': p.get('BoomerangType'), 'homing': bool(p.get('IsHomingMissile')),
        'is_beam': bool(p.get('IsBeam')), 'travel_type': p.get('TravelType'), 'early_ticks': p.get('EarlyTicks'),
        'damage_percent_start': p.get('DamagePercentStart'), 'damage_percent_end': p.get('DamagePercentEnd'),
        'scale_start': p.get('ScaleStart'), 'scale_end': p.get('ScaleEnd'),
        'pushback_strength': p.get('PushbackStrength'), 'stun_ms': p.get('StunLengthMS'),
        'chain_to_enemies': p.get('ChainsToEnemies'), 'spawn_area_effect': p.get('SpawnAreaEffectObject'),
        'on_create_area_effect': p.get('OnCreateAreaEffect'), 'spawn_character': p.get('SpawnCharacter'),
    }
    return {k: v for k, v in out.items() if v not in (None, False)}


def skill_summary(s, projectiles, area_effects):
    if not s:
        return None
    rng = first(s.get('CastingRange'))
    projs = [x for x in str(first(s.get('Projectiles')) or '').split(';') if x]
    out = {
        'name': s['Name'], 'behavior': s.get('BehaviorType'),
        'range_subtiles': rng, 'range_tiles': None if rng is None else round(rng / 3.0, 3),
        'max_casting_range_subtiles': s.get('MaxCastingRange'),
        'reload_ms': s.get('RechargeTime'), 'reload_s': ms_to_s(s.get('RechargeTime')), 'ammo': s.get('MaxCharge'),
        'damage': s.get('Damage'), 'damage_power11': None if s.get('Damage') is None else int(s['Damage'] * POWER11_MUL),
        'bullets_per_attack': s.get('NumBulletsInOneAttack'), 'ms_between_attacks': s.get('MsBetweenAttacks'),
        'spread': s.get('Spread'), 'attack_pattern': s.get('AttackPattern'), 'two_guns': s.get('TwoGuns'),
        'active_time_ms': s.get('ActiveTime'), 'cooldown_ms': s.get('Cooldown'), 'casting_time_ms': s.get('CastingTime'),
        'charge_type': s.get('ChargeType'), 'charge_speed_units_s': s.get('ChargeSpeed'),
        'hold_to_shoot': s.get('HoldToShoot'), 'can_move_while_attacking': s.get('CanMoveAtSameTime'),
        'always_cast_at_max_range': s.get('AlwaysCastAtMaxRange'), 'num_spawns': s.get('NumSpawns'),
        'summoned_characters': s.get('SummonedCharacters'), 'area_effect': s.get('AreaEffectObject'),
        'secondary_skill': s.get('SecondarySkill'), 'tid': s.get('TID'),
        'projectiles': [projectile_summary(projectiles.get(x)) or {'name': x} for x in projs],
    }
    ae = area_effects.get(s.get('AreaEffectObject') or '')
    if ae:
        out['area_effect_radius_units'] = first(ae.get('Radius'))
        out['area_effect_time_ms'] = first(ae.get('TimeMs'))
    return {k: v for k, v in out.items() if v not in (None, [], False)}


def named(tid, en, de):
    return {'tid': tid, 'en': en.get(tid), 'de': de.get(tid)} if tid else None


# ----------------------------------------------------------------------------------------------- maps
SWAP = str.maketrans({'1': '2', '2': '1', '6': '7', '7': '6'})


def rot180(grid):
    return [row[::-1].translate(SWAP) for row in grid[::-1]]


def mirror_lr(grid):
    return [row[::-1] for row in grid]


def mirror_tb(grid):
    return [row.translate(SWAP) for row in grid[::-1]]


def find_codes(grid, codes='0123456789'):
    pos = collections.defaultdict(list)
    for y, row in enumerate(grid):
        for x, ch in enumerate(row):
            if ch in codes:
                pos[ch].append([x, y])
    return dict(sorted(pos.items()))


def goal_geometry(grid):
    """Brawl Ball style goals: pockets framed by 'J' (invisible indestructible) at the top and bottom edge."""
    def pocket(rows):
        cols, last = None, None
        for y in rows:
            row = grid[y]
            if not (row and row[0] == 'J' and row[-1] == 'J'):
                break
            if cols is None:
                cols = [x for x, ch in enumerate(row) if ch != 'J']
            last = y
        if last is None or not cols:
            return None
        mouth = grid[last]
        return {'pocket_cols': [min(cols), max(cols)], 'pocket_rows': sorted([rows[0], last]),
                'mouth_row': last, 'mouth_open_cols': [x for x in range(min(cols), max(cols) + 1) if mouth[x] == '.']}

    h = len(grid)
    return {'top': pocket(list(range(0, h))), 'bottom': pocket(list(range(h - 1, -1, -1)))}


def ascii_grid(grid):
    w = len(grid[0])
    tens = ''.join(str(x // 10) if x >= 10 else ' ' for x in range(w))
    ones = ''.join(str(x % 10) for x in range(w))
    lines = ['    ' + tens, '    ' + ones]
    lines += ['%3d %s' % (y, row) for y, row in enumerate(grid)]
    return '\n'.join(lines)


# ----------------------------------------------------------------------------------------------- sprites (optional)
# Read-only parsers for the two texture containers. Nothing from the package is executed.
#   .sc  (SC2, version 5/6): 'SC' + u32 version (+ u16 pad for v6) + u32 metadata size + metadata flatbuffer, then one zstd
#        stream = chunks [u32 size][flatbuffer]: 0 data storage (strings, shape points), 1 exports (ids, name indices),
#        text fields, shapes, movie clips, (modifiers), textures (per texture: low-res + full-res KTX1/ASTC).
#        shape command = struct {u32 ?, u32 texture, u32 point count, u32 first point}; point = {f32 x, f32 y, u16 u, u16 v}.
#   .sctx: size-prefixed flatbuffer 'SCTX' header (MTLPixelFormat 204/208/212 = ASTC 4x4/6x6/8x8, w, h, mips) + mip
#        table + zstd ASTC data.
ASTC_GL = {0x93B0: (4, 4), 0x93B1: (5, 4), 0x93B2: (5, 5), 0x93B3: (6, 5), 0x93B4: (6, 6), 0x93B5: (8, 5), 0x93B6: (8, 6), 0x93B7: (8, 8)}
ASTC_MTL = {204: (4, 4), 205: (5, 4), 206: (5, 5), 207: (6, 5), 208: (6, 6), 210: (8, 5), 211: (8, 6), 212: (8, 8),
            186: (4, 4), 187: (5, 4), 188: (5, 5), 189: (6, 5), 190: (6, 6), 192: (8, 5), 193: (8, 6), 194: (8, 8)}
KTX_MAGIC = b'\xabKTX 11\xbb\r\n\x1a\n'
UI_SPRITE_RX = (r'^(virtuastick_|ulti_stick$|item_base_stick$|item_buffed_stick$|bonus_skill_stick$|button_ulti|'
                r'icon_overcharge_.*_ingame|icon_item_|ball_indicator$|ball_soccer_indicator$|icon_hud_|overcharge_icon|'
                r'icon_gear_|health_icon$|attack_icon$|ulti_icon$|icon_star_power|icon_starpower)')
SC_SPRITE_FILES = ('res/sc/level.sc', 'res/sc/hero_portraits.sc', 'res/sc/ui.sc', 'res/sc/effects_brawler.sc', 'res/sc/effects.sc')


def _u16(b, o):
    return struct.unpack_from('<H', b, o)[0]


def _u32(b, o):
    return struct.unpack_from('<I', b, o)[0]


def fb_fields(buf, tpos):
    vt = tpos - struct.unpack_from('<i', buf, tpos)[0]
    vsize = _u16(buf, vt)
    f = {}
    for k in range((vsize - 4) // 2):
        o = _u16(buf, vt + 4 + 2 * k)
        if o:
            f[k] = tpos + o
    return f


def _fb_vec(buf, tbl, k):
    f = fb_fields(buf, tbl)
    if k not in f:
        return None, 0
    p = f[k]
    v = p + _u32(buf, p)
    return v + 4, _u32(buf, v)


def _fb_tables(buf, tbl, k):
    va, n = _fb_vec(buf, tbl, k)
    return [va + 4 * i + _u32(buf, va + 4 * i) for i in range(n)] if va else []


def decode_ktx(buf, j, texture2ddecoder, Image):
    hdr = struct.unpack_from('<13I', buf, j + 12)
    ifmt, w, h, kv = hdr[4], hdr[6], hdr[7], hdr[12]
    if ifmt not in ASTC_GL:
        return None
    q = j + 64 + kv
    size = _u32(buf, q)
    bw, bh = ASTC_GL[ifmt]
    raw = texture2ddecoder.decode_astc(buf[q + 4:q + 4 + size], w, h, bw, bh)
    return Image.frombytes('RGBA', (w, h), raw, 'raw', 'BGRA')


def decode_sctx(b, zstandard, texture2ddecoder, Image):
    hsz = _u32(b, 0)
    fb = b[4:4 + hsz]
    if fb[4:8] != b'SCTX':
        raise ValueError('not an SCTX texture')
    f = fb_fields(fb, _u32(fb, 0))
    fmt = _u32(fb, f[1])
    w, h = _u16(fb, f[2]), _u16(fb, f[3])
    total = _u32(fb, f[7]) if 7 in f else 1 << 27
    q = 4 + hsz
    data = b[q + 4 + _u32(b, q):]
    if data[:4] == b'\x28\xb5\x2f\xfd':
        data = zstandard.ZstdDecompressor().decompress(data, max_output_size=total)
    bw, bh = ASTC_MTL[fmt]
    n0 = ((w + bw - 1) // bw) * ((h + bh - 1) // bh) * 16
    raw = texture2ddecoder.decode_astc(data[:n0], w, h, bw, bh)
    return Image.frombytes('RGBA', (w, h), raw, 'raw', 'BGRA')


class SC2:
    """Minimal SC2 reader: export names -> movie clip -> shapes -> bitmap quads in the texture atlases."""

    def __init__(self, b, zstandard):
        if b[:2] != b'SC':
            raise ValueError('not an SC file')
        ver = _u32(b, 2)
        ho = 6 if ver < 6 else 8
        msz = _u32(b, ho)
        rest = b[ho + 4 + msz:]
        i = rest.find(b'\x28\xb5\x2f\xfd')
        self.pay = zstandard.ZstdDecompressor().decompressobj().decompress(rest[i:])
        pay = self.pay
        offs, o = [], 0
        while o + 4 <= len(pay):
            sz = _u32(pay, o)
            if sz == 0 or o + 4 + sz > len(pay):
                break
            offs.append(o)
            o += 4 + sz
        self.chunks = [(o + 4, pay[o + 4:o + 4 + _u32(pay, o)]) for o in offs]
        ds = self.chunks[0][1]
        r = _u32(ds, 0)
        va, n = _fb_vec(ds, r, 0)
        self.strings = []
        for k in range(n):
            e = va + 4 * k
            so = e + _u32(ds, e)
            self.strings.append(ds[so + 4:so + 4 + _u32(ds, so)].decode('utf-8', 'replace'))
        pa, pn = _fb_vec(ds, r, 5)
        self.points = ds[pa:pa + pn] if pa else b''
        ex = self.chunks[1][1]
        r = _u32(ex, 0)
        ia, n = _fb_vec(ex, r, 0)
        na, _ = _fb_vec(ex, r, 1)
        self.exports = {}
        for k in range(n):
            nm = self.strings[_u32(ex, na + 4 * k)]
            self.exports.setdefault(nm, _u16(ex, ia + 2 * k))
        self.shapes, self.clips, self.tex = {}, {}, []
        for ci, (base, buf) in enumerate(self.chunks[2:]):
            try:
                r = _u32(buf, 0)
                tabs = _fb_tables(buf, r, 0)
                if not tabs:
                    continue
                keys = set()
                for t in tabs[:50]:
                    keys |= set(fb_fields(buf, t))
            except struct.error:
                continue
            last = ci == len(self.chunks) - 3
            if not last and keys <= {0, 1}:                       # shapes: {0: id, 1: [command]}
                for t in tabs:
                    f = fb_fields(buf, t)
                    sid = _u16(buf, f[0]) if 0 in f else 0
                    ca, cn = _fb_vec(buf, t, 1)
                    cmds = []
                    for c in range(cn or 0):
                        _unk, tex, cnt, st = struct.unpack_from('<4I', buf, ca + 16 * c)
                        cmds.append((tex, cnt, st))
                    self.shapes[sid] = cmds
            elif not last and (5 in keys or 7 in keys):           # movie clips: {0: id, 5: [u16 child ids], ...}
                for t in tabs:
                    f = fb_fields(buf, t)
                    mid = _u16(buf, f[0]) if 0 in f else 0
                    ca, cn = _fb_vec(buf, t, 5)
                    self.clips[mid] = [_u16(buf, ca + 2 * c) for c in range(cn or 0)]
            elif last:                                            # textures: {0: low-res, 1: full-res} -> KTX vector
                found = []
                for t in tabs:
                    f = fb_fields(buf, t)
                    best = None
                    for k in (1, 0):
                        if k not in f:
                            continue
                        sub = f[k] + _u32(buf, f[k])
                        try:
                            sf = fb_fields(buf, sub)
                        except struct.error:
                            continue
                        for kk in (0, 4):
                            if kk in sf:
                                vv = sf[kk] + _u32(buf, sf[kk])
                                if buf[vv + 4:vv + 8] == KTX_MAGIC[:4]:
                                    best = base + vv + 4
                                    break
                        if best:
                            break
                    found.append(best)
                if found and any(found):
                    self.tex = found
        self._img = {}

    def point(self, i):
        return struct.unpack_from('<ffHH', self.points, 12 * i)

    def texture(self, k, texture2ddecoder, Image):
        if k not in self._img:
            pos = self.tex[k] if k < len(self.tex) else None
            self._img[k] = decode_ktx(self.pay, pos, texture2ddecoder, Image) if pos is not None else None
        return self._img[k]

    def shapes_of(self, cid, depth=0, max_children=None):
        if cid in self.shapes:
            return [cid]
        if cid not in self.clips or depth > 4:
            return []
        ch = self.clips[cid]
        if max_children and len(ch) > max_children:
            ch = ch[:1]                       # animated clip: approximate with the first child
        out = []
        for c in ch:
            out += self.shapes_of(c, depth + 1, max_children)
        return out

    def render(self, name, texture2ddecoder, Image, ImageDraw, max_children=8, max_side=2048):
        eid = self.exports.get(name)
        if eid is None:
            return None, {}
        sids = self.shapes_of(eid, 0, max_children)
        quads = []
        for sid in sids:
            for tex, cnt, st in self.shapes.get(sid, []):
                pts = [self.point(st + k) for k in range(cnt)]
                if len(pts) >= 3:
                    quads.append((tex, pts))
        if not quads:
            return None, {}
        xs = [p[0] for _, pts in quads for p in pts]
        ys = [p[1] for _, pts in quads for p in pts]
        minx, miny, maxx, maxy = min(xs), min(ys), max(xs), max(ys)
        mats, scale = [], 0.0
        for tex, pts in quads:
            img = self.texture(tex, texture2ddecoder, Image)
            if img is None:
                continue
            W, H = img.size
            (x0, y0, u0, v0), (x1, y1, u1, v1), (x2, y2, u2, v2) = pts[0], pts[1], pts[2]
            for alt in pts[3:]:
                if abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)) > 1e-6:
                    break
                x2, y2, u2, v2 = alt
            det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(det) < 1e-9:
                continue
            U = [u * W / 65535.0 for u in (u0, u1, u2)]
            Vv = [v * H / 65535.0 for v in (v0, v1, v2)]
            # affine xy -> uv:  u = a*x + b*y + c
            a = ((U[1] - U[0]) * (y2 - y0) - (U[2] - U[0]) * (y1 - y0)) / det
            b_ = ((U[2] - U[0]) * (x1 - x0) - (U[1] - U[0]) * (x2 - x0)) / det
            c = U[0] - a * x0 - b_ * y0
            d = ((Vv[1] - Vv[0]) * (y2 - y0) - (Vv[2] - Vv[0]) * (y1 - y0)) / det
            e = ((Vv[2] - Vv[0]) * (x1 - x0) - (Vv[1] - Vv[0]) * (x2 - x0)) / det
            f_ = Vv[0] - d * x0 - e * y0
            scale = max(scale, abs(a * e - b_ * d) ** 0.5)
            mats.append((img, pts, (a, b_, c, d, e, f_)))
        if not mats or scale <= 0:
            return None, {}
        s = scale
        Wc, Hc = max(1, int(round((maxx - minx) * s))), max(1, int(round((maxy - miny) * s)))
        if max(Wc, Hc) > max_side:
            s *= max_side / float(max(Wc, Hc))
            Wc, Hc = max(1, int(round((maxx - minx) * s))), max(1, int(round((maxy - miny) * s)))
        canvas = Image.new('RGBA', (Wc, Hc), (0, 0, 0, 0))
        for img, pts, (a, b_, c, d, e, f_) in mats:
            coeffs = (a / s, b_ / s, a * minx + b_ * miny + c, d / s, e / s, d * minx + e * miny + f_)
            layer = img.transform((Wc, Hc), Image.AFFINE, coeffs, resample=Image.BILINEAR)
            mask = Image.new('L', (Wc, Hc), 0)
            cx, cy = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
            ring = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))     # points come in strip order
            ImageDraw.Draw(mask).polygon([((p[0] - minx) * s, (p[1] - miny) * s) for p in ring], fill=255)
            clear = Image.new('RGBA', (Wc, Hc), (0, 0, 0, 0))
            canvas = Image.alpha_composite(canvas, Image.composite(layer, clear, mask))
        info = {'shapes': len(sids), 'bitmaps': len(mats), 'approximate': len(mats) > 1}
        return canvas, info


def glb_texture_refs(path):
    """Texture file names referenced inside a .glb (plain byte scan of the FLA2 chunk strings)."""
    try:
        b = path.read_bytes()
    except OSError:
        return []
    refs = []
    for m in re.finditer(rb'sc3d/([A-Za-z0-9_\-]+\.sctx)', b):
        n = m.group(1).decode('ascii')
        if 'lightmap' not in n and n not in refs:
            refs.append(n)
    return refs


def sprite_plan(tables, brawlers):
    """Which sc3d files are needed: default skin textures/models of every brawler, ball, Brawl Ball themes."""
    skins = index(tables.get('skins', []))
    confs = index(tables.get('skin_confs', []))
    chars = index(tables.get('characters', []))
    plan = {'brawler_skins': {}, 'ball': {}, 'themes': {}}
    for key, b in brawlers.items():
        for nm in [b['internal_name']] + list(b.get('other_forms', [])):
            sk = skins.get((chars.get(nm) or {}).get('DefaultSkin') or '') or {}
            conf = confs.get(sk.get('Conf') or '') or {}
            plan['brawler_skins'][nm] = {'key': key, 'skin': sk.get('Name'), 'texture': sk.get('DiffuseTexture'), 'model': conf.get('Model')}
    for nm in ('BallDefault', 'ChargeBallArena'):
        sk = skins.get(nm) or {}
        conf = confs.get(sk.get('Conf') or nm) or {}
        plan['ball'][nm] = {'texture': sk.get('DiffuseTexture'), 'model': conf.get('Model')}
    for th in tables.get('location_themes', []):
        if th.get('Disabled'):
            continue
        models = []
        for col in ('Wall1Model', 'Wall2Model', 'CrateModel', 'BarrelModel', 'Grass', 'FenceModel', 'IndestructibleModel', 'WaterTileModel', 'GroundModel'):
            for m in names_of(th.get(col)):
                m = m.split('/')[-1]
                if m.endswith('.glb') and m not in models:
                    models.append(m)
        plan['themes'][th['Name']] = models
    files = set(SC_SPRITE_FILES)
    for e in list(plan['brawler_skins'].values()) + list(plan['ball'].values()):
        if e.get('texture'):
            files.add('res/sc3d/' + e['texture'])
        if e.get('model'):
            files.add('res/sc3d/' + e['model'])
    for ms in plan['themes'].values():
        files.update('res/sc3d/' + m for m in ms)
    return plan, files


def extract_sprites(root, out_dir, tables, brawlers, en, zf=None, prefix=None):
    """Decode sprites/textures into out_dir/<category>/ and return the sprites.json index (dict)."""
    try:
        import zstandard
        import texture2ddecoder
        from PIL import Image, ImageDraw
    except ImportError as e:
        print('  --sprites skipped (missing optional dependency: %s)' % e)
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    plan, _files = sprite_plan(tables, brawlers)
    index_ = []
    errors = []
    sc3d = root / 'res' / 'sc3d'

    def save(img, cat, name, **meta_):
        d = out_dir / cat
        d.mkdir(parents=True, exist_ok=True)
        fn = d / (re.sub(r'[^A-Za-z0-9_.\-]+', '_', name) + '.png')
        img.save(fn, optimize=False)
        e = {'file': fn.relative_to(out_dir).as_posix(), 'category': cat, 'width': img.size[0], 'height': img.size[1]}
        e.update({k: v for k, v in meta_.items() if v is not None})
        index_.append(e)
        return fn

    sctx_cache = {}

    def sctx(name):
        if name not in sctx_cache:
            p = sc3d / name
            try:
                sctx_cache[name] = decode_sctx(p.read_bytes(), zstandard, texture2ddecoder, Image) if p.exists() else None
            except Exception as ex:   # untrusted data: never crash because of one texture
                errors.append('%s: %s' % (name, ex))
                sctx_cache[name] = None
        return sctx_cache[name]

    # 1) brawler default skins (3D UV textures); forms sharing a texture with their brawler are listed once
    seen_tex = {}
    for nm, e in sorted(plan['brawler_skins'].items()):
        texs = [e['texture']] if e.get('texture') else glb_texture_refs(sc3d / (e.get('model') or '_'))[:1]
        for t in texs:
            if (e['key'], t) in seen_tex:
                seen_tex[(e['key'], t)].setdefault('also_used_by', []).append(nm)
                continue
            img = sctx(t)
            if img is not None:
                save(img, 'brawlers_3d', '%s__%s' % (e['key'].replace(' ', '_'), t[:-5]), brawler=e['key'], internal_name=nm,
                     skin=e.get('skin'), source='res/sc3d/' + t, kind='3D model UV texture (default skin)', model=e.get('model'))
                seen_tex[(e['key'], t)] = index_[-1]
    # 2) ball (normal + charged)
    for nm, e in plan['ball'].items():
        texs = [e['texture']] if e.get('texture') else glb_texture_refs(sc3d / (e.get('model') or '_'))
        for t in texs:
            img = sctx(t)
            if img is not None:
                save(img, 'ball', t[:-5], source='res/sc3d/' + t, skin=nm, model=e.get('model'),
                     kind='Brawl Ball UV texture (%s)' % ('charged' if 'charged' in t else 'normal'))
    # 3) Brawl Ball / map themes: environment textures referenced by the wall / bush / ground models
    theme_tex = {}
    for th, models in sorted(plan['themes'].items()):
        for m in models:
            for t in glb_texture_refs(sc3d / m):
                theme_tex.setdefault(t, set()).add(th)
    for t, ths in sorted(theme_tex.items()):
        img = sctx(t)
        if img is not None:
            save(img, 'themes_3d', t[:-5], source='res/sc3d/' + t, themes=sorted(ths), kind='3D environment texture used by theme tile models')
    # 4) 2D sprites from SC2 files
    theme_colors = {}
    chars = index(tables.get('characters', []))
    tiles = {t.get('TileCode'): t.get('BaseExportName') for t in tables.get('tiles', []) if t.get('BaseExportName') not in (None, 'custom')
             and t.get('TileCode') not in ('.', '-')}
    themes = {t['Name']: t for t in tables.get('location_themes', [])}
    portrait_owner = {}
    for key, b in brawlers.items():
        c = chars.get(b['internal_name']) or {}
        if c.get('IconExportName'):
            portrait_owner[c['IconExportName']] = key
    for rel in SC_SPRITE_FILES:
        p = root / rel
        if not p.exists():
            continue
        try:
            sc = SC2(p.read_bytes(), zstandard)
        except Exception as ex:
            errors.append('%s: %s' % (rel, ex))
            continue
        base = p.stem
        if base == 'level':
            names = sorted(sc.exports)
            cat = 'level_tiles'
        elif base == 'hero_portraits':
            names = sorted(sc.exports)
            cat = 'portraits'
        elif base == 'ui':
            rx = re.compile(UI_SPRITE_RX)
            names = sorted(n for n in sc.exports if rx.search(n))
            cat = 'ui'
        else:
            # projectiles of playable brawlers (main / super / gadgets) from projectiles_skin
            want = {}
            for ps in tables.get('projectiles_skin', []):
                if (ps.get('FileName') or '').endswith(base + '.sc'):
                    for col in ('BlueExportName', 'RedExportName'):
                        if ps.get(col):
                            want[ps[col]] = ps.get('LogicProjectile')
            used = set()
            for b in brawlers.values():
                c = chars.get(b['internal_name']) or {}
                for skn in (c.get('WeaponSkill'), c.get('UltimateSkill')):
                    sk_ = index(tables.get('skills', [])).get(skn or '') or {}
                    used.update(names_of(sk_.get('Projectiles')))
            names = sorted(n for n, lp in want.items() if lp in used and n in sc.exports)
            cat = 'projectiles'
        n_ok = 0
        for nm in names:
            try:
                img, info = sc.render(nm, texture2ddecoder, Image, ImageDraw)
            except Exception as ex:
                errors.append('%s/%s: %s' % (rel, nm, ex))
                continue
            if img is None:
                continue
            meta_ = dict(source='%s#%s' % (rel, nm), kind={'level_tiles': '2D map tile sprite (map preview / editor)',
                                                          'portraits': 'brawler portrait icon', 'ui': 'UI / HUD sprite',
                                                          'projectiles': '2D projectile sprite (frame 0, approximate)'}[cat],
                         approximate=info.get('approximate') or (cat == 'projectiles') or None)
            if cat == 'portraits':
                own = portrait_owner.get(nm.replace('_big', '').replace('_small', '')) or portrait_owner.get(nm)
                if own is None:
                    mm = re.match(r'hero_icons?_(.+?)_(big|small)$', nm)
                    if mm:
                        cand = mm.group(1).replace('_', ' ')
                        own = cand if cand in brawlers else None
                meta_['brawler'] = own
            if cat == 'projectiles':
                lp = None
                for ps in tables.get('projectiles_skin', []):
                    if nm in (ps.get('BlueExportName'), ps.get('RedExportName')):
                        lp = ps.get('LogicProjectile')
                        break
                meta_['projectile'] = lp
                meta_['team_color'] = 'blue' if 'blue' in nm else 'red' if 'red' in nm else None
            save(img, cat, nm, **meta_)
            n_ok += 1
            if cat == 'level_tiles':
                for th, row in themes.items():
                    pre = row.get('TileSetPrefix')
                    if not pre or row.get('Disabled'):
                        continue
                    for code, bname in tiles.items():
                        if nm == '%s%s_mid_1' % (pre, bname) or (code in 'NEa' and nm == '%s%s_mid_1' % (pre, bname)):
                            px = [q for q in img.getdata() if q[3] > 200]
                            if px:
                                theme_colors.setdefault(th, {})[code] = [round(sum(q[i] for q in px) / len(px)) for i in range(3)]
        if base in ('level', 'hero_portraits'):          # also keep the whole atlas sheets
            for k in range(len(sc.tex)):
                img = sc.texture(k, texture2ddecoder, Image)
                if img is not None:
                    save(img, cat, '_atlas_%s_%d' % (base, k), source=rel, kind='full texture atlas sheet')
        print('  sprites %s: %d exports rendered' % (rel, n_ok))
        sc._img.clear()
    counts = collections.Counter(e['category'] for e in index_)
    return {'files': index_, 'counts': dict(counts), 'errors': errors, 'theme_colors': theme_colors}


# ----------------------------------------------------------------------------------------------- mechanics (attacks, supers, ...)
# Everything below works on the parsed tables only. Units are always converted (tiles, tiles/s, seconds) AND the raw
# table value is kept (`raw` dicts, `*_units`, `*_raw`). Interpretations that are not provable from the tables are
# listed in ASSUMPTIONS and referenced by key from the JSON files.
TICKS_PER_S = 1000 // TICK_MS
SUPER_FULL_CHARGE = 4000      # ASSUMPTION 'super_full_charge' (code constant, not in any table)
ASSUMPTIONS = collections.OrderedDict([
    ('super_full_charge',
     'A full Super bar = 4000 charge points (code constant, not in the tables). Charge per hit = power-1 damage of the hit '
     'x characters.UltiChargeMul / 100 (super hits: x UltiChargeUltiMul / 100). Evidence: per-hit charge is damage based in '
     'the data (projectiles IgnoreDamageChangeForUltiCharge, skills DamageForUlti, status effects UltiChargePercent = share '
     'of DoT damage that charges); with 4000, Colt needs 12 bullets and Darryl/Edgar (ChargeUltiAutomatically 132/s) '
     'charge automatically in ~30 s, which matches observed gameplay. Calibrate once on screen if exactness matters.'),
    ('spread_degrees',
     'skills.Spread for fan patterns (AttackPattern empty, NumBulletsInOneAttack > 1) is taken as the total fan angle in '
     'degrees (logic angles in these tables are degrees, e.g. WeaponTrackingAngleDegrees). For Sweep/Swipe patterns it is '
     'the sweep angle; for DiceFive/Bundle area patterns it is a scatter distance, NOT an angle.'),
    ('bursts',
     'Projectiles fired per attack = NumBulletsInOneAttack x floor(ActiveTime / MsBetweenAttacks) (min 1). Verified: Colt 6 '
     '(main) / 12 (super), El Primo 4 punches, Rico 5, Leon 4, Rosa 3, Brock super 9 rockets, Barley super 5 bottles. First '
     'shot at t=0 if ExecuteFirstAttackImmediately, else after MsBetweenAttacks (wind-up, e.g. Frank).'),
    ('area_damage_override',
     'An area effect spawned by a hero projectile/skill uses the SKILL damage (area Damage column is only used when '
     'DontOverrideDmg is set or the area is spawned without a skill, e.g. by items/gadgets). Inferred from the '
     'DontOverrideDmg flag and from many areas having no Damage column.'),
    ('subtile_distances',
     'BulletExplosionBulletDistance, ChainTravelDistance, DistanceAddFromBounce/MaxDistanceBounces and accessories '
     'Range/RequirePetDistance are assumed to be in sub-tiles (1/3 tile) like CastingRange; *_tiles_if_subtiles = raw / 3.'),
    ('pushback',
     'PushbackStrength / ChargePushback are raw knock-back impulses (negative = pull towards the source); the travelled '
     'distance is computed by code that is not in the tables. Compare values relatively (Shelly super 70, Bull 130, '
     'Dynamike super 150, Gene gadget 150).'),
    ('dot_area_tick',
     "Area effects of Type 'Dot'/'Heal'/'HealAndDamage': Damage is per damage tick; the tick period is not in the tables "
     '(1 s is the usual value). StatusEffectTickInterval (ticks) is how often the area (re)applies its status effects.'),
    ('value_placeholders',
     'Card descriptions: <!path> placeholders are resolved from the tables (desc_*_resolved). <VALUEn> placeholders are '
     'formatted by card-type specific client code (e.g. Colt "attack_range" Value 3 sub-tiles is shown as +11 %); they '
     'are rendered as {VALUEn=raw} so nothing is silently converted.'),
])

SKILL_CLIENT_COLS = {'AttackEffect', 'OverchargedAttackEffect', 'UseEffect', 'OverchargedUseEffect', 'LoopEffect', 'LoopEffect2',
                     'OverchargedLoopEffect', 'OverchargedLoopEffect2', 'ChargeMoveSound', 'EndEffect', 'OverchargedEndEffect',
                     'ButtonSWF', 'ButtonExportName', 'ButtonExportNameBlue', 'CastingEffect', 'DefaultSkin',
                     'OverrideMusicWhenEquipped', 'BotUsageHint'}
CHAR_LOGIC_COLS = ('Type', 'Speed', 'Hitpoints', 'CollisionRadius', 'WeaponSkill', 'UltimateSkill', 'OverchargedUltimateSkill',
                   'AutoAttackRange', 'AutoAttackSpeedMs', 'AutoAttackDamage', 'AutoAttackProjectile', 'AutoAttackProjectileSpread',
                   'AutoAttackBulletsPerShot', 'AutoAttackTicksBetweenBurstShots', 'AutoAttackMode', 'DelayTicksFirstAttack',
                   'OverchargedAutoAttackProjectile', 'UltiChargeMul', 'UltiChargeUltiMul', 'OverchargeChargeMul',
                   'OverchargePassiveChargeMul', 'OverchargeDamagePercent', 'OverchargeSpeedPercent', 'OverchargeShieldPercent',
                   'ChargeUltiFromDamage', 'ChargeUltiAutomatically', 'ChargeUltiFromHealing', 'UltiChargeInitial', 'UltiUses',
                   'RetainPartialUltiUses', 'Pet', 'AltPet', 'SecondaryPet', 'ExtraMinions', 'PetAutoSpawnDelay', 'Traits',
                   'Components', 'StatusEffect', 'AreaEffect', 'DeathAreaEffect', 'DeathOverchargedAreaEffect', 'CanWalkOverWater',
                   'RegeneratePerSecond', 'HealthPromilleLostPerSecond', 'LifeTimeTicks', 'MovementType', 'CarryableType',
                   'IsNeutral', 'LowPriorityTarget', 'UniqueProperty', 'UniquePropertyValue1', 'UniquePropertyValue2',
                   'OrbitingRadius', 'OrbitingAngularSpeed', 'PowerLevelsType', 'PowerLevelsSpeedBuff', 'Scale', 'BuddyCharacter')
CARD_CLIENT_COLS = {'IconSWF', 'IconExportName', 'PowerIcon1ExportName', 'PowerIcon2ExportName', 'DirectPurchasePrice',
                    'PowerNumberTID', 'PowerNumber2TID', 'PowerNumber3TID', 'PowerNumber4TID', 'SortOrder', 'LockedForChronos'}
ATTACK_PATTERNS = {
    None: 'all bullets of one burst leave together, evenly spread over Spread degrees (fan/cone if > 1 bullet)',
    'Sweep': 'successive shots sweep across the Spread angle (e.g. Leon)',
    'Swipe': 'successive shots alternate slightly left/right (e.g. Rico)',
    'SwipeMinigun': 'continuous spray alternating inside the Spread angle (e.g. Pam)',
    'EvenWave': 'bullets of a burst evenly spaced, fired as a wave',
    '360': 'bullets fired in a full circle around the brawler',
    'Bundle': 'tight bundle of bullets with small random scatter',
    'DiceFive': 'projectiles land on the five points of a dice face around the target point (Brock/Barley supers); '
                'Spread = scatter distance',
    'FullSpreadFromStart': 'bullets start at full spread immediately',
    'VFormation': 'bullets in a V formation', 'CenterWithParallelSides': 'one centre bullet plus parallel side bullets',
    'CustomDegree': 'bullets at custom angles', 'SidesToCenter': 'shots move from the sides of the spread to the centre',
    'O': 'ring formation', 'Sequence': 'different projectile per step of a sequence', 'Trident': 'three-pronged spread',
    'HoldToIncreaseRange': 'hold the button to increase range', 'HoldToFocus': 'hold to narrow the spread',
    'HoldToBuildUpDamage': 'hold to charge up damage (charge-up attack)', 'HoldToBuildUpDamageAndAoe': 'hold to charge damage and area',
    'RotatingStream': 'rotating stream of bullets', 'Sand': 'wide sand cloud', 'SequenceIncreaseSpread': 'spread grows per step',
    'ChangingProjectile': 'projectile type changes between shots', 'DropToFacingDirection': 'drops objects in facing direction',
    'EvenWaveWithAlternateMiddleProjectile': 'even wave whose middle projectile alternates',
}


def r3(v, nd=3):
    return None if v is None else round(v, nd)


def _conv(v, div, nd=3):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, list):
        return [_conv(x, div, nd) for x in v]
    if not isinstance(v, (int, float)):
        return None
    return round(v / div, nd)


def u2t(v):            # game units -> tiles
    return _conv(v, float(TILE))


def sub2t(v):          # sub-tiles (1/3 tile) -> tiles
    return _conv(v, 3.0)


def tk2s(v):           # logic ticks -> seconds
    return _conv(v, float(TICKS_PER_S))


def ms2s(v):
    return _conv(v, 1000.0)


def p11(v):
    if isinstance(v, list):
        return [p11(x) for x in v]
    return int(v * POWER11_MUL) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def as_num(v):
    """'800' / '800;1000' / 800 / list -> number or list of numbers (strings kept)."""
    if v is None or isinstance(v, (bool, int, float)):
        return v
    if isinstance(v, list):
        return [as_num(x) for x in v]
    s = str(v).strip()
    if ';' in s:
        return [as_num(x) for x in s.split(';') if x != '']
    for f in (int, float):
        try:
            return f(s)
        except ValueError:
            pass
    return s


def names_of(v):
    """'A;B' / ['A', None, 'B'] -> ['A', 'B']"""
    if v is None or isinstance(v, (bool, int, float)):
        return []
    if isinstance(v, list):
        out = []
        for x in v:
            out += names_of(x)
        return out
    return [x for x in str(v).split(';') if x]


def clean(d):
    return {k: v for k, v in d.items() if v not in (None, [], {}, False, '')}


def first_num(v):
    v = as_num(v)
    while isinstance(v, list):
        v = next((x for x in v if x is not None), None)
    return v


class Mech:
    """Resolves skills / projectiles / area effects / status effects / characters into plain-number dicts."""

    MAX_DEPTH = 4

    def __init__(self, tables, en, de):
        self.t = tables
        self.en, self.de = en, de
        g = lambda n: index(tables.get(n, []))      # noqa: E731
        self.ch, self.sk, self.pj = g('characters'), g('skills'), g('projectiles_logic')
        self.ae, self.se, self.tr = g('area_effects_logic'), g('status_effects_logic'), g('traits')
        self.acc, self.comp, self.items = g('accessories'), g('components_logic'), g('items_logic')
        self.carry = g('carryables')
        self.actions = g('actions')
        # projectile -> component link lives in the client table projectiles_skin (LogicProjectile, Components)
        self.pj_comp = {r.get('LogicProjectile'): r.get('Components') for r in tables.get('projectiles_skin', []) if r.get('Components')}
        self.cards = tables.get('cards', [])
        self.unresolved = collections.Counter()

    @staticmethod
    def raw(row, drop=()):
        return {k: v for k, v in row.items() if k != 'Name' and k not in drop and v is not None}

    # ---------------------------------------------------------------- status effects
    def status(self, name, depth=0):
        if not name:
            return None
        s = self.se.get(name)
        if not s:
            return {'name': name, 'missing': True}
        dur, rate = s.get('DurationTicks'), s.get('TriggerRate')
        dmg, heal = s.get('Damage'), s.get('Healing')
        per_s = (TICKS_PER_S / rate) if rate else None
        cat = []
        if s.get('FullStun'):
            cat.append('stun')
        if s.get('LosePlayerControl') and not s.get('FullStun'):
            cat.append('lose_control')
        if s.get('SpeedReducePercent') or s.get('SpeedReduceAbsolute'):
            cat.append('slow')
        if s.get('SpeedBoostPercent') or s.get('SpeedBoostAbsolute') or s.get('BaseSpeedIncreasePercent'):
            cat.append('speed_boost')
        if dmg:
            cat.append('dot' if rate else 'damage')
        if heal:
            cat.append('hot')
        for col, c in (('ShieldPercent', 'shield'), ('DamageBoostPercent', 'damage_boost'), ('DamageReducePercent', 'damage_dealt_reduction'),
                       ('DamageReceivedBoostPercent', 'vulnerability'), ('Invisibility', 'invisibility'), ('Silence', 'silence'),
                       ('Taunt', 'taunt'), ('CcImmunity', 'cc_immunity'), ('AttackImmunity', 'attack_immunity'), ('Stasis', 'stasis'),
                       ('Cleanse', 'cleanse'), ('DecreaseReloadTimePercent', 'reload_boost'), ('UltiChargeBoostPercent', 'super_charge_boost'),
                       ('MoveThroughWalls', 'move_through_walls')):
            if s.get(col):
                cat.append(c)
        out = {
            'name': name, 'category': cat,
            'duration_s': None if dur is None or dur >= 99999 else tk2s(dur), 'permanent': bool(dur and dur >= 99999),
            'tick_interval_s': tk2s(rate),
            'damage_per_tick': dmg, 'damage_per_tick_power11': p11(dmg) if dmg and s.get('ScaleWithUpgrades') else None,
            'dps': round(dmg * per_s, 1) if dmg and per_s else None,
            'total_damage': round(dmg * (dur // rate + (1 if s.get('TriggerOnFirstTick') else 0))) if dmg and rate and dur and dur < 99999 else None,
            'heal_per_tick': heal, 'hps': round(heal * per_s, 1) if heal and per_s else None,
            'slow_pct': s.get('SpeedReducePercent'), 'slow_abs_tiles_s': u2t(s.get('SpeedReduceAbsolute')),
            'speed_boost_pct': s.get('SpeedBoostPercent'), 'speed_boost_abs_tiles_s': u2t(s.get('SpeedBoostAbsolute')),
            'base_speed_increase_pct': s.get('BaseSpeedIncreasePercent'),
            'shield_pct': s.get('ShieldPercent'), 'damage_dealt_reduce_pct': s.get('DamageReducePercent'),
            'damage_boost_pct': s.get('DamageBoostPercent'), 'damage_taken_increase_pct': s.get('DamageReceivedBoostPercent'),
            'reload_faster_pct': s.get('DecreaseReloadTimePercent'), 'ammo_reduce_pct': s.get('AmmoReducePercent'),
            'super_charge_from_dot_pct': s.get('UltiChargePercent'), 'super_charge_boost_pct': s.get('UltiChargeBoostPercent'),
            'max_health_pct_damage': s.get('DamageMaxHealthPercent'),
            'stun': bool(s.get('FullStun')), 'lose_control': bool(s.get('LosePlayerControl')),
            'refreshable': bool(s.get('Refreshable')), 'stacking': bool(s.get('Stacking')), 'debuff': bool(s.get('IsDebuff')),
            'cancel_on_damage': bool(s.get('CancelOnDamage')),
            'scales_with_power': bool(s.get('ScaleWithUpgrades')),
            'raw': self.raw(s),
        }
        if depth < self.MAX_DEPTH:
            ch = [self.status(x, depth + 1) for x in names_of(s.get('ChainStatusEffect')) + names_of(s.get('ChainStatusEffect2'))]
            out['chain'] = [c for c in ch if c]
            if s.get('SpawnAreaEffectOnDeath'):
                out['area_on_death'] = self.area(s['SpawnAreaEffectOnDeath'], depth + 1)
        return clean(out)

    # ---------------------------------------------------------------- area effects
    def area(self, name, depth=0):
        if not name:
            return None
        a = self.ae.get(name)
        if not a:
            return {'name': name, 'missing': True}
        r = as_num(a.get('Radius'))
        dmg = a.get('Damage')
        typ = a.get('Type')
        out = {
            'name': name, 'type': typ,
            'radius_tiles': u2t(r), 'radius_units': r, 'duration_s': ms2s(a.get('TimeMs')),
            'damage': dmg if isinstance(dmg, (int, float)) and dmg > 0 else None,
            'heal': -dmg if isinstance(dmg, (int, float)) and dmg < 0 else None,
            'uses_own_damage': bool(a.get('DontOverrideDmg')),
            'inner_radius_damage_pct': a.get('InnerRadiusDamagePercent'), 'border_width_tiles': u2t(a.get('BorderWidth')),
            'damage_scale_type': a.get('DamageScaleType'),
            'damage_pct_near_far': [a.get('DamageScaleDistanceNear'), a.get('DamageScaleDistanceFar')] if a.get('DamageScaleDistanceNear') is not None else None,
            'status_apply_interval_s': tk2s(a.get('StatusEffectTickInterval')), 'delay_first_tick': bool(a.get('DelayFirstTick')),
            'same_area_no_repeat_damage_s': ms2s(a.get('SameAreaEffectCanNotDamageMs')),
            'pushback_strength': a.get('PushbackStrength'), 'pushback_self_strength': a.get('PushbackStrengthSelf'),
            'pushback_deadzone_tiles': u2t(a.get('PushbackDeadzone')),
            'destroys_walls': bool(a.get('DestroysEnvironment')), 'destroys_only_bushes': bool(a.get('DestroysOnlyBushes')),
            'enemies_only': bool(a.get('TargetEnemiesOnly')), 'heroes_only': bool(a.get('AffectOnlyHeroes')),
            'needs_line_of_sight': bool(a.get('RequireLineOfSight')), 'affects_projectiles': bool(a.get('AffectProjectiles')),
            'custom_value': a.get('CustomValue'), 'custom_value2': a.get('CustomValue2'),
            'super_charge_scale_pct': a.get('SuperChargeScalePercent'),
            'raw': self.raw(a),
        }
        if depth < self.MAX_DEPTH:
            out['status_enemy'] = self.status(a.get('StatusEffectEnemy'), depth + 1)
            out['status_ally'] = self.status(a.get('StatusEffectAlly'), depth + 1)
            out['status_self'] = self.status(a.get('StatusEffectSelf'), depth + 1)
            if a.get('BulletExplosionBullet'):
                d = a.get('BulletExplosionBulletDistance')
                out['bullet_explosion'] = clean({
                    'count': a.get('CustomValue') if typ == 'BulletExplosion' else None,
                    'distance_raw': d, 'distance_tiles_if_subtiles': sub2t(d), 'angle_offset_deg': a.get('BulletAngleOffset'),
                    'offset_raw': a.get('BulletExplosionBulletOffset'), 'curve': a.get('CurveBall'),
                    'projectile': self.projectile(a['BulletExplosionBullet'], depth + 1)})
            ch = [self.area(x, depth + 1) for x in names_of(a.get('ChainAreaEffect')) + names_of(a.get('ChainAreaEffect2')) +
                  names_of(a.get('ChainAreaEffect3'))]
            out['chain'] = [c for c in ch if c]
            if a.get('SpawnItem') or a.get('BulletExplosionItem'):
                out['spawn_item'] = self.item(a.get('SpawnItem') or a.get('BulletExplosionItem'), depth + 1)
        return clean(out)

    # ---------------------------------------------------------------- projectiles
    def projectile(self, name, depth=0):
        if not name:
            return None
        p = self.pj.get(name)
        if not p:
            return {'name': name, 'missing': True}
        g = p.get
        out = {
            'name': name, 'speed_tiles_s': u2t(g('Speed')), 'speed_units_s': g('Speed'),
            'radius_tiles': u2t(g('Radius')), 'radius_units': g('Radius'),
            'lob': bool(g('Indirect')), 'gravity': g('Gravity') if g('Indirect') else None,
            'constant_fly_time': bool(g('ConstantFlyTime')),
            'pierces_enemies': bool(g('PiercesCharacters')), 'pierces_walls': bool(g('PiercesEnvironment')),
            'destroys_walls_passing': bool(g('PiercesEnvironmentLikeButter')), 'passes_walls': bool(g('PassesEnvironment')),
            'bounces': bool(g('IsBouncing')), 'bounce_pct': g('BouncePercent'),
            'bounce_distance_add_raw': g('DistanceAddFromBounce'), 'bounce_max_distance_raw': g('MaxDistanceBounces'),
            'boomerang_type': g('BoomerangType'),
            'delay_before_trigger_s': ms2s(g('TriggerWithDelayMs')), 'pre_explosion_s': ms2s(g('PreExplosionTimeMs')),
            'min_distance_for_spread_units': g('MinDistanceForSpread'),
            'pushback_strength': g('PushbackStrength'), 'pushback_type': g('PushbackType'), 'grapples_enemy': bool(g('GrapplesEnemy')),
            'life_steal_pct': g('LifeStealPercent'), 'heal_own_pct_of_damage': g('HealOwnPercent'),
            'suppress_healing_pct': g('SuppressHealing'), 'suppress_healing_s': tk2s(g('SuppressHealingTicks')),
            'partial_stun_promille': g('PartialStunPromille'), 'silence_s': ms2s(g('SilenceDurationMS')),
            'damage_reduction': g('DamageReduction'),
            'damage_once_per_target': bool(g('DamageOnlyWithOneProj')),
            'super_charge_change_pct': g('UltiChargeChangePercent'), 'super_charge_scale_pct': g('SuperChargeScalePercent'),
            'super_charge_ignores_falloff': bool(g('IgnoreDamageChangeForUltiCharge')),
            'beam': bool(g('IsBeam')), 'damage_tick_s': tk2s(g('DamagesConstantlyTickDelay')),
            'travel_type': g('TravelType'), 'travel_type_variables': g('TravelTypeVariables'),
            'ignore_level_border': bool(g('IgnoreLevelBorder')),
            'shot_by_hero': bool(g('ShotByHero')),
            'raw': self.raw(p),
        }
        if g('DamagePercentStart') is not None or g('DamagePercentEnd') is not None:
            out['damage_falloff'] = clean({
                'start_pct': g('DamagePercentStart'), 'end_pct': g('DamagePercentEnd'),
                'change_starts_at_pct_of_travel': None if g('DamageChangeStartPromille') is None else g('DamageChangeStartPromille') / 10.0,
                'change_ends_at_pct_of_travel': None if g('DamageChangeEndPromille') is None else g('DamageChangeEndPromille') / 10.0})
        if g('ScaleStart') is not None or g('ScaleEnd') is not None:
            out['size_change_pct'] = clean({'start': g('ScaleStart'), 'end': g('ScaleEnd')})
        if g('SteerStrength') or g('IsHomingMissile') or g('IsFriendlyHomingMissile') or g('HomeDistance'):
            out['homing'] = clean({'steer_strength': g('SteerStrength'), 'ignore_first_s': tk2s(g('SteerIgnoreTicks')),
                                   'home_distance_tiles': u2t(g('HomeDistance')), 'steer_lifetime_s': tk2s(g('SteerLifeTime')),
                                   'homing_missile': bool(g('IsHomingMissile')), 'friendly_homing': bool(g('IsFriendlyHomingMissile'))})
        if depth < self.MAX_DEPTH:
            if g('ChainsToEnemies') or g('ChainBullet') or g('ChainBullets'):
                nxt = names_of(g('ChainBullet')) or names_of(g('ChainBullets'))
                out['chain'] = clean({
                    'chains_to_enemies': g('ChainsToEnemies'), 'travel_distance_raw': g('ChainTravelDistance'),
                    'travel_distance_tiles_if_subtiles': sub2t(g('ChainTravelDistance')), 'bullets': g('ChainBullets'),
                    'spread': g('ChainSpread'), 'max_bullets': g('ChainBulletsMax'),
                    'next': self.projectile(nxt[0], depth + 1) if nxt and nxt[0] != name else None})
            out['status_enemy'] = self.status(g('StatusEffectEnemy'), depth + 1)
            out['status_ally'] = self.status(g('StatusEffectAlly'), depth + 1)
            out['status_self_on_hit'] = self.status(g('StatusEffectSelfOnHit'), depth + 1)
            out['areas_on_hit'] = [x for x in (self.area(n, depth + 1) for n in names_of(g('SpawnAreaEffectObject')) +
                                                names_of(g('SpawnAreaEffectObject2')) + names_of(g('SpawnAreaEffectObjectsAdditional'))) if x]
            out['area2_damage_pct'] = g('AreaEffect2DamagePercent')
            out['area_on_create'] = self.area(g('OnCreateAreaEffect'), depth + 1)
            out['trail_area'] = self.area(g('SpawnAreaEffectTrail'), depth + 1)
            if g('SpawnCharacter'):
                out['spawn_character'] = self.unit(g('SpawnCharacter'), depth + 1)
            if g('SpawnItem'):
                out['spawn_item'] = self.item(g('SpawnItem'), depth + 1)
            if self.pj_comp.get(name):
                out['components'] = [self.component(n, depth + 1) for n in names_of(self.pj_comp[name])]
        return clean(out)

    # ---------------------------------------------------------------- items / characters (summons, pets)
    def item(self, name, depth=0):
        it = self.items.get(name) if name else None
        if not it:
            return {'name': name, 'missing': True} if name else None
        out = {'name': name, 'type': it.get('Type'), 'value': it.get('Value'), 'value2': it.get('Value2'), 'value3': it.get('Value3'),
               'trigger_radius_tiles': sub2t(it.get('TriggerRangeSubTiles')), 'lifetime_s': tk2s(it.get('Lifetime')),
               'raw': self.raw(it)}
        if depth < self.MAX_DEPTH:
            out['trigger_area'] = self.area(it.get('TriggerAreaEffect'), depth + 1)
            out['status_ally'] = self.status(it.get('StatusEffectAlly'), depth + 1)
            out['status_enemy'] = self.status(it.get('StatusEffectEnemy'), depth + 1)
        return clean(out)

    def unit(self, name, depth=0):
        c = self.ch.get(name) if name else None
        if not c:
            return {'name': name, 'missing': True} if name else None
        hp = c.get('Hitpoints')
        aa_ms, aa_dmg = c.get('AutoAttackSpeedMs'), c.get('AutoAttackDamage')
        out = {
            'name': name, 'type': c.get('Type'), 'hp': hp, 'hp_power11': p11(hp),
            'speed_tiles_s': u2t(c.get('Speed')), 'speed_units_s': c.get('Speed'),
            'collision_radius_tiles': u2t(c.get('CollisionRadius')),
            'lifetime_s': tk2s(c.get('LifeTimeTicks')),
            'hp_loss_pct_per_s': None if c.get('HealthPromilleLostPerSecond') is None else c['HealthPromilleLostPerSecond'] / 10.0,
            'regen_hp_per_s': c.get('RegeneratePerSecond'),
            'raw': {k: c.get(k) for k in CHAR_LOGIC_COLS if c.get(k) is not None},
        }
        if aa_ms or aa_dmg or c.get('AutoAttackProjectile'):
            out['auto_attack'] = clean({
                'range_tiles': sub2t(c.get('AutoAttackRange')), 'range_subtiles': c.get('AutoAttackRange'),
                'interval_s': ms2s(aa_ms), 'damage': aa_dmg, 'damage_power11': p11(aa_dmg),
                'dps': round(aa_dmg * 1000.0 / aa_ms, 1) if aa_dmg and aa_ms else None,
                'bullets_per_shot': c.get('AutoAttackBulletsPerShot'), 'spread': c.get('AutoAttackProjectileSpread'),
                'first_attack_delay_s': tk2s(c.get('DelayTicksFirstAttack')),
                'projectile': self.projectile(c.get('AutoAttackProjectile'), depth + 1) if depth < self.MAX_DEPTH else c.get('AutoAttackProjectile')})
        if depth < self.MAX_DEPTH:
            if c.get('WeaponSkill') and c.get('Type') != 'Hero':
                out['weapon'] = self.attack(c['WeaponSkill'], depth + 1)
            out['aura_area'] = self.area(c.get('AreaEffect'), depth + 1)
            out['death_area'] = self.area(c.get('DeathAreaEffect'), depth + 1)
            out['status'] = self.status(c.get('StatusEffect'), depth + 1)
        return clean(out)

    # ---------------------------------------------------------------- skills (attacks)
    def attack(self, name, depth=0):
        s = self.sk.get(name) if name else None
        if not s:
            return None
        g = s.get
        rng = as_num(g('CastingRange'))
        rng1 = first_num(rng)
        at, mba, nb = g('ActiveTime'), g('MsBetweenAttacks'), g('NumBulletsInOneAttack')
        projs = names_of(g('Projectiles'))
        dmg = g('Damage')
        bursts = None
        if projs:
            bursts = max(1, at // mba) if isinstance(at, int) and isinstance(mba, int) and mba > 0 else 1
        n_proj = bursts * (nb or 1) if bursts else None
        p_detail = [self.projectile(x, depth + 1) for x in projs[:3]] if depth < self.MAX_DEPTH else []
        p0 = p_detail[0] if p_detail else {}
        beh, ap = g('BehaviorType'), g('AttackPattern')
        tags = []
        if beh == 'Charge':
            tags.append('dash')
        elif beh != 'Attack':
            tags.append('special:' + str(beh))
        if g('SummonedCharacters'):
            tags.append('summon')
        if not projs and g('AreaEffectObject') and beh != 'Charge':
            tags.append('area_around_self' if g('AreaEffectFollowType') == 'follow' else 'area')
        if ap:
            tags.append('pattern:' + ap)
        if p0.get('lob'):
            tags.append('lob')
        if p0.get('beam'):
            tags.append('beam')
        if p0.get('boomerang_type'):
            tags.append('boomerang')
        if p0.get('bounces'):
            tags.append('bounce')
        if p0.get('pierces_enemies'):
            tags.append('pierce')
        if (p0.get('chain') or {}).get('chains_to_enemies'):
            tags.append('chain')
        if p0.get('grapples_enemy'):
            tags.append('grapple_pull')
        for ar in p0.get('areas_on_hit', []):
            if ar.get('bullet_explosion'):
                tags.append('split:%s' % ar['bullet_explosion'].get('count'))
            elif ar.get('type') in ('Damage', 'Dot', 'DamageAndStatusEffect'):
                tags.append('explodes')
        if projs and (nb or 1) > 1 and g('Spread') and not ap:
            tags.append('cone')
        if projs and bursts and bursts > 1:
            tags.append('burst')
        if projs and not tags:
            tags.append('single')
        spread = g('Spread')
        speed = p0.get('speed_tiles_s')
        rt = sub2t(rng1)
        out = {
            'skill': name, 'behavior': beh, 'equip': g('EquipType'), 'shape': tags,
            'pattern': ap, 'pattern_doc': ATTACK_PATTERNS.get(ap) if projs else None,
            'aimed': bool(g('Targeted')), 'auto_aim': g('AutoAttackTargetingType'), 'attack_facing': g('AttackFacing'),
            'range_tiles': rt, 'range_subtiles': rng, 'max_range_subtiles': g('MaxCastingRange'),
            'always_max_range': bool(g('AlwaysCastAtMaxRange')),
            'ammo': g('MaxCharge'), 'reload_s': ms2s(g('RechargeTime')), 'reload_ms': g('RechargeTime'),
            'min_time_between_attacks_s': ms2s(g('Cooldown')), 'attack_duration_s': ms2s(at), 'cast_time_s': ms2s(g('CastingTime')),
            'gadget_cooldown_s': ms2s(g('BonusSkillCooldown')),
            'damage': dmg, 'damage_power11': p11(dmg), 'damage_note': None,
            'bullets_per_burst': nb if projs else None, 'bursts': bursts, 'burst_interval_s': ms2s(mba) if projs else None,
            'first_shot_delay_s': (0.0 if g('ExecuteFirstAttackImmediately') else ms2s(mba)) if projs else None,
            'projectiles_per_attack': n_proj,
            'max_damage_per_attack': dmg * n_proj if dmg and n_proj else None,
            'spread_raw': spread, 'spread_deg': spread if spread and not (ap in ('DiceFive', 'Bundle')) else None,
            'two_guns': bool(g('TwoGuns')),
            'travel_time_to_max_range_s': round(rt / speed, 3) if rt and speed else None,
            'can_move_while_attacking': bool(g('CanMoveAtSameTime')), 'hold_to_shoot': bool(g('HoldToShoot')),
            'charged_shot_count': g('ChargedShotCount'), 'percent_damage': g('PercentDamage'),
            'low_health_speedup_pct': g('LowHealthSpeedupPercent'),
            'interrupt_type': g('InterruptType'), 'custom_value': g('CustomValue'), 'custom_value2': g('CustomValue2'),
            'boolean_attributes': g('BooleanAttributes'),
            'projectile_names': projs,
            'raw': self.raw(s, SKILL_CLIENT_COLS),
        }
        if g('DamageForUlti') not in (None, -1):
            out['damage_for_super_charge'] = g('DamageForUlti')
        if not dmg and projs:
            out['damage_note'] = 'no skill damage (utility projectile or damage comes from spawned objects)'
        if p0.get('lob') and p0.get('constant_fly_time') and rt and speed:
            out['fly_time_s'] = out.pop('travel_time_to_max_range_s')
        if beh not in ('Attack', 'Charge'):
            out['effect_duration_s'] = ms2s(at)
        if beh == 'Shield':      # Rosa: MsBetweenAttacks 70 = the in-game 70 % damage reduction (column reused)
            out['shield_pct'] = mba
            out['shield_note'] = 'shield % read from MsBetweenAttacks (column reused by the Shield behaviour; Rosa 70 % matches the game)'
        if beh == 'Invisibility':
            out['revealed_within_tiles'] = u2t(g('SeeInvisibilityDistance'))
            out['attacking_reveals'] = bool(g('BreakInvisibilityOnAttack'))
        if depth < self.MAX_DEPTH:
            out['projectiles'] = p_detail
            out['area_effects'] = [x for x in (self.area(n, depth + 1) for n in names_of(g('AreaEffectObject')) +
                                                names_of(g('AreaEffectObject2'))) if x]
            out['area_follow'] = g('AreaEffectFollowType')
            if beh == 'Charge':
                cs = g('ChargeSpeed')
                out['dash'] = clean({
                    'type': g('ChargeType'), 'speed_tiles_s': u2t(cs), 'speed_units_s': cs,
                    'distance_tiles': rt, 'fixed_distance': bool(g('AlwaysCastAtMaxRange')),
                    'duration_s': round(rt / u2t(cs), 3) if rt and cs else None,
                    'pushback_strength': g('ChargePushback'), 'area2_at_end': bool(g('AreaEffect2AtEndOfCharge')),
                    'no_area_at_end': bool(g('DontTriggerAreaAtEndOfCharge')),
                    'on_hit_status_enemy': self.status(g('OnChargeHitStatusEffect'), depth + 1),
                    'on_hit_status_self': self.status(g('OnChargeHitSelfStatusEffect'), depth + 1)})
            out['summons'] = [x for x in (self.unit(n, depth + 1) for n in names_of(g('SummonedCharacters'))) if x]
            out['num_spawns'], out['max_spawns'] = g('NumSpawns'), g('MaxSpawns')
            out['spawned_item'] = self.item(g('SpawnedItem'), depth + 1)
            out['self_status_on_use'] = [x for x in (self.status(n, depth + 1) for n in names_of(g('ActivationSelfStatusEffects'))) if x]
            if g('ConsumableShieldValue'):
                out['shield'] = {'hp': g('ConsumableShieldValue'), 'duration_s': tk2s(g('ConsumableShieldTicks'))}
            if g('HealSelfOnActivationType') is not None:
                out['heal_self_on_use'] = {'type': g('HealSelfOnActivationType'), 'power': g('HealSelfOnActivationPower')}
            out['secondary_skills'] = [x for x in (g('SecondarySkill'), g('SecondarySkill2'), g('SecondarySkill3'), g('SecondarySkill4')) if x]
            # hypercharge (overcharged) variants referenced by the skill row
            ov = clean({
                'projectiles': [self.projectile(n, depth + 1) for n in names_of(g('OverchargedProjectiles'))[:2]],
                'area_effects': [self.area(n, depth + 1) for n in names_of(g('OverchargedAreaEffectObject')) +
                                 names_of(g('OverchargedAreaEffectObject2'))],
                'summons': [self.unit(n, depth + 1) for n in names_of(g('OverchargedSummonedCharacters'))],
                'spawned_item': self.item(g('OverchargedSpawnedItem'), depth + 1),
                'self_status_on_use': [self.status(n, depth + 1) for n in names_of(g('ActivationSelfStatusEffectsOvercharged'))],
                'chain_projectile': self.projectile(g('OverchargedChainProjectile'), depth + 1),
                'dash_pushback_strength': g('OverchargedChargePushback'),
                'on_charge_hit_status_enemy': self.status(g('OnChargeHitStatusEffectOvercharged'), depth + 1)})
            if ov:
                out['hypercharged'] = ov
        walls = self._breaks_walls(out)
        out['breaks_walls'] = walls
        return clean(out)

    @staticmethod
    def _breaks_walls(d):
        stack = [d]
        while stack:
            x = stack.pop()
            if isinstance(x, dict):
                if x.get('destroys_walls') or x.get('pierces_walls') or x.get('destroys_walls_passing'):
                    return True
                stack.extend(v for k, v in x.items() if k not in ('raw', 'hypercharged'))
            elif isinstance(x, list):
                stack.extend(x)
        return False

    def brief(self, name):
        """Compact attack summary (used for alternative/overcharged weapon versions)."""
        a = self.attack(name, self.MAX_DEPTH)
        if not a:
            return None
        return {k: a[k] for k in ('skill', 'shape', 'range_tiles', 'ammo', 'reload_s', 'damage', 'damage_power11', 'bursts',
                                  'bullets_per_burst', 'projectiles_per_attack', 'spread_deg', 'projectile_names') if k in a}

    # ---------------------------------------------------------------- traits / components
    def trait(self, name, depth=0):
        t = self.tr.get(name) if name else None
        if not t:
            return {'name': name, 'missing': True} if name else None
        out = {'name': name, 'type': t.get('Type'), 'value': as_num(t.get('Value')), 'stackable': bool(t.get('Stackable')),
               'server_only': bool(t.get('ServerOnly')), 'raw': self.raw(t)}
        if depth < self.MAX_DEPTH:
            out['status'] = self.status(t.get('StatusEffect'), depth + 1)
            out['area'] = self.area(t.get('AreaEffect'), depth + 1)
            out['projectile'] = self.projectile(t.get('Projectile'), depth + 1)
            out['character'] = self.unit(t.get('Character'), depth + 1)
            out['skill'] = self.brief(t.get('Skill')) if t.get('Skill') else None
        return clean(out)

    def component(self, name, depth=0):
        c = self.comp.get(name) if name else None
        if not c:
            return {'name': name, 'missing': True} if name else None
        vals = c.get('Values')
        vn = c.get('ValueNames')
        named = None
        if isinstance(vn, list) and isinstance(vals, list):
            named = {k: v for k, v in zip(vn, vals) if k}
        elif isinstance(vn, str):
            named = {vn: vals}
        out = {'name': name, 'type': c.get('Type'), 'values': vals, 'named_values': named, 'raw': self.raw(c)}
        if depth < self.MAX_DEPTH:
            out['status_effects'] = [self.status(n, depth + 1) for n in names_of(c.get('StatusEffects'))]
            out['area_effects'] = [self.area(n, depth + 1) for n in names_of(c.get('AreaEffects'))]
            out['projectiles'] = [self.projectile(n, depth + 1) for n in names_of(c.get('Projectiles'))][:4]
            out['traits'] = [self.trait(n, depth + 1) for n in names_of(c.get('Traits'))]
        return clean(out)

    # ---------------------------------------------------------------- description templates
    _ALIASES = {'duration': ('DurationTicks', 'TimeMs'), 'maxammo': ('MaxCharge',), 'maxhealth': ('Hitpoints',),
                'activetime': ('ActiveTicks', 'ActiveTime'), 'activeticks': ('ActiveTicks',), 'timems': ('TimeMs',),
                'durationticks': ('DurationTicks',), 'values': ('Values',), 'value': ('Value', 'Values'),
                'statuseffect': ('StatusEffect', 'StatusEffects', 'StatusEffectEnemy'), 'projectile': ('Projectiles', 'Projectile', 'AutoAttackProjectile'),
                'areaeffect': ('AreaEffect', 'AreaEffectObject', 'AreaEffects', 'SpawnAreaEffectObject'),
                'summonedcharacter': ('SummonedCharacters',), 'overchargedsummonedcharacter': ('OverchargedSummonedCharacters',),
                'weaponskill': ('WeaponSkill',), 'ultiskill': ('UltimateSkill',), 'skill': ('Skill',),
                'component': ('Components',), 'trait': ('Traits', 'Trait'), 'activationselfstatuseffect': ('ActivationSelfStatusEffects',),
                'activationselfstatuseffectovercharged': ('ActivationSelfStatusEffectsOvercharged',),
                'customobjectitem': ('CustomObject',), 'customobjectprojectile': ('CustomObject',),
                'spawneditem': ('SpawnedItem',), 'overchargedprojectile': ('OverchargedProjectiles',),
                'overchargedareaeffectobject': ('OverchargedAreaEffectObject',), 'damage': ('Damage', 'AutoAttackDamage'),
                'healing': ('Healing',), 'action': ('Actions',), 'actions': ('Actions',), 'actionsenemy': ('ActionsEnemy',),
                'numbulletsinoneattack': ('NumBulletsInOneAttack',), 'chainbullets': ('ChainBullets',),
                'statuseffectenemy': ('StatusEffectEnemy',), 'statuseffectally': ('StatusEffectAlly',),
                'statuseffectself': ('StatusEffectSelf',), 'statuseffectselfonhit': ('StatusEffectSelfOnHit',),
                'spawnareaeffectobject': ('SpawnAreaEffectObject',), 'chainareaeffect': ('ChainAreaEffect',),
                'areaeffectobject2': ('AreaEffectObject2',), 'innerradiusdamage': ('InnerRadiusDamagePercent',),
                'autoattackdamage': ('AutoAttackDamage',), 'lifestealpercent': ('LifeStealPercent',)}
    _MODS = ('ticksasseconds', 'msasseconds', 'scaletolevel', 'scalestattolevel', 'scaleweapondamagelevel', 'negate',
             'addto100', 'reducefrom100', 'asammoreloadpercent')

    def _lookup(self, name, hint):
        hint = hint.lower()
        order = []
        if 'status' in hint:
            order.append(self.se)
        if 'area' in hint:
            order.append(self.ae)
        if 'projectile' in hint or 'bullet' in hint:
            order.append(self.pj)
        if 'character' in hint or 'pet' in hint:
            order.append(self.ch)
        if 'skill' in hint:
            order.append(self.sk)
        if 'trait' in hint:
            order.append(self.tr)
        if 'component' in hint:
            order.append(self.comp)
        if 'item' in hint:
            order.append(self.items)
        if 'accessory' in hint:
            order.append(self.acc)
        if 'action' in hint:
            order.append(self.actions)
        for t in order + [self.se, self.ae, self.pj, self.sk, self.ch, self.tr, self.comp, self.items, self.acc, self.actions]:
            if name in t:
                return t[name]
        return None

    def _resolve(self, expr, card):
        parts = expr.split('.')
        mods = []
        while parts and (parts[-1].lower() in self._MODS or parts[-1].lower().startswith(('scalecardvalue', 'scaleaccessoryvalue', 'scaleby'))):
            mods.insert(0, parts.pop().lower())
        if not parts:
            return None
        root = parts[0]
        rm = re.match(r'^(\w+)\[(\w+)\]$', root)
        if root.lower() == 'arcade' and len(parts) == 3 and parts[1] == 'largerAreaUlti':
            # 8-Bit 'Boosted Booster': compare the star-power area with the normal Damage Booster area
            big, small = self.ae.get(card.get('AreaEffect') or '') or {}, self.ae.get('DamageBoost') or {}
            if parts[2] == 'rangePercent' and first_num(small.get('Radius')):
                return round(100.0 * first_num(big.get('Radius')) / first_num(small.get('Radius'))) - 100
            if parts[2] == 'damageDelta':
                sb, ss = self.se.get(big.get('StatusEffectAlly') or '') or {}, self.se.get(small.get('StatusEffectAlly') or '') or {}
                if sb.get('DamageBoostPercent') is not None and ss.get('DamageBoostPercent') is not None:
                    return sb['DamageBoostPercent'] - ss['DamageBoostPercent']
            return None
        if root.lower() == 'card':
            cur = card
        elif root.lower() == 'character':
            cur = self.ch.get(card.get('Target') or '')
        elif rm:
            cur = self._lookup(rm.group(2), rm.group(1))
        else:
            return None
        for seg in parts[1:]:
            m = re.match(r'^([A-Za-z0-9_]+)(?:\[(\w+)\])?$', seg)
            if not m or cur is None:
                return None
            key, idx = m.group(1), m.group(2)
            kl = key.lower()
            val = None
            if isinstance(cur, dict):
                if cur is card and kl == 'accessory':
                    val = self.acc.get(card.get('Skill') or '')
                elif cur is card and kl == 'character':
                    val = self.ch.get(card.get('Target') or '')
                elif cur is card and re.match(r'value\d?$', kl):
                    val = card.get('Value' + kl[5:]) if kl != 'value1' else card.get('Value')
                elif re.match(r'^value\d$', kl) and 'CustomValue1' in cur or (re.match(r'^value\d$', kl) and cur.get('Type') and 'Cooldown' in cur):
                    val = cur.get('CustomValue' + kl[5:])
                elif kl == 'healingtotal' and cur.get('Healing') and cur.get('TriggerRate'):
                    val = cur['Healing'] * (cur.get('DurationTicks', 0) // cur['TriggerRate'] + (1 if cur.get('TriggerOnFirstTick') else 0))
                elif kl == 'attackcount' and cur.get('ActiveTime') and cur.get('MsBetweenAttacks'):
                    val = max(1, cur['ActiveTime'] // cur['MsBetweenAttacks']) * (cur.get('NumBulletsInOneAttack') or 1)
                elif kl == 'innerradiusdamage' and cur.get('InnerRadiusDamagePercent') is not None:
                    val = (cur.get('Damage') or 0) * cur['InnerRadiusDamagePercent'] / 100.0
                elif kl == 'customvalue1' and 'CustomValue1' not in cur and 'CustomValue' in cur:
                    val = cur.get('CustomValue')
                elif kl in ('component', 'components') and cur.get('Name') in self.pj_comp:
                    val = self.pj_comp[cur['Name']]
                elif kl == 'repeatareaeffectivecount':     # area applied at t = 0, k*CustomValue1 ticks while < ActiveTicks
                    iv, act = cur.get('CustomValue1'), cur.get('ActiveTicks')
                    val = (act - 1) // iv + 1 if iv and act else None
                else:
                    cols = {k.lower(): k for k in cur}
                    cands = [cols[kl]] if kl in cols else []
                    cands += [c for c in self._ALIASES.get(kl, ()) if c in cur]
                    if not cands and kl.startswith('customvalue'):
                        cands = [c for c in cur if c.lower() == kl]
                    val = cur.get(cands[0]) if cands else None
            if val is None:
                return None
            if idx is not None:
                lst = names_of(val) if isinstance(val, str) else (val if isinstance(val, list) else [val])
                if idx.isdigit():
                    i = int(idx)
                    val = lst[i] if i < len(lst) else None
                else:
                    val = idx if idx in lst or self._lookup(idx, key) else None
            elif isinstance(val, list) and seg is not parts[-1]:
                val = next((x for x in val if x is not None), None)
            if isinstance(val, str) and seg is not parts[-1]:
                nm = names_of(val)
                val = self._lookup(nm[0], key) if nm else None
            cur = val
        if isinstance(cur, dict) or cur is None:
            return None
        v = cur
        for md in mods:
            if not isinstance(v, (int, float)):
                break
            if md == 'ticksasseconds':
                v = v / float(TICKS_PER_S)
            elif md == 'msasseconds':
                v = v / 1000.0
            elif md == 'negate':
                v = -v
            elif md == 'addto100':
                v = 100 + v
            elif md == 'reducefrom100':
                v = 100 - v
            elif md.startswith('scalecardvalue'):
                cv = card.get('Value' + ('' if md[-1] == '1' else md[-1]))
                v = v * cv / 100.0 if isinstance(cv, (int, float)) else v
            elif md == 'scalebycardprojectilehealownpercent':
                pj = self.pj.get((names_of(card.get('Projectiles')) or [''])[0]) or {}
                v = v * pj['HealOwnPercent'] / 100.0 if isinstance(pj.get('HealOwnPercent'), (int, float)) else v
            elif md.startswith('scaleaccessoryvalue'):
                a = self.acc.get(card.get('Skill') or '') or {}
                cv = a.get('CustomValue' + md[-1])
                v = v * cv / 100.0 if isinstance(cv, (int, float)) else v
        if isinstance(v, float):
            v = round(v, 2)
            if v == int(v):
                v = int(v)
        if any(m in ('scaletolevel', 'scalestattolevel', 'scaleweapondamagelevel') for m in mods) and isinstance(v, (int, float)):
            return '%s (power 11: %s)' % (v, p11(v))
        return v

    def _card_value_conv(self, card, key, v):
        """Card-type specific <VALUEn> formatting that is provable from the tables."""
        typ = card.get('Type')
        if typ == 'attack_range' and key == 'Value' and isinstance(v, (int, float)):
            w = self.sk.get((self.ch.get(card.get('Target') or '') or {}).get('WeaponSkill') or '') or {}
            r = first_num(w.get('CastingRange'))
            if r:
                return '%d (raw +%s sub-tiles = +%.2f tiles on %s)' % (round(100.0 * v / r), v, v / 3.0, w.get('Name'))
        return None

    def render(self, text, card, extra=None):
        if not text:
            return text, []
        bad = []

        def sub(m):
            tok = m.group(1)
            if re.match(r'^c[0-9a-fA-F]{6}$', tok) or tok == '/c':
                return ''
            if extra and tok in extra and extra[tok] is not None:
                return str(extra[tok])
            vm = re.match(r'^VALUE(\d?)$', tok)
            if vm:
                n = vm.group(1)
                key = 'Value' + ('' if n in ('', '1') else n)
                raw_v = card.get(key)
                after = re.sub(r'<[^<>]+>', '', text[m.end():m.end() + 40]).lower().lstrip()
                if raw_v is None:
                    st = self.status(card.get('StatusEffect')) if card.get('StatusEffect') else None
                    if st and st.get('total_damage') and n in ('', '1'):
                        return '%s (derived: total damage of status %s)' % (st['total_damage'], st['name'])
                    return '{VALUE%s=?}' % n
                if isinstance(raw_v, (int, float)) and after.startswith(('sec', 'second', 'sek', 's ', 's.')):
                    if raw_v >= 1000:
                        return '%g (raw %s ms)' % (raw_v / 1000.0, raw_v)
                    if raw_v >= 20:      # observed: 'Every 100 seconds' etc. are 20 Hz ticks (100 = 5 s)
                        return '%g (raw %s ticks)' % (raw_v / float(TICKS_PER_S), raw_v)
                    return '%s' % raw_v
                conv = self._card_value_conv(card, key, raw_v)
                if conv is not None:
                    return conv
                if after.startswith('%'):
                    return '%s' % raw_v
                return '{VALUE%s=%s}' % (n, raw_v)
            if tok.startswith('!'):
                v = self._resolve(tok[1:], card)
                if v is None:
                    bad.append(tok)
                    self.unresolved[tok] += 1
                    return '{?%s}' % tok[1:]
                return str(v)
            return '<%s>' % tok
        out = re.sub(r'<([^<>]+)>', sub, text).replace('\\n', ' ')
        return re.sub(r'\s+', ' ', out).strip(), bad


def _walk(d, fn, path=()):
    if isinstance(d, dict):
        fn(d, path)
        for k, v in d.items():
            if k not in ('raw',):
                _walk(v, fn, path + (k,))
    elif isinstance(d, list):
        for v in d:
            _walk(v, fn, path)


def build_mechanics(tables, en, de, brawlers, out, meta):
    """attacks.json, supers.json, gadgets_params.json, star_powers_params.json, hypercharges_params.json,
    status_effects.json, movement.json. Returns per-brawler coverage info."""
    M = Mech(tables, en, de)
    cards_by = collections.defaultdict(lambda: collections.defaultdict(list))
    for c in M.cards:
        if c.get('Target') and c.get('MetaType') in (2, 3, 4, 5, 6) and not c.get('Disabled'):
            cards_by[c['Target']][c['MetaType']].append(c)

    attacks, supers, gadgets, sps, hcs, moves, cov = {}, {}, {}, {}, {}, {}, {}
    for key, b in sorted(brawlers.items()):
        iname = b['internal_name']
        c = M.ch.get(iname, {})
        main = M.attack(c.get('WeaponSkill'))
        sup = M.attack(c.get('UltimateSkill'))
        hyper_sup = M.attack(c.get('OverchargedUltimateSkill')) if c.get('OverchargedUltimateSkill') else None
        wsk = M.sk.get(c.get('WeaponSkill') or '', {})
        forms = {}
        for f in b.get('other_forms', []):
            fc = M.ch.get(f, {})
            forms[f] = clean({'main': M.attack(fc.get('WeaponSkill')), 'super': M.attack(fc.get('UltimateSkill')),
                              'speed_tiles_s': u2t(fc.get('Speed')), 'hp': fc.get('Hitpoints')})
        attacks[key] = clean({
            'internal_name': iname, 'name_en': b.get('name_en'), 'name_de': b.get('name_de'),
            'main': main, 'super': sup,
            'hypercharged_main_variant': M.brief(wsk.get('OverchargedVersion')) if wsk.get('OverchargedVersion') else None,
            'hypercharged_super_skill': hyper_sup, 'forms': forms})

        # ---------------- supers
        ucard = (cards_by[iname].get(3) or [{}])[0]
        acard = (cards_by[iname].get(2) or [{}])[0]
        mul, umul = c.get('UltiChargeMul'), c.get('UltiChargeUltiMul')
        charge = {
            'ulti_charge_mul_pct': mul, 'super_hit_charge_mul_pct': umul,
            'charge_from_damage_taken': c.get('ChargeUltiFromDamage'), 'auto_charge_per_s': c.get('ChargeUltiAutomatically'),
            'charge_from_healing': c.get('ChargeUltiFromHealing'), 'initial_charge_pct': c.get('UltiChargeInitial'),
            'super_uses': c.get('UltiUses'), 'retain_partial_uses': c.get('RetainPartialUltiUses'),
            'source': 'characters.csv UltiChargeMul / UltiChargeUltiMul / ChargeUlti* / UltiUses',
        }
        if c.get('ChargeUltiAutomatically'):
            charge['auto_full_charge_s_assumed'] = round(SUPER_FULL_CHARGE / float(c['ChargeUltiAutomatically']), 1)
        if main and main.get('damage') and mul:
            d4u = main.get('damage_for_super_charge') or main['damage']
            per_hit = d4u * mul / 100.0
            charge['per_hit_charge_assumed'] = round(per_hit, 1)
            charge['per_hit_pct_of_bar_assumed'] = round(100.0 * per_hit / SUPER_FULL_CHARGE, 2)
            charge['hits_to_super_assumed'] = int(-(-SUPER_FULL_CHARGE // per_hit)) if per_hit else None
            npa = main.get('projectiles_per_attack') or 1
            charge['full_attacks_to_super_assumed'] = round(SUPER_FULL_CHARGE / (per_hit * npa), 2) if per_hit else None
            charge['assumption'] = 'super_full_charge'
        kind = []
        if sup:
            kind = list(sup.get('shape', []))
            if sup.get('self_status_on_use'):
                kind.append('self_buff')
            if sup.get('shield'):
                kind.append('shield')
        ex = {'time': (sup or {}).get('effect_duration_s'), 'num': (sup or {}).get('shield_pct')}
        ud_en, _ = M.render(en.get((ucard.get('TID') or '') + '_DESC'), ucard, ex)
        ud_de, _ = M.render(de.get((ucard.get('TID') or '') + '_DESC'), ucard, ex)
        md_en, _ = M.render(en.get((acard.get('TID') or '') + '_DESC'), acard)
        if main is not None and md_en:
            main['desc_en_resolved'] = md_en
            main['name_en'], main['name_de'] = en.get(acard.get('TID')), de.get(acard.get('TID'))
        if sup is not None and ud_en:
            sup['desc_en_resolved'] = ud_en
            sup['name_en'], sup['name_de'] = en.get(ucard.get('TID')), de.get(ucard.get('TID'))
        supers[key] = clean({
            'internal_name': iname, 'name_en': en.get(ucard.get('TID')), 'name_de': de.get(ucard.get('TID')),
            'desc_en': en.get((ucard.get('TID') or '') + '_DESC'), 'desc_de': de.get((ucard.get('TID') or '') + '_DESC'),
            'desc_en_resolved': ud_en, 'desc_de_resolved': ud_de,
            'stat_label_en': en.get(ucard.get('PowerNumberTID')), 'charge': clean(charge), 'kind': kind,
            'aimed': bool(sup and sup.get('aimed')), 'range_tiles': sup.get('range_tiles') if sup else None,
            'breaks_walls': bool(sup and sup.get('breaks_walls')), 'attack': sup,
            'hypercharged_super_skill': hyper_sup,
            'main_attack_name_en': en.get(acard.get('TID')), 'main_attack_name_de': de.get(acard.get('TID'))})

        # ---------------- gadgets
        glist = []
        for gc in cards_by[iname].get(5, []):
            acc = M.acc.get(gc.get('Skill') or '') or {}
            sk = M.sk.get(acc.get('Skill') or '')
            tid = gc.get('TID') or ''
            desc_en, bad_en = M.render(en.get(tid + '_DESC'), gc)
            desc_de, _ = M.render(de.get(tid + '_DESC'), gc)
            if acc.get('Cooldown') is not None:
                cd, cd_src = tk2s(acc['Cooldown']), 'accessories.Cooldown (ticks)'
            elif sk and sk.get('BonusSkillCooldown') is not None:
                cd, cd_src = ms2s(sk['BonusSkillCooldown']), 'skills.BonusSkillCooldown (ms)'
            else:
                cd, cd_src = None, None
            gtype = acc.get('Type') or (('skill:%s' % sk.get('BehaviorType') + (':' + sk['ChargeType'] if sk.get('ChargeType') else ''))
                                        if sk else ('area' if acc.get('AreaEffect') else 'pet_area' if acc.get('PetAreaEffect')
                                                    else 'self_status' if acc.get('StatusEffectSelf') else None))
            aimed = gc.get('SubType') == 'subtype_aimable_accessory' or acc.get('AimGuideType') is not None
            co = acc.get('CustomObject')
            co_detail = None
            if co:
                if co in M.pj:
                    co_detail = {'kind': 'projectile', 'detail': M.projectile(co, 1)}
                elif co in M.ch:
                    co_detail = {'kind': 'character', 'detail': M.unit(co, 1)}
                elif co in M.items:
                    co_detail = {'kind': 'item', 'detail': M.item(co, 1)}
                elif co in M.ae:
                    co_detail = {'kind': 'area_effect', 'detail': M.area(co, 1)}
                else:
                    co_detail = {'kind': 'effect_or_unknown', 'name': co}
            act = acc.get('ActiveTicks')
            entry = clean({
                'name': gc['Name'], 'tid': tid, 'en': en.get(tid), 'de': de.get(tid),
                'desc_en': en.get(tid + '_DESC'), 'desc_de': de.get(tid + '_DESC'),
                'desc_en_resolved': desc_en, 'desc_de_resolved': desc_de, 'unresolved_placeholders': bad_en,
                'type': gtype, 'aimed': aimed, 'instant': not aimed,
                'cooldown_s': cd, 'cooldown_source': cd_src,
                'uses_per_match': None, 'uses_note': 'not in the tables (code rule; see rules.json gadgets)',
                'active_s': None if act is None or act >= 99999 else tk2s(act),
                'active_until_next_attack': bool(act and act >= 99999),
                'activation_delay_s': tk2s(acc.get('ActivationDelay')),
                'range_tiles_if_subtiles': sub2t(acc.get('Range')), 'pet_max_distance_tiles_if_subtiles': sub2t(acc.get('RequirePetDistance')),
                'shield_pct': acc.get('ShieldPercent'), 'shield_s': tk2s(acc.get('ShieldTicks')),
                'consumes_ammo': bool(acc.get('ConsumesAmmo')) or (bool(sk) and 'UseWeaponAmmo' in str(sk.get('BooleanAttributes') or '')),
                'stops_movement': bool(acc.get('StopMovement')), 'interrupts_action': bool(acc.get('InterruptsAction')),
                'custom_values': {k: acc[k] for k in ('CustomValue1', 'CustomValue2', 'CustomValue3', 'CustomValue4', 'CustomValue5', 'CustomValue6') if acc.get(k) is not None},
                'card_values': {k: gc[k] for k in ('Value', 'Value2', 'Value3', 'Value4') if gc.get(k) is not None},
                'status_self': M.status(acc.get('StatusEffectSelf')), 'status_enemy': M.status(acc.get('StatusEffectEnemy')),
                'status_ally': M.status(acc.get('StatusEffectAlly')),
                'area_effect': M.area(acc.get('AreaEffect')), 'pet_area_effect': M.area(acc.get('PetAreaEffect')),
                'custom_object': co_detail,
                'skill': M.attack(acc.get('Skill')) if sk else None,
                'raw': {'card': M.raw(gc, CARD_CLIENT_COLS), 'accessory': M.raw(acc, ('UseEffect', 'LoopingEffect', 'LoopingEffectPet', 'PetUseEffect'))},
            })
            glist.append(entry)
        gadgets[key] = {'internal_name': iname, 'gadgets': glist}

        # ---------------- star powers / hypercharges
        def card_effect(cd):
            tid = cd.get('TID') or ''
            d_en, bad = M.render(en.get(tid + '_DESC'), cd)
            d_de, _ = M.render(de.get(tid + '_DESC'), cd)
            e = {'name': cd['Name'], 'tid': tid, 'en': en.get(tid), 'de': de.get(tid),
                 'desc_en': en.get(tid + '_DESC'), 'desc_de': de.get(tid + '_DESC'),
                 'desc_en_resolved': d_en, 'desc_de_resolved': d_de, 'unresolved_placeholders': bad,
                 'type': cd.get('Type'),
                 'values': {k: cd[k] for k in ('Value', 'Value2', 'Value3', 'Value4', 'Value5', 'Value6') if cd.get(k) is not None},
                 'status_effect': M.status(cd.get('StatusEffect')),
                 'status_effect_hypercharged': M.status(cd.get('StatusEffectOvercharged')),
                 'traits': [M.trait(n) for n in names_of(cd.get('Traits'))],
                 'area_effect': M.area(cd.get('AreaEffect')),
                 'projectiles': [M.projectile(n) for n in names_of(cd.get('Projectiles'))],
                 'components': [M.component(n) for n in names_of(cd.get('Components'))],
                 'raw': M.raw(cd, CARD_CLIENT_COLS)}
            # what it changes, in one line: trait type/value or status effect categories
            eff = []
            for t in e['traits']:
                if t and t.get('type'):
                    eff.append({'stat': t['type'], 'value': t.get('value'),
                                'status': (t.get('status') or {}).get('category')})
            st = e['status_effect']
            if st:
                eff.append({'status': st.get('category'), 'duration_s': st.get('duration_s')})
            e['effect_summary'] = eff
            txt = d_en or ''
            e['decode_level'] = ('partial' if bad else 'raw_values' if '{VALUE' in txt else 'full') if txt else ('full' if eff else 'none')
            e['decoded'] = e['decode_level'] in ('full', 'raw_values') or bool(eff)
            return clean(e)

        sps[key] = {'internal_name': iname, 'star_powers': [card_effect(x) for x in cards_by[iname].get(4, [])]}
        hlist = [card_effect(x) for x in cards_by[iname].get(6, [])]
        hcs[key] = clean({
            'internal_name': iname,
            'stat_boosts': clean({'damage_pct': c.get('OverchargeDamagePercent'), 'speed_pct': c.get('OverchargeSpeedPercent'),
                                  'shield_pct': c.get('OverchargeShieldPercent'),
                                  'source': 'characters.csv OverchargeDamagePercent / OverchargeSpeedPercent / OverchargeShieldPercent'}),
            'charge': clean({'hypercharge_charge_mul_pct': c.get('OverchargeChargeMul'),
                             'passive_charge_mul_pct': c.get('OverchargePassiveChargeMul'),
                             'rule': 'hypercharge meter fills from the same hits as the Super, scaled by OverchargeChargeMul % '
                                     '(inferred from the column name; full-meter constant not in the tables)'}),
            'duration_s': None, 'duration_note': 'not in the tables (code constant; buddy text TID_BUDDY_HYERPCHARGE_DURATION adds +2 s)',
            'hypercharged_super_skill': hyper_sup,
            'hypercharged_super_objects': (sup or {}).get('hypercharged'),
            'hypercharges': hlist})

        # ---------------- movement
        mob, kb, applied, buffs = [], [], {}, {}

        def collect(src):
            def fn(d, path):
                if 'dash' in d and isinstance(d['dash'], dict):
                    mob.append(dict(source=src, skill=d.get('skill'), **d['dash']))
                ps = d.get('pushback_strength')
                if isinstance(ps, (int, float)) and ps:
                    kb.append({'source': src, 'object': d.get('name') or d.get('skill'), 'strength': ps,
                               'kind': 'pull' if ps < 0 else 'knockback'})
                if 'category' in d and isinstance(d.get('category'), list):
                    cats = set(d['category'])
                    tgt = path[-1] if path else ''
                    rec = {k: d.get(k) for k in ('name', 'category', 'duration_s', 'slow_pct', 'slow_abs_tiles_s', 'speed_boost_pct',
                                                 'speed_boost_abs_tiles_s', 'base_speed_increase_pct', 'shield_pct', 'dps') if d.get(k) is not None}
                    rec['source'] = src
                    if cats & {'stun', 'slow', 'lose_control', 'silence', 'taunt'} and 'ally' not in tgt and 'self' not in tgt:
                        applied.setdefault(d['name'], rec)
                    elif cats & {'speed_boost', 'shield', 'invisibility', 'damage_boost'}:
                        buffs.setdefault(d['name'], rec)
            return fn
        _walk(main, collect('main'))
        _walk(sup, collect('super'))
        for gi, gd in enumerate(glist):
            _walk(gd, collect('gadget%d:%s' % (gi + 1, gd.get('en'))))
        for sp in sps[key]['star_powers']:
            _walk(sp, collect('star_power:%s' % sp.get('en')))
        for hc in hlist:
            _walk(hc, collect('hypercharge:%s' % hc.get('en')))
        moves[key] = clean({
            'internal_name': iname, 'speed_units_s': c.get('Speed'), 'speed_tiles_s': u2t(c.get('Speed')),
            'hypercharge_speed_pct': c.get('OverchargeSpeedPercent'), 'can_walk_over_water': bool(c.get('CanWalkOverWater')),
            'dashes_jumps': mob, 'knockback_pull': kb,
            'crowd_control_applied': sorted(applied.values(), key=lambda r: r['name']),
            'self_buffs': sorted(buffs.values(), key=lambda r: r['name'])})

        def ok_attack(a):
            return bool(a) and bool(a.get('damage') or a.get('projectiles') or a.get('area_effects') or a.get('dash')
                                    or a.get('summons') or a.get('self_status_on_use') or a.get('shield') or a.get('behavior') != 'Attack')
        cov[key] = {
            'name_en': b.get('name_en'), 'internal_name': iname,
            'main': ok_attack(main), 'super': ok_attack(sup),
            'gadget1': len(glist) > 0 and glist[0].get('cooldown_s') is not None,
            'gadget2': len(glist) > 1 and glist[1].get('cooldown_s') is not None,
            'star_power1': len(sps[key]['star_powers']) > 0 and sps[key]['star_powers'][0].get('decoded', False),
            'star_power2': len(sps[key]['star_powers']) > 1 and sps[key]['star_powers'][1].get('decoded', False),
            'hypercharge': bool(hlist) and hlist[0].get('decoded', False),
            'n_gadgets': len(glist), 'n_star_powers': len(sps[key]['star_powers']), 'n_hypercharges': len(hlist),
            'unresolved': [p for g in glist for p in g.get('unresolved_placeholders', [])] +
                          [p for s in sps[key]['star_powers'] + hlist for p in s.get('unresolved_placeholders', [])],
        }

    units_meta = {'distance': 'tiles (raw: game units, 300 per tile; ranges: sub-tiles, 3 per tile)', 'speed': 'tiles/s',
                  'time': 'seconds (raw: ms or 20 Hz ticks)', 'damage_hp': 'power 1 (power 11 = x2)',
                  'raw': 'every object keeps its table row in `raw`'}
    common = dict(meta, units=units_meta, assumptions=ASSUMPTIONS)
    dump(out / 'attacks.json', {'_meta': dict(common, note='per brawler: main attack and super (skills.csv) with projectiles, area effects, '
                                                           'status effects, dashes and summons resolved recursively. shape tags: cone, burst, '
                                                           'lob, pierce, bounce, boomerang, chain, beam, dash, summon, area_around_self, '
                                                           'pattern:<AttackPattern>. See attack_patterns.',
                                              attack_patterns={str(k): v for k, v in ATTACK_PATTERNS.items()}),
                                'brawlers': attacks})
    dump(out / 'supers.json', {'_meta': dict(common, note='Super per brawler: charge rule columns, estimated hits to charge (assumption '
                                                          'super_full_charge), full attack detail incl. dash/summons/shields/heals and the '
                                                          'hypercharged variant.', super_full_charge_assumed=SUPER_FULL_CHARGE),
                               'brawlers': supers})
    dump(out / 'gadgets_params.json', {'_meta': dict(common, note='Both gadgets per brawler: cards.csv MetaType 5 + accessories.csv + skills.csv. '
                                                                  'cooldown_s from accessories.Cooldown (ticks/20) or skills.BonusSkillCooldown '
                                                                  '(ms) for skill gadgets. Descriptions with table placeholders resolved.'),
                                       'brawlers': gadgets})
    dump(out / 'star_powers_params.json', {'_meta': dict(common, note='Star powers per brawler: card type + values + linked traits/status '
                                                                      'effects/areas decoded; effect_summary lists the changed stat.'),
                                           'brawlers': sps})
    dump(out / 'hypercharges_params.json', {'_meta': dict(common, note='Hypercharge per brawler: stat boosts and charge multiplier from '
                                                                       'characters.csv, hypercharge card(s), hypercharged super objects.'),
                                            'brawlers': hcs})
    all_status = {n: M.status(n) for n in sorted(M.se)}
    dump(out / 'status_effects.json', {'_meta': dict(common, note='every status_effects_logic row: duration, tick, damage/heal per tick, '
                                                                  'slow/speed (%, absolute tiles/s), shield %, stun/silence/taunt flags; '
                                                                  'category summarises the effect.'),
                                       'status_effects': all_status})
    return dict(M=M, attacks=attacks, supers=supers, gadgets=gadgets, sps=sps, hcs=hcs, moves=moves, cov=cov)


# ----------------------------------------------------------------------------------------------- global rules
def V(value, source, unit=None, note=None, **kw):
    d = {'value': value, 'unit': unit, 'source': source, 'note': note}
    d.update(kw)
    return {k: v for k, v in d.items() if v is not None}


NOT_IN_DATA = 'NOT IN THE TABLES (code constant)'


def build_rules(tables, en, de, out, meta, mech):
    M = mech['M']
    glob = {g['Name']: g for g in tables.get('globals', [])}
    cglob = {g['Name']: g for g in tables.get('client_globals', [])}
    modes = {m['Name']: m for m in tables.get('game_mode_variations', [])}
    items = M.items
    gv = lambda n: (glob.get(n) or {}).get('NumberValue')     # noqa: E731
    cv = lambda n: (cglob.get(n) or {}).get('NumberArray') or (cglob.get(n) or {}).get('NumberValue')  # noqa: E731

    mode_cols = ('BattleTicks', 'RespawnSeconds', 'MaxScore', 'TeamSize', 'TeamCount', 'NumberOfRounds', 'HasOvertime',
                 'OvertimeHasGoldenGoal', 'ModeCarryable', 'AllowAttackWhileCarrying', 'IsGoalBasedMode', 'ModeHasSecondaryRespawnPoints',
                 'RoundResetsWhenObjectiveIsMissing', 'PlayersCollectPowerCubes', 'MaxPowerCubesToDrop', 'HasBoxesWithPowerCubes',
                 'DroppedItemOnDeath', 'ModeHasFillingPoison', 'GasSpeedPercent', 'GasCenterRandomAreaSize', 'HasSpawnProtectionInTheStart',
                 'IsBattleRoyale', 'IsSoloMode', 'IsSoloModeWithRespawns', 'StunOnDeath', 'DisableMapMirroring', 'ShouldSpawnCloseToTeammate',
                 'HasAntiTeamingFeatures', 'HasTimerAndCanEndBeforeTimerRunsOut')
    per_mode = {}
    for n, m in modes.items():
        if m.get('Disabled') or re.match(r'^[0-9a-f]{40}$', n):
            continue
        e = {k: m.get(k) for k in mode_cols if m.get(k) is not None}
        if 'BattleTicks' in e:
            e['match_length_s'] = e['BattleTicks']
        if 'RespawnSeconds' in e:
            e['respawn_s'] = None if e['RespawnSeconds'] < 0 else e['RespawnSeconds']
        e['name_en'] = en.get(m.get('TID'))
        per_mode[n] = e

    lootbox = M.ch.get('LootBox', {})
    cube = items.get('BattleRoyaleBuff', {})
    hc_item = items.get('Hypercharge', {})
    gears = {}
    for gb in tables.get('gear_boosts', []):
        info = en.get(gb.get('InfoTID') or '')
        gears[gb['Name']] = clean({
            'title_en': en.get(gb.get('TID') or ''), 'info_en': (info or '').replace('<NUM>', str(gb.get('ModifierValue'))),
            'rarity': gb.get('Rarity'), 'value': gb.get('ModifierValue'), 'value_type': gb.get('ModifierType'),
            'status_effect': M.status(gb.get('StatusEffect')), 'limited_to_brawlers': names_of(gb.get('ExtraHerosAvailableTo')) or None,
            'source': 'gear_boosts.csv ModifierValue/ModifierType'})
    destructible = [clean({'code': t.get('TileCode'), 'name': t.get('Name'), 'destructible': bool(t.get('IsDestructible')),
                           'destructible_by_normal_attack': bool(t.get('IsDestructibleNormalWeapon')),
                           'destroyed_in_overtime': bool(t.get('IsDestructibleOvertime')), 'health': t.get('Health'),
                           'health_states': t.get('HealthStates'), 'lifetime_ticks': t.get('Lifetime'),
                           'damage_per_tick': t.get('Damage'), 'bouncer': bool(t.get('IsBouncer'))})
                    for t in tables.get('tiles', []) if t.get('TileCode') not in ('.', None) and
                    (t.get('IsDestructible') or t.get('IsDestructibleOvertime') or t.get('Health') or t.get('IsDestructibleNormalWeapon'))]
    ball_comp = M.component('CarryablePrecalculated')
    lb = M.carry.get('LaserBall', {})
    kick = M.sk.get('DummySkillForLaserBall', {})
    skick = M.sk.get('DummyUltiSkillForLaserBall', {})
    bproj = M.pj.get('DummyProjectileForLaserBall', {})
    ballc = M.ch.get('LaserBall', {})
    # star power evidence for regen
    stalker_sp = next((c for c in M.cards if c.get('TID') == 'TID_STALKER_SP_1'), None)

    rules = collections.OrderedDict()
    rules['units'] = {'tile_units': TILE, 'subtiles_per_tile': 3, 'ticks_per_second': TICKS_PER_S, 'power11_multiplier': POWER11_MUL,
                      'source': 'units.json (verified against src/brawlers.json and in-game texts)'}
    rules['super_charge'] = {
        'full_bar_points': V(SUPER_FULL_CHARGE, NOT_IN_DATA, 'charge points', 'assumption super_full_charge'),
        'per_hit_formula': 'charge = power-1 damage of the hit (or skills.DamageForUlti if >= 0) x characters.UltiChargeMul / 100; '
                           'hits by the Super itself use UltiChargeUltiMul; DoT ticks charge UltiChargePercent % of their damage; '
                           'projectiles with IgnoreDamageChangeForUltiCharge charge with the un-scaled damage (falloff ignored)',
        'columns': {'UltiChargeMul': 'characters.csv (per brawler, %)', 'UltiChargeUltiMul': 'characters.csv (super hits, %)',
                    'ChargeUltiFromDamage': 'characters.csv (tanks: charge from damage TAKEN, raw)',
                    'ChargeUltiAutomatically': 'characters.csv (charge points per second, e.g. Darryl/Edgar 132 -> ~30 s)',
                    'ChargeUltiFromHealing': 'characters.csv (healers, raw)', 'UltiUses': 'characters.csv (supers stored, e.g. Darryl 2)',
                    'UltiChargePercent': 'status_effects.csv (% of DoT damage that charges)',
                    'UltiChargeChangePercent / SuperChargeScalePercent': 'projectiles_logic.csv / area_effects_logic.csv',
                    'DamageForUlti': 'skills.csv (-1 = use damage)'},
        'gear_super_charge_pct': V((next((g for g in tables.get('gear_boosts', []) if g['Name'] == 'SuperChargeRate'), {}) or {}).get('ModifierValue'),
                                   'gear_boosts.csv SuperChargeRate.ModifierValue', '%'),
        'mode_multipliers': {k: V(gv(k), 'globals.csv ' + k) for k in ('COOP_ULTI_CHARGE_MUL', 'COOP_ULTI_CHARGE_DIV', 'MOD_FAST_ULTI_CHARGE_MUL',
                                                                        'MOD_FAST_ULTI_CHARGE_DIV', 'BOSS_ULTI_CHARGE_MUL', 'BOSS_ULTI_CHARGE_DIV')},
        'per_brawler': 'supers.json brawlers.<name>.charge (hits_to_super_assumed, full_attacks_to_super_assumed)',
    }
    rules['hypercharge'] = {
        'stat_boosts': 'characters.csv OverchargeDamagePercent / OverchargeSpeedPercent / OverchargeShieldPercent (per brawler, typically 5/20/5)',
        'charge_mul': 'characters.csv OverchargeChargeMul (% of super charge that also fills the hypercharge meter; inferred)',
        'duration_s': V(None, NOT_IN_DATA, 's', 'commonly ~5 s; TID_BUDDY_HYERPCHARGE_DURATION buddy bonus: +2 s'),
        'hypercharge_pickup_item': V(M.raw(hc_item), 'items_logic.csv Hypercharge', note='Value/Value2/Value3 raw (special modes)'),
        'per_brawler': 'hypercharges_params.json',
    }
    rules['ammo_reload'] = {
        'ammo': 'skills.csv MaxCharge (weapon: usually 3)', 'reload_one_ammo_s': 'skills.csv RechargeTime / 1000',
        'min_time_between_attacks_s': 'skills.csv Cooldown / 1000', 'attack_duration_s': 'skills.csv ActiveTime / 1000',
        'model': 'one ammo bar refills every RechargeTime while not full (standard rule; reload speed modifiers: status '
                 'DecreaseReloadTimePercent, gear ReloadSpeed %, traits AddReloadSpeedPercent)',
        'reload_speed_classes_ms': V(cv('RELOAD_SPEED_CLASSES'), 'client_globals.csv RELOAD_SPEED_CLASSES', 'ms', 'UI buckets (very slow ... very fast)'),
        'gear_reload_speed_pct': V(gears.get('ReloadSpeed', {}).get('value'), 'gear_boosts.csv ReloadSpeed', '%'),
    }
    rules['health_regen'] = {
        'out_of_combat_delay_s': V(None, NOT_IN_DATA, 's', 'commonly 3 s after last damage dealt/taken (unverified)'),
        'regen_rate': V(None, NOT_IN_DATA, None, 'commonly 13 % of max health per second (unverified)'),
        'gear_health_regen': V(gears.get('HealthRegen', {}).get('value'), 'gear_boosts.csv HealthRegen.ModifierValue', '%',
                               'TID_GEAR_STANDING_HEAL_INFO: "RECOVER HEALTH 50% more effectively"'),
        'trait_regen_earlier_pct': V(as_num((M.tr.get('R_RegenFaster') or {}).get('Value')), 'traits.csv R_RegenFaster (AddRegenSpeed)', '%',
                                     'roguelite: regenerate +80 % earlier'),
        'alli_star_power_regen_delay_s': V(tk2s((stalker_sp or {}).get('Value')), 'cards.csv %s Value (ticks)' % (stalker_sp or {}).get('Name'), 's',
                                           'Alli regenerates out of combat after only this delay while enraged -> the default delay '
                                           'is longer') if stalker_sp else None,
        'event_modifier': 'TID_EVENT_MODIFIER_DESC_19: modifier that disables passive regeneration (so regen is a global rule)',
    }
    rules['respawn'] = {'per_mode_s': {n: e.get('respawn_s') for n, e in per_mode.items()},
                        'source': 'game_mode_variations.csv RespawnSeconds (-1 = no respawn)',
                        'spawn_protection': V(tk2s((M.se.get('SpawnProtection') or {}).get('DurationTicks')),
                                              'status_effects_logic.csv SpawnProtection.DurationTicks', 's',
                                              'cancelled by attacking / gadget / charge (BooleanAttributes)')}
    rules['match'] = {'per_mode': per_mode,
                      'note': 'BattleTicks is in SECONDS despite the name (Bounty 120 = 2:00). Brawl Ball 210 s = 2:30 regular + '
                              'golden-goal overtime (HasOvertime, OvertimeHasGoldenGoal); exact overtime length not in the tables.',
                      'afk_timer_s': V(gv('AFK_TIMER_SECONDS'), 'globals.csv AFK_TIMER_SECONDS', 's')}
    rules['overtime'] = {'modes_with_overtime': sorted(n for n, e in per_mode.items() if e.get('HasOvertime')),
                         'golden_goal_modes': sorted(n for n, e in per_mode.items() if e.get('OvertimeHasGoldenGoal')),
                         'tiles_destroyed_in_overtime': sorted({d['code'] for d in destructible if d.get('destroyed_in_overtime')}),
                         'source': 'game_mode_variations.csv HasOvertime/OvertimeHasGoldenGoal, tiles.csv IsDestructibleOvertime'}
    rules['poison_gas_showdown'] = {
        'modes': sorted(n for n, e in per_mode.items() if e.get('ModeHasFillingPoison')),
        'gas_speed_pct': {n: e['GasSpeedPercent'] for n, e in per_mode.items() if e.get('GasSpeedPercent')},
        'damage_per_second': V(None, NOT_IN_DATA, 'hp/s', 'commonly 1000 hp/s rising over time (unverified)'),
        'start_and_shrink_timing': V(None, NOT_IN_DATA, 's'),
        'source': 'game_mode_variations.csv ModeHasFillingPoison / GasSpeedPercent / GasCenterRandomAreaSize'}
    rules['power_cubes'] = {
        'per_cube_damage_pct': V(cube.get('Value'), 'items_logic.csv BattleRoyaleBuff.Value', '%'),
        'per_cube_hp': V(cube.get('Value2'), 'items_logic.csv BattleRoyaleBuff.Value2', 'hp'),
        'pickup_radius_tiles': V(sub2t(cube.get('TriggerRangeSubTiles')), 'items_logic.csv BattleRoyaleBuff.TriggerRangeSubTiles', 'tiles'),
        'box_hp': V(lootbox.get('Hitpoints'), 'characters.csv LootBox.Hitpoints', 'hp'),
        'max_cubes_dropped_on_death': {n: e['MaxPowerCubesToDrop'] for n, e in per_mode.items() if e.get('MaxPowerCubesToDrop')},
        'trait_power_cube_more_effective_pct': {n: as_num(t.get('Value')) for n, t in M.tr.items() if t.get('Type') == 'PowerCubeMoreEffective'}}
    rules['ball_brawl_ball'] = {
        'ball_collision_radius_tiles': V(u2t(ballc.get('CollisionRadius')), 'characters.csv LaserBall.CollisionRadius', 'tiles'),
        'kick_range_tiles': V(sub2t(first_num(kick.get('CastingRange'))), 'skills.csv DummySkillForLaserBall.CastingRange', 'tiles'),
        'super_kick_range_tiles': V(sub2t(first_num(skick.get('CastingRange'))), 'skills.csv DummyUltiSkillForLaserBall.CastingRange', 'tiles'),
        'ball_speed_tiles_s': V(u2t(bproj.get('Speed')), 'projectiles_logic.csv DummyProjectileForLaserBall.Speed', 'tiles/s'),
        'ball_bounces_off_walls': V(bool(bproj.get('IsBouncing')), 'projectiles_logic.csv DummyProjectileForLaserBall.IsBouncing'),
        'kick_cooldown_s': V(ms2s(kick.get('Cooldown')), 'skills.csv DummySkillForLaserBall.Cooldown', 's',
                             'min time between kicks/attacks; ActiveTime %s ms' % kick.get('ActiveTime')),
        'kick_over_walls': V(bool(lb.get('ThrowOverWalls')), 'carryables.csv LaserBall.ThrowOverWalls'),
        'max_height_units': V(lb.get('MaxZ'), 'carryables.csv LaserBall.MaxZ', 'units'),
        'rolls_and_bounces': V({'ShouldRoll': lb.get('ShouldRoll'), 'Bouncing': lb.get('Bouncing'), 'UseArc': lb.get('UseArc')}, 'carryables.csv LaserBall'),
        'own_team_can_pick_up': V(bool(lb.get('AllowOwnTeamPickup')), 'carryables.csv LaserBall.AllowOwnTeamPickup'),
        'attack_while_carrying': V(bool(per_mode.get('BrawlBall', {}).get('AllowAttackWhileCarrying')), 'game_mode_variations.csv BrawlBall.AllowAttackWhileCarrying',
                                   note='false: the attack button kicks the ball'),
        'pickup_radius_tiles': V(None, NOT_IN_DATA, 'tiles', 'ball has no trigger range in the tables; pickup = body contact '
                                 '(ball radius %.2f + brawler radius 0.40-0.48 tiles)' % ((ballc.get('CollisionRadius') or 0) / TILE)),
        'carrier_speed_modifier': V(None, NOT_IN_DATA, None, 'no speed status for the ball carrier exists in the tables (carrier moves at base speed)'),
        'friction_deceleration': V(ball_comp, 'components_logic.csv CarryablePrecalculated (used by BasketBall; LaserBall uses the plain '
                                   "'Carryable' component whose constants are in code)",
                                   note='LinearDecay 940 promille/tick, RollFrictionPromille 875, RollBounces 3: reference values for a '
                                        'simulator; the Brawl Ball ball itself travels at 2499 u/s up to the kick range'),
        'paintball_dodgeball_chargeball_reference': {n: M.raw(M.carry[n]) for n in ('PaintBall', 'DodgeBall', 'ChargeBall') if n in M.carry},
    }
    rules['destructible_walls'] = {'tiles': destructible,
                                   'note': 'walls are destroyed by attacks whose projectile pierces_walls / area destroys_walls (see attacks.json '
                                           'breaks_walls) and by overtime; Damageable1-4 tiles have Health.',
                                   'source': 'tiles.csv'}
    rules['healing'] = {
        'items': {n: clean({'heal': items[n].get('Value'), 'type': items[n].get('Type'), 'radius_tiles': sub2t(items[n].get('TriggerRangeSubTiles')),
                            'source': 'items_logic.csv %s.Value' % n}) for n in ('Health', 'HealthPack', 'Healing', 'Corpse') if n in items},
        'heal_over_time': 'status effects with Healing/TriggerRate (status_effects.json category hot)',
        'healing_reduction': 'projectiles_logic.csv SuppressHealing (%) / SuppressHealingTicks',
        'event_modifier_more_healing': 'TID_EVENT_MODIFIER_DESC_38: +30 % healing except passive regeneration'}
    rules['gadgets'] = {
        'uses_per_match': V(None, NOT_IN_DATA, None, 'limited (event modifier 41 "Gadgets have unlimited uses" implies a limit; '
                                                     'classically 3 per match); cooldown per gadget in gadgets_params.json'),
        'gear_gadget_cooldown_pct': V(gears.get('GadgetCooldown', {}).get('value'), 'gear_boosts.csv GadgetCooldown', '%')}
    rules['gears'] = gears
    rules['pickups'] = {n: M.item(n) for n in ('Speed', 'DamageAndSpeed', 'BattleRoyaleBuff', 'Health', 'HealthPack', 'Healing', 'Hypercharge') if n in items}
    rules['vision'] = {k: V(gv(k), 'globals.csv ' + k, note='camera/visibility rectangle (raw; unit not documented)')
                       for k in ('VISIBILITY_X', 'VISIBILITY_UP', 'VISIBILITY_DOWN', 'VISIBILITY_HORIZONTAL_MARGIN',
                                 'VISIBILITY_VERTICAL_MARGIN_1', 'VISIBILITY_VERTICAL_MARGIN_2')}
    rules['vision']['bush_reveal_distance'] = V(None, NOT_IN_DATA, 'tiles', 'enemies in bushes are revealed when close; '
                                                'Leon super reveal distance 4 tiles (skills.csv NinjaUlti.SeeInvisibilityDistance 1200)')
    rules['vision']['gear_vision_reveal_s'] = V(tk2s(gears.get('Vision', {}).get('value')), 'gear_boosts.csv Vision (ticks)', 's')
    rules['classes'] = {'movement_speed_classes_units_s': V(cv('MOVEMENT_SPEED_CLASSES'), 'client_globals.csv MOVEMENT_SPEED_CLASSES', 'units/s'),
                        'range_classes_subtiles': V(cv('RANGE_CLASSES'), 'client_globals.csv RANGE_CLASSES', 'sub-tiles'),
                        'reload_speed_classes_ms': V(cv('RELOAD_SPEED_CLASSES'), 'client_globals.csv RELOAD_SPEED_CLASSES', 'ms')}
    rules['emotes'] = {'cooldown_s': V(tk2s(gv('EMOTE_COOLDOWN_TICKS')), 'globals.csv EMOTE_COOLDOWN_TICKS', 's')}
    rules['not_in_data'] = [
        'super full-bar constant (assumed 4000, see super_charge)', 'hypercharge duration and full-meter constant',
        'health regeneration delay and rate', 'showdown poison gas damage and timing', 'gadget uses per match',
        'ball friction/deceleration for the Brawl Ball ball, pickup radius, carrier speed', 'bush reveal distance',
        'knock-back distance per PushbackStrength', 'DoT area tick period']
    dump(out / 'rules.json', {'_meta': dict(meta, note='Global battle rules. Every value: {value, unit, source (table.column), note}. '
                                                       'Values marked NOT IN THE TABLES are code constants; community values are given in '
                                                       'notes only, clearly labelled unverified.', assumptions=ASSUMPTIONS),
                              'rules': rules})

    # movement: global modifiers + per brawler
    mv_global = {
        'base_speed_classes_units_s': cv('MOVEMENT_SPEED_CLASSES'),
        'bush_speed_gear': M.status('GearSpeedBoostInBush'),
        'speed_pickup': M.status('ItemSpeedBoost'), 'damage_speed_pickup': M.status('ItemDamageAndSpeedBoost'),
        'water': 'tiles.csv Water (W) blocks walking (brawlers with can_walk_over_water excepted); InvisibleWater (V) likewise',
        'slow_tiles': [clean({'code': t.get('TileCode'), 'name': t.get('Name'), 'status_effect': M.status(t.get('StatusEffect'))})
                       for t in tables.get('tiles', []) if t.get('TileCode') in ('z', 'w', 'S', 'q')],
        'ball_carrier': 'no speed modifier in the tables',
        'hypercharge': 'characters.csv OverchargeSpeedPercent (per brawler)',
        'status_effects_slow': sorted(n for n, s in M.se.items() if s.get('SpeedReducePercent') or s.get('SpeedReduceAbsolute')),
        'status_effects_stun': sorted(n for n, s in M.se.items() if s.get('FullStun')),
        'note': 'per brawler: dashes_jumps (speed, distance, duration from skills ChargeSpeed/CastingRange), knockback_pull '
                '(raw strengths, negative = pull), crowd_control_applied (stuns/slows with duration and strength), self_buffs',
    }
    dump(out / 'movement.json', {'_meta': dict(meta, units={'speed': 'tiles/s', 'distance': 'tiles', 'time': 's'}, assumptions=ASSUMPTIONS),
                                 'global': mv_global, 'brawlers': mech['moves']})
    return rules


# ----------------------------------------------------------------------------------------------- map visuals
THEME_SLOTS = collections.OrderedDict([
    ('M', ('Wall1Model', 'Wall1Submesh')), ('X', ('Wall2Model', 'Wall2Submesh')), ('Y', ('CrateModel', 'CrateSubmesh')),
    ('C', ('BarrelModel', 'BarrelSubmesh')), ('T', ('ThemedModel', 'ThemedSubmesh')), ('D', ('ClutterModel', 'ClutterSubmesh')),
    ('B', ('FragileModel', 'FragileSubmesh')), ('F', ('Grass', None)), ('R', ('Grass', None)), ('W', ('WaterTileModel', None)),
    ('N', ('FenceModel', None)), ('a', ('RopeFenceModel', None)), ('b', ('TrainTrackModel', None)),
    ('E', ('IndestructibleFenceModel', None)), ('I', ('IndestructibleModel', None)),
    ('È', ('IndestructibleDeco1Model', 'IndestructibleDeco1Submesh')), ('É', ('IndestructibleDeco2Model', 'IndestructibleDeco2Submesh')),
    ('Ê', ('IndestructibleDeco3Model', 'IndestructibleDeco3Submesh')), ('Ë', ('IndestructibleDeco4Model', 'IndestructibleDeco4Submesh')),
    ('À', ('Damageable1Model', 'Damageable1Submesh')), ('Á', ('Damageable2Model', 'Damageable2Submesh')),
    ('Â', ('Damageable3Model', 'Damageable3Submesh')), ('Ã', ('Damageable4Model', 'Damageable4Submesh')),
])


def build_map_visuals(tables, out, meta, bb_maps, locations, sprite_info=None):
    themes = {}
    tile_export = {t.get('TileCode'): t.get('BaseExportName') for t in tables.get('tiles', [])
                   if t.get('TileCode') not in ('.', '-', None) and t.get('BaseExportName') not in (None, 'custom')}
    for th in tables.get('location_themes', []):
        pre = th.get('TileSetPrefix')
        rgb = lambda p: [th.get(p + 'Red'), th.get(p + 'Green'), th.get(p + 'Blue')] if th.get(p + 'Red') is not None else None  # noqa: E731
        tiles = {}
        for code, (mcol, scol) in THEME_SLOTS.items():
            if th.get(mcol) is None:
                continue
            tiles[code] = clean({'model': th.get(mcol), 'submesh': th.get(scol) if scol else None,
                                 'map_preview_sprite_prefix': (pre or '') + tile_export[code] if code in tile_export and pre else None})
        themes[th['Name']] = clean({
            'disabled': bool(th.get('Disabled')), 'tileset_prefix': pre,
            'map_preview_ground_rgb': rgb('MapPreviewBGColor'), 'map_preview_sky_rgb': rgb('MapPreviewSkyColor'),
            'ground_model': th.get('GroundModel'), 'environment_model': th.get('EnvironmentModel'),
            'ball_skin_override': th.get('LaserBallSkinOverride'), 'tiles': tiles,
            'map_size': [th.get('MapWidth'), th.get('MapHeight')] if th.get('MapWidth') else None})
    if sprite_info:
        for name, info in sprite_info.get('theme_colors', {}).items():
            if name in themes:
                themes[name]['tile_sprite_mean_rgb'] = info
    bb = {}
    for m, e in sorted(bb_maps.items()):
        th_names = sorted({locations[l].get('theme') for l in e['locations'] if locations.get(l, {}).get('theme')})
        enabled = [l for l in e['locations'] if not locations.get(l, {}).get('disabled')]
        used = sorted(set(''.join(e['grid'])))
        bb[m] = clean({
            'names_en': e['names_en'], 'names_de': e['names_de'], 'enabled': not e['disabled_everywhere'],
            'locations': e['locations'], 'enabled_locations': enabled, 'themes': th_names,
            'tileset_prefixes': sorted({themes[t].get('tileset_prefix') for t in th_names if t in themes and themes[t].get('tileset_prefix')}),
            'tile_codes_used': used,
            'tile_models': {t: {c: themes[t]['tiles'][c] for c in used if c in themes.get(t, {}).get('tiles', {})}
                            for t in th_names if t in themes},
            'map_preview_ground_rgb': {t: themes[t].get('map_preview_ground_rgb') for t in th_names if t in themes},
            'tile_sprite_mean_rgb': {t: {c: v for c, v in themes[t].get('tile_sprite_mean_rgb', {}).items() if c in used}
                                     for t in th_names if t in themes and themes[t].get('tile_sprite_mean_rgb')},
        })
    dump(out / 'map_visuals.json', {
        '_meta': dict(meta, note='location_themes.csv: per theme the 3D model used for every tile code (walls M/X, crates Y, barrels C, '
                                 'bushes F/R = Grass, water W, fences N/a/E, indestructible I, ...), the tileset prefix of the 2D map-preview '
                                 'sprites in sc/level.sc (<prefix><BaseExportName>_mid_1 etc.) and the map-preview ground colour. '
                                 'brawl_ball_maps: theme(s) of every Brawl Ball map via locations.csv LocationTheme -> predict wall/bush '
                                 'colours per map. tile_sprite_mean_rgb (only with --sprites) = mean RGB of the opaque pixels of the 2D map tile '
                                 'sprite <prefix><base>_mid_1 per tile code (walls, bushes, crates, water ...).',
                      tile_code_to_export_base=tile_export, slots={c: s[0] for c, s in THEME_SLOTS.items()}),
        'themes': themes, 'brawl_ball_maps': bb})
    return themes, bb


# ----------------------------------------------------------------------------------------------- coverage
def write_coverage(out, mech, sprite_index, meta):
    cov, sps, hcs = mech['cov'], mech['sps'], mech['hcs']
    spr = {}
    for e in (sprite_index or {}).get('files', []):
        if e.get('brawler'):
            spr.setdefault(e['brawler'], []).append(e['category'])
    mark = lambda b: '✓' if b else '✗'          # noqa: E731
    L = ['# Coverage report', '',
         'Generated by tools/extract_game_data.py (%s). One line per playable brawler (%d). ✓ = decoded with numbers, '
         '~ = present but only raw <VALUEn> placeholders (unit conversion left to the reader), ✗ = missing/not decodable.' % (meta.get('source'), len(cov)), '',
         '| brawler | internal | main | super | gadget 1 | gadget 2 | star power 1 | star power 2 | hypercharge | sprite |',
         '|---|---|---|---|---|---|---|---|---|---|']
    full = 0
    tot = collections.Counter()

    def lvl(lst, i):
        if len(lst) <= i:
            return '✗'
        x = lst[i]
        return '✓' if x.get('decode_level') == 'full' or (x.get('effect_summary') and x.get('decode_level') != 'partial') else \
               '~' if x.get('decode_level') == 'raw_values' else '✗'
    for k, c in sorted(cov.items()):
        s = sps[k]['star_powers']
        h = hcs[k].get('hypercharges', [])
        sp_ = spr.get(k, [])
        row = [mark(c['main']), mark(c['super']), mark(c['gadget1']), mark(c['gadget2']), lvl(s, 0), lvl(s, 1), lvl(h, 0),
               ('✓ ' + '+'.join(sorted(set(sp_)))) if sp_ else '✗']
        for name, v in zip(('main', 'super', 'g1', 'g2', 'sp1', 'sp2', 'hc', 'sprite'), row):
            tot[name + v[0]] += 1
        if all(v[0] in '✓~' for v in row[:7]):
            full += 1
        L.append('| %s | %s | %s |' % (c['name_en'], c['internal_name'], ' | '.join(row)))
    L += ['', '## Summary', '',
          '* brawlers with main, super, both gadgets, both star powers and hypercharge present (✓ or ~): **%d / %d**' % (full, len(cov))]
    for name in ('main', 'super', 'g1', 'g2', 'sp1', 'sp2', 'hc', 'sprite'):
        L.append('* %s: ✓ %d, ~ %d, ✗ %d' % (name, tot[name + '✓'], tot[name + '~'], tot[name + '✗']))
    unres = collections.Counter()
    for c in cov.values():
        for p in c['unresolved']:
            unres[p] += 1
    L += ['', '## Could not be decoded (and why)', '',
          '* **Super full-bar constant, hypercharge duration/meter size, health regeneration, showdown gas damage, gadget uses per match, '
          'Brawl Ball ball friction/pickup radius/carrier speed, bush reveal distance, knock-back distance per strength unit, DoT area '
          'tick period**: hard-coded in the game executable, not present in any table (decompiling is out of scope). Assumptions/community '
          'values are labelled in rules.json.',
          '* **<VALUEn> placeholders** in star-power/hypercharge texts: formatted by type-specific client code; raw values are given '
          '(`{VALUEn=raw}`), with automatic ms->s and attack_range->% conversion where provable.',
          '* **Description placeholders that reference client-only computed properties** (resolver could not map them to a table column):']
    for p, n in unres.most_common():
        L.append('  * `%s` (%d)' % (p, n))
    L += ['* **Units not provable from the tables**: BulletExplosionBulletDistance / ChainTravelDistance / bounce distances (given raw and '
          '"_if_subtiles"), skills.Spread for non-fan patterns, PushbackStrength.',
          '* **3D models** (`res/sc3d/*.glb`, proprietary FLA2 flatbuffer chunk): not converted; only their textures (.sctx) are decoded. '
          'See sprites.json `_meta.render_3d`.',
          '* **2D sprites inside .sc atlases**: atlases are decoded as whole sheets; cutting single exports needs the SC2 shape tables '
          '(see sprites.json `_meta`).']
    (out / 'coverage.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    mech['coverage_totals'] = dict(tot)
    return full


# ----------------------------------------------------------------------------------------------- main build
def dump(path, obj, indent=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
        f.write('\n')


def build(root, out, zf, prefix, sprites):
    res = root / 'res'
    logic, client, loc = res / 'csv_logic', res / 'csv_client', res / 'localization'
    meta = {'source': os.path.basename(zf.filename)}

    # raw dump of every table
    tables = {}
    for d in (logic, client):
        for p in sorted(d.glob('*.csv')):
            try:
                tables[p.stem] = table(p)
            except Exception as e:
                print('  table %s failed: %s' % (p.name, e))
    for name, rows in tables.items():
        if name != 'maps':
            dump(out / 'raw' / (name + '.json'), rows, indent=None)

    en, de, patched = load_texts(loc)
    texts = {tid: {'en': en.get(tid), 'de': de.get(tid)} for tid in sorted(set(en) | set(de))}
    dump(out / 'texts_de_en.json', {'_meta': dict(meta, count=len(texts), patched_from_texts_patch=patched,
                                                  note='TID -> {en, de}; texts.csv (EN) + de.csv (DE), texts_patch.csv applied. '
                                                       'Placeholders like <n1>, <VALUE1>, <c00cc00>colour</c>, \\n are kept verbatim.'),
                                    'texts': texts})

    projectiles = index(tables['projectiles_logic'])
    skills = index(tables['skills'])
    area = index(tables['area_effects_logic'])
    accessories = index(tables['accessories'])
    archetypes = index(tables['class_archetypes'])
    chars = tables['characters']
    cards = tables['cards']

    # ---------------- projectiles / skills / area effects
    dump(out / 'projectiles.json', {'_meta': dict(meta, units='speed: game units per second (300 units = 1 tile); radius: units'),
                                    'projectiles': {k: projectile_summary(v) for k, v in projectiles.items()}})
    dump(out / 'skills.json', {'_meta': dict(meta, units='range_subtiles = CastingRange (1/3 tile); times in ms; damage at power 1'),
                               'skills': {k: skill_summary(v, projectiles, area) for k, v in skills.items()}})
    dump(out / 'area_effects.json', {'_meta': dict(meta, units='Radius in units (300 = 1 tile), TimeMs in ms'),
                                     'area_effects': {k: {kk: vv for kk, vv in v.items() if kk in (
                                         'Name', 'Type', 'TimeMs', 'Radius', 'Damage', 'PushbackStrength', 'StunTicks',
                                         'DestroysEnvironment', 'StatusEffectEnemy', 'StatusEffectAlly')}
                                         for k, v in area.items()}})

    # ---------------- cards: unlock / star powers / gadgets / hypercharges
    unlock = {}
    by_target = collections.defaultdict(lambda: collections.defaultdict(list))
    for c in cards:
        mt, tgt = c.get('MetaType'), c.get('Target')
        if mt == 0 and c.get('Type') == 'unlock' and not c.get('Disabled'):
            unlock[tgt] = c
        if mt in (4, 5, 6) and tgt:
            by_target[tgt][mt].append(c)

    def card_entry(c):
        tid = c.get('TID')
        e = {'name': c['Name'], 'tid': tid, 'en': en.get(tid), 'de': de.get(tid),
             'desc_en': en.get((tid or '') + '_DESC'), 'desc_de': de.get((tid or '') + '_DESC'),
             'type': c.get('Type'), 'disabled': bool(c.get('Disabled')),
             'values': [c.get('Value%s' % s) for s in ('', '2', '3', '4', '5', '6')]}
        for k in ('StatusEffect', 'AreaEffect', 'Projectiles', 'Traits', 'Skill', 'SubType'):
            if c.get(k) is not None:
                e[k[0].lower() + k[1:]] = c[k]
        if c.get('MetaType') == 5:
            acc = accessories.get(c.get('Skill') or '')
            if acc:
                e['accessory'] = {k: v for k, v in acc.items() if k in (
                    'Type', 'Cooldown', 'ActivationDelay', 'ActiveTicks', 'Range', 'Skill', 'AreaEffect',
                    'StatusEffectSelf', 'StatusEffectEnemy', 'StatusEffectAlly', 'ShieldPercent', 'ShieldTicks',
                    'CustomValue1', 'CustomValue2', 'CustomValue3', 'ConsumesAmmo')}
                if acc.get('Cooldown') is not None:
                    e['cooldown_s'] = round(acc['Cooldown'] * TICK_MS / 1000.0, 2)
                sk = skills.get(acc.get('Skill') or '')
                if sk:
                    e['skill'] = skill_summary(sk, projectiles, area)
        return e

    def per_brawler(mt):
        return {tgt: [card_entry(c) for c in d[mt]] for tgt, d in by_target.items() if d.get(mt)}

    sp, gd, hc = per_brawler(4), per_brawler(5), per_brawler(6)
    dump(out / 'star_powers.json', {'_meta': dict(meta, note='cards.csv MetaType 4, keyed by internal character name; values = Value..Value6 (raw)'), 'star_powers': sp})
    dump(out / 'gadgets.json', {'_meta': dict(meta, note='cards.csv MetaType 5 joined with accessories.csv (Cooldown in ticks, cooldown_s = /20) and skills.csv'), 'gadgets': gd})
    dump(out / 'hypercharges.json', {'_meta': dict(meta, note='cards.csv MetaType 6 (overcharge)'), 'hypercharges': hc})

    # ---------------- characters
    heroes = [c for c in chars if c.get('Type') == 'Hero' and not c.get('Disabled')]
    by_tid = collections.defaultdict(list)
    for c in heroes:
        by_tid[c.get('TID')].append(c['Name'])

    def char_entry(c):
        tid = c.get('TID')
        ca = archetypes.get(c.get('ClassArchetype') or '') or {}
        hp = c.get('Hitpoints')
        speed = c.get('Speed')
        e = {
            'internal_name': c['Name'], 'instance_id': c.get('InstanceID'), 'item_name': c.get('ItemName'),
            'name_en': en.get(tid), 'name_de': de.get(tid), 'tid': tid,
            'playable': c['Name'] in unlock, 'rarity': (unlock.get(c['Name']) or {}).get('Rarity'),
            'class': ca.get('Name'), 'class_en': en.get(ca.get('TID')), 'class_de': de.get(ca.get('TID')),
            'speed_units_s': speed, 'speed_tiles_s': None if speed is None else round(speed / TILE, 3),
            'hitpoints': hp, 'hitpoints_power11': None if hp is None else int(hp * POWER11_MUL),
            'collision_radius_units': c.get('CollisionRadius'),
            'collision_radius_tiles': None if c.get('CollisionRadius') is None else round(c['CollisionRadius'] / TILE, 3),
            'scale': c.get('Scale'), 'ulti_charge_mul': c.get('UltiChargeMul'), 'ulti_charge_ulti_mul': c.get('UltiChargeUltiMul'),
            'can_walk_over_water': c.get('CanWalkOverWater'), 'pet': c.get('Pet'), 'traits': c.get('Traits'),
            'weapon': skill_summary(skills.get(c.get('WeaponSkill') or ''), projectiles, area),
            'super': skill_summary(skills.get(c.get('UltimateSkill') or ''), projectiles, area),
            'overcharged_super': (c.get('OverchargedUltimateSkill') or None),
            'star_powers': [x['en'] for x in sp.get(c['Name'], []) if not x['disabled']],
            'gadgets': [x['en'] for x in gd.get(c['Name'], []) if not x['disabled']],
            'hypercharge': [x['en'] for x in hc.get(c['Name'], []) if not x['disabled']],
            'other_forms': [n for n in by_tid.get(tid, []) if n != c['Name']],
        }
        return {k: v for k, v in e.items() if v not in (None, [], '')}

    brawlers, forms = {}, {}
    for c in heroes:
        e = char_entry(c)
        if e.get('playable') and e.get('name_en'):
            key = e['name_en'].lower()
            if key in brawlers:
                key = key + '#' + c['Name']
            brawlers[key] = e
        else:
            forms[c['Name']] = e
    dump(out / 'characters.json', {
        '_meta': dict(meta, units={'speed_units_s': 'game units/s (300 units = 1 tile)', 'range_subtiles': '1/3 tile',
                                   'hitpoints': 'power 1 (power 11 = x2)', 'times': 'ms'},
                      note='brawlers: playable heroes (have an unlock card), keyed like src/brawlers.json (lower-case EN name). '
                           'other_heroes: transformed forms / event heroes (e.g. Meg without mech, Bonnie/Clyde forms).'),
        'brawlers': dict(sorted(brawlers.items())), 'other_heroes': forms})

    # ---------------- tiles
    tiles = []
    for t in tables['tiles']:
        tiles.append({k: v for k, v in {
            'name': t.get('Name'), 'code': t.get('TileCode'), 'dynamic_code': t.get('DynamicCode'),
            'blocks_movement': bool(t.get('BlocksMovement')), 'blocks_projectiles': bool(t.get('BlocksProjectiles')),
            'destructible': bool(t.get('IsDestructible')), 'destructible_by_normal_attack': bool(t.get('IsDestructibleNormalWeapon')),
            'is_bush': bool(t.get('IsForest')), 'is_bouncer': bool(t.get('IsBouncer')), 'status_effect': t.get('StatusEffect'),
            'damage': t.get('Damage'), 'health': t.get('Health'), 'respawn_seconds': t.get('RespawnSeconds'),
            'map_editor_visible': bool(t.get('MapEditorVisible'))}.items() if v not in (None,)})
    legend = {}
    for t in tiles:
        c = t['code']
        if c and c not in ('.', '-') and c not in legend:
            legend[c] = t['name']
    legend['.'] = 'Open (floor)'
    dump(out / 'tiles.json', {'_meta': dict(meta, note="tiles.csv. code '.' rows are objects placed by the game, '-' = dynamic (spawned) tiles."),
                              'tiles': tiles, 'legend': legend,
                              'object_codes_inferred': MAP_OBJECT_CODES})

    # ---------------- modes / locations
    modes = {}
    for m in tables['game_mode_variations']:
        tid = m.get('TID')
        modes[m['Name']] = {k: v for k, v in {
            'variation': m.get('Variation'), 'disabled': bool(m.get('Disabled')), 'tid': tid,
            'name_en': en.get(tid), 'name_de': de.get(tid), 'team_size': m.get('TeamSize'), 'team_count': m.get('TeamCount'),
            'max_score': m.get('MaxScore'), 'battle_ticks': m.get('BattleTicks'), 'respawn_seconds': m.get('RespawnSeconds'),
            'has_overtime': m.get('HasOvertime'), 'golden_goal': m.get('OvertimeHasGoldenGoal'),
            'carryable': m.get('ModeCarryable'), 'goal_based': m.get('IsGoalBasedMode'),
            'secondary_respawn_points': m.get('ModeHasSecondaryRespawnPoints'),
            'allow_attack_while_carrying': m.get('AllowAttackWhileCarrying'), 'is_horizontal': m.get('IsHorizontalMode'),
            'disable_map_mirroring': m.get('DisableMapMirroring')}.items() if v is not None}
    dump(out / 'modes.json', {'_meta': dict(meta, note='game_mode_variations.csv (selected columns; full table in raw/)'), 'modes': modes})

    maps_rows = tables['maps']
    grids = {}
    for m in maps_rows:
        data = m.get('Data')
        grid = data if isinstance(data, list) else [data]
        grid = [g or '' for g in grid]
        md = first(m.get('MetaData'))
        try:
            md = json.loads(md) if md else None
        except ValueError:
            pass
        grids[m['Map']] = {'grid': grid, 'metadata': md}

    locations = {}
    map_locs = collections.defaultdict(list)
    for l in tables['locations']:
        tid = l.get('TID')
        mp = l.get('Map')
        locations[l['Name']] = {k: v for k, v in {
            'disabled': bool(l.get('Disabled')), 'tid': tid, 'name_en': en.get(tid), 'name_de': de.get(tid),
            'mode': l.get('GameModeVariation'), 'map': mp, 'theme': l.get('LocationTheme'),
            'community_credit': l.get('CommunityCredit')}.items() if v is not None}
        if mp:
            map_locs[mp].append(l['Name'])
    dump(out / 'locations.json', {'_meta': dict(meta, note='locations.csv: one entry per playable location = mode + map + display name'),
                                  'locations': locations})

    maps_out = {}
    for name, g in grids.items():
        grid = g['grid']
        locs = map_locs.get(name, [])
        maps_out[name] = {k: v for k, v in {
            'width': max((len(r) for r in grid), default=0), 'height': len(grid),
            'locations': locs, 'modes': sorted({locations[x].get('mode') for x in locs if locations[x].get('mode')}),
            'names_en': sorted({locations[x].get('name_en') for x in locs if locations[x].get('name_en')}),
            'names_de': sorted({locations[x].get('name_de') for x in locs if locations[x].get('name_de')}),
            'metadata': g['metadata'], 'grid': grid}.items() if v not in (None, [])}
    dump(out / 'maps.json', {'_meta': dict(meta, note="maps.csv: grid rows top->bottom, chars = tiles.json codes; x = column, y = row; "
                                                      "tile (x,y) centre in game units = (x*300+150, y*300+150). Team 1 ('1','6') is at the bottom.",
                                           legend=legend, object_codes_inferred=MAP_OBJECT_CODES),
                             'maps': maps_out})

    # ---------------- Brawl Ball focus
    ball_char = index(chars).get('LaserBall', {})
    carry = index(tables['carryables']).get('LaserBall', {})
    bb_maps = {}
    for lname, l in locations.items():
        if l.get('mode') not in BB_MODES or not l.get('map') or l['map'] not in grids:
            continue
        grid = grids[l['map']]['grid']
        e = bb_maps.setdefault(l['map'], {
            'width': len(grid[0]), 'height': len(grid), 'locations': [], 'names_en': [], 'names_de': [], 'modes': [],
            'disabled_everywhere': True,
            'point_symmetric_180': rot180(grid) == grid, 'mirror_symmetric_top_bottom': mirror_tb(grid) == grid,
            'mirror_symmetric_left_right': mirror_lr(grid) == grid,
            'objects': find_codes(grid), 'goals': goal_geometry(grid), 'grid': grid})
        e['locations'].append(lname)
        for k, v in (('names_en', l.get('name_en')), ('names_de', l.get('name_de')), ('modes', l.get('mode'))):
            if v and v not in e[k]:
                e[k].append(v)
        if not l.get('disabled'):
            e['disabled_everywhere'] = False
    dump(out / 'brawl_ball.json', {
        '_meta': dict(meta, note="Brawl Ball maps (modes %s) + ball + mode parameters. Grid: row 0 = top, objects as [x, y]. "
                                 "Team 1 spawns ('1') and respawns ('6', inside its goal pocket) at the bottom and attacks the top "
                                 "goal. The game shows the local team at the bottom; for maps with point_symmetric_180 the grid is "
                                 "identical from both teams' view. Kick: range in tiles, ball projectile speed in units/s."
                                 % ', '.join(BB_MODES)),
        'mode': modes.get('BrawlBall'),
        'ball': {
            'character': {k: ball_char.get(k) for k in ('Name', 'CollisionRadius', 'Scale', 'Hitpoints')},
            'collision_radius_tiles': round((ball_char.get('CollisionRadius') or 0) / TILE, 3),
            'carryable': {k: v for k, v in carry.items() if v is not None and not str(k).endswith('Effect')},
            'kick': skill_summary(skills.get(carry.get('ThrowSkill') or ''), projectiles, area),
            'super_kick': skill_summary(skills.get(carry.get('ThrowSkillUlti') or ''), projectiles, area),
        },
        'legend': legend, 'object_codes_inferred': MAP_OBJECT_CODES,
        'maps': bb_maps})

    # ---------------- UI strings
    de_norm = collections.defaultdict(list)
    for tid, t in texts.items():
        if t['de']:
            de_norm[norm_text(t['de'])].append(tid)
    literals = {}
    for lit in BOT_DE_LITERALS:
        tids = de_norm.get(norm_text(lit), [])
        if not tids and lit == 'Zurück in':
            tids = [t for t in ('TID_RESPAWNING',) if t in texts]
        literals[lit] = {'en': sorted({texts[t]['en'] for t in tids if texts[t]['en']}),
                         'tids': {t: texts[t] for t in tids}}
    groups = collections.OrderedDict()
    for g, rx in UI_TID_GROUPS.items():
        r = re.compile(rx)
        groups[g] = {tid: t for tid, t in texts.items() if r.search(tid)}
    de_to_en = {}
    en_to_de = {}
    for grp in groups.values():
        for t in grp.values():
            if t['de'] and t['en']:
                de_to_en.setdefault(norm_text(t['de']), set()).add(t['en'])
                en_to_de.setdefault(norm_text(t['en']), set()).add(t['de'])
    for v in literals.values():
        for t in v['tids'].values():
            if t['de'] and t['en']:
                de_to_en.setdefault(norm_text(t['de']), set()).add(t['en'])
                en_to_de.setdefault(norm_text(t['en']), set()).add(t['de'])
    names = {'brawlers': {k: {'en': v.get('name_en'), 'de': v.get('name_de')} for k, v in sorted(brawlers.items())},
             'brawl_ball_maps': {m: {'en': e['names_en'], 'de': e['names_de']} for m, e in sorted(bb_maps.items())}}
    dump(out / 'ui_strings.json', {
        '_meta': dict(meta, note='bot_literals: every German literal the bot matches today -> all TIDs with that DE text and their EN text. '
                                 'groups: UI-relevant TIDs by regex. de_to_en / en_to_de: normalised (upper-case, tags/punctuation '
                                 'stripped) lookup over those strings. Full table: texts_de_en.json.'),
        'bot_literals': literals,
        'de_to_en': {k: sorted(v) for k, v in sorted(de_to_en.items())},
        'en_to_de': {k: sorted(v) for k, v in sorted(en_to_de.items())},
        'names': names, 'groups': groups})

    # ---------------- units / globals
    glob = {g['Name']: {k: v for k, v in g.items() if k != 'Name'} for g in tables['globals']}
    dump(out / 'units.json', {
        'tile_units': TILE, 'subtile_units': SUBTILE, 'subtiles_per_tile': 3, 'tick_ms': TICK_MS, 'ticks_per_second': 1000 // TICK_MS,
        'power11_multiplier': POWER11_MUL,
        'conversions': {
            'character Speed (units/s) -> tiles/s': 'Speed / 300',
            'skill CastingRange -> tiles': 'CastingRange / 3',
            'projectile Speed (units/s) -> tiles/s': 'Speed / 300',
            'Radius / CollisionRadius (units) -> tiles': 'value / 300',
            '*Ticks / Cooldown (accessories) -> s': 'value / 20',
            'RechargeTime / ActiveTime / *Ms -> s': 'value / 1000',
            'map tile (x, y) -> unit centre': '(x*300+150, y*300+150)'},
        'evidence': ['brawlers.json speed_units 600/750/800/855 = 2.0/2.5/2.67/2.85 tiles/s and characters.csv Speed are identical',
                     'CastingRange 23/27/30 = Shelly 7.67 / Colt 9 / Piper 10 tiles (= brawlers.json ranges)',
                     "Shelly star power 'Shell Shock' Value 40 shown via ticksAsSeconds = 2.0 s -> 20 ticks/s",
                     'Brawl Ball maps are 21 x 33 tiles; character CollisionRadius 120-145 units = 0.4-0.48 tile'],
        'globals': glob})

    # ---------------- inventory / binary / integrity
    inv = inventory(zf, prefix)
    dump(out / 'inventory.json', inv)
    bmeta = binary_meta(zf, prefix, root)
    bmeta['fingerprint_check'] = verify_fingerprint(root)
    dump(out / 'binary.json', bmeta)

    # ---------------- mechanics: attacks, supers, gadgets, star powers, hypercharges, status effects, movement, rules
    mech = build_mechanics(tables, en, de, brawlers, out, meta)
    rules = build_rules(tables, en, de, out, meta, mech)
    return dict(source=meta['source'], meta=meta, brawlers=brawlers, forms=forms, bb_maps=bb_maps, modes=modes, locations=locations,
                texts=texts, literals=literals, inv=inv, bmeta=bmeta, tables=tables, skills=skills, projectiles=projectiles,
                sprites=[], sprite_index=None, legend=legend, maps_count=len(maps_out), ball=ball_char, carry=carry, en=en, de=de,
                mech=mech, rules=rules)


def finalize(out, r):
    """Outputs that depend on the optional sprites: map_visuals.json, sprites.json, coverage.md."""
    si = r.get('sprite_index')
    themes, bbv = build_map_visuals(r['tables'], out, r['meta'], r['bb_maps'], r['locations'], si)
    r['map_themes'], r['map_visuals_bb'] = themes, bbv
    if si is not None:
        dump(out / 'sprites.json', {
            '_meta': dict(r['meta'], note='Decoded game textures for synthetic training data. category: brawlers_3d (default-skin UV '
                                          'texture of every brawler), ball (Brawl Ball normal + charged UV textures), themes_3d '
                                          '(environment textures of the map themes: walls, bushes, ground), level_tiles (2D map tile '
                                          'sprites per theme from sc/level.sc + atlas sheet), portraits (brawler icons from '
                                          'sc/hero_portraits.sc + atlas sheet), ui (super/gadget/hypercharge buttons, joysticks, gadget '
                                          'icons from sc/ui.sc), projectiles (2D projectile sprites from sc/effects*.sc, frame 0). '
                                          'approximate=true: composed from several bitmaps without the movie-clip transforms.',
                          counts=si.get('counts'), errors=si.get('errors')[:200],
                          render_3d='In battle, brawlers, the ball, most projectiles and all walls/bushes are 3D models (res/sc3d/*.glb). '
                                    'The .glb files use a proprietary FLA2 flatbuffer chunk instead of glTF JSON; they reference their '
                                    'textures by name (e.g. sc3d/bgr_retropolis_tex.sctx), which is how the textures here were found. To '
                                    'render them later: parse the FLA2 vertex/index buffers (vertexDescriptors, positions, uvs, skin '
                                    'weights), write standard glTF 2.0 with these PNGs as baseColor textures, and render top-down with an '
                                    'orthographic camera at the game camera angle (game_mode_variations TP* columns).'),
            'files': si['files']})
    r['coverage_full'] = write_coverage(out, r['mech'], si, r['meta'])


# ----------------------------------------------------------------------------------------------- README
def fmt(v, nd=2):
    if v is None:
        return '-'
    if isinstance(v, float):
        return ('%.' + str(nd) + 'f') % v
    return str(v)


def readme(out, r):
    bj = {}
    if BRAWLERS_JSON.exists():
        bj = json.loads(BRAWLERS_JSON.read_text(encoding='utf-8')).get('brawlers', {})
    b, inv, bm = r['brawlers'], r['inv'], r['bmeta']
    L = []
    w = L.append
    w('# Brawl Stars game data (extracted from the app package)\n')
    w('Generated by `tools/extract_game_data.py` from `%s` (app %s, asset fingerprint %s). Re-run the script after a game '
      'update; everything in this folder is regenerated (data/ is git-ignored).\n'
      % (r['source'], bm['info_plist'].get('CFBundleShortVersionString'),
         bm['fingerprint'].get('asset_version')))
    w('## Units (verified)\n')
    w('| quantity | unit in the tables | conversion |\n|---|---|---|')
    w('| distance | game units | **1 tile = 300 units** |')
    w('| skill range (`CastingRange`) | sub-tiles | 1 tile = 3 sub-tiles (range 27 = 9 tiles) |')
    w('| character speed (`Speed`) | units/s | 750 = 2.5 tiles/s, 800 = 2.67, 855 = 2.85, 600 = 2.0 |')
    w('| projectile speed | units/s | 4000 = 13.3 tiles/s |')
    w('| radius / collision radius | units | brawler body = 120 (0.4 tile) or 145 (tanks) |')
    w('| reload `RechargeTime`, `ActiveTime`, `*Ms` | ms | |')
    w('| `*Ticks`, gadget `Cooldown`, status `DurationTicks` | logic ticks | **20 ticks/s** (50 ms) |')
    w('| hp / damage | power 1 | power 11 = 2x (+10 % per level) |')
    w('\nEvidence: the speeds (`speed_units`) and ranges in `src/brawlers.json` are identical to `characters.csv` Speed and '
      '`skills.csv` CastingRange/3 for 100+ brawlers; a star power with Value 40 ticks is shown in-game as 2.0 s. '
      '`units.json` holds the same table as JSON plus `globals.csv`.\n')

    w('## Files\n')
    files = [
        ('characters.json', 'playable brawlers keyed like src/brawlers.json (lower-case EN name): EN/DE name, internal name, rarity, class, '
                            'speed (units/s + tiles/s), hp (power 1 and 11), collision radius, weapon + super skill summaries with their '
                            'projectiles (speed, radius, lob, pierce, bounce), star power/gadget/hypercharge names. `other_heroes` = '
                            'alternative forms (Meg without mech, Bonnie forms, ...) and event heroes.'),
        ('skills.json', 'every skill: range (sub-tiles and tiles), reload, ammo, damage (power 1/11), bullets per attack, spread (raw), '
                        'attack pattern, dash/charge speed and type, area effect radius, projectiles.'),
        ('projectiles.json', 'every projectile: speed (units/s, tiles/s), radius, lob (`Indirect`) + gravity, constant fly time, '
                             'pierce characters/walls, bouncing, boomerang, homing, damage falloff (start/end %), scale.'),
        ('area_effects.json', 'explosions / ground areas: radius (units), duration, damage, pushback, stun.'),
        ('gadgets.json', 'per internal brawler name: gadget name EN/DE + description, accessory type, cooldown (ticks and seconds), skill.'),
        ('star_powers.json', 'per internal brawler name: star power name EN/DE + description, type and raw values.'),
        ('hypercharges.json', 'per internal brawler name: hypercharge name EN/DE + description, raw values.'),
        ('maps.json', 'all %d map grids (list of strings, row 0 = top) with size, the locations/modes using them, EN/DE names; '
                      'legend in `_meta`.' % r['maps_count']),
        ('brawl_ball.json', 'Brawl Ball: mode parameters, ball (radius, kick/super-kick range and speed), every Brawl Ball map with '
                            'EN/DE names, spawn/respawn coordinates, goal geometry, symmetry flags and grid.'),
        ('locations.json', 'locations.csv: location -> mode, map, EN/DE display name, theme, disabled flag.'),
        ('modes.json', 'game modes: EN/DE name, team size, score to win, respawn time, overtime, carryable, ...'),
        ('tiles.json', 'tile codes (tiles.csv): blocks movement/projectiles, destructible, bush, water, ...; plus the inferred '
                       'meaning of object codes (digits etc.) that are not in tiles.csv.'),
        ('texts_de_en.json', 'all %d localisation strings: TID -> {en, de}.' % len(r['texts'])),
        ('ui_strings.json', 'UI strings for the menu automation: `bot_literals` (each German literal the bot uses -> EN), '
                            '`de_to_en` / `en_to_de` normalised lookups, brawler and Brawl Ball map names, grouped UI TIDs.'),
        ('units.json', 'unit conversions + evidence + raw globals.csv.'),
        ('inventory.json', 'what is inside the app bundle (folders, sizes, file types).'),
        ('binary.json', 'Info.plist version info, executable architecture/size/encryption flag, fingerprint check of the extracted tables.'),
        ('raw/*.json', 'every csv_logic and csv_client table as JSON records (continuation rows -> lists), for anything not curated above.'),
        ('attacks.json', 'NEW. per brawler `main` and `super` attack shape in plain numbers: shape tags (cone, burst, lob, pierce, bounce, '
                         'boomerang, chain, split:N, explodes, grapple_pull, dash, summon, area_around_self, pattern:...), range (tiles), ammo, '
                         'reload (s), bursts x bullets, spread (deg), first-shot delay, damage (power 1/11), max damage per attack, travel '
                         'time, full projectile detail (speed tiles/s, radius, pierce, bounce, boomerang, homing, falloff, size change, chain, '
                         'areas spawned on hit with radius/duration/damage, status effects), dashes (speed, distance, duration), summons '
                         '(hp, dps, range, attack interval), hypercharged variants. Every object keeps its table row in `raw`.'),
        ('supers.json', 'NEW. per brawler Super: name/description (placeholders resolved), charge rule columns (UltiChargeMul, '
                        'UltiChargeUltiMul, ChargeUltiFromDamage, auto charge, Super uses) + estimated hits / full attacks to charge, '
                        'kind, aimed, range, wall breaking, full attack detail (dash, summons with stats, shield, self buffs), '
                        'hypercharged super skill.'),
        ('gadgets_params.json', 'NEW. both gadgets per brawler: type, aimed/instant, cooldown (s, with source column), active duration, '
                                'custom values, status effects (self/enemy/ally), area effects, spawned objects, skill gadgets as full '
                                'attacks, resolved description. uses_per_match is not in the tables (see rules.json).'),
        ('star_powers_params.json', 'NEW. star powers: card type + values, linked traits/status effects/areas decoded, `effect_summary` '
                                    '(which stat, how much), resolved description, decode_level.'),
        ('hypercharges_params.json', 'NEW. hypercharge stat boosts (damage/speed/shield %), charge multiplier, hypercharge card effect, '
                                     'hypercharged super objects.'),
        ('status_effects.json', 'NEW. all %d status effects: duration, tick, damage/heal per tick and per second, slow/speed (%% and '
                                'tiles/s), shield %%, stun/silence/taunt/invisibility flags, category.' % len(r['tables'].get('status_effects_logic', []))),
        ('movement.json', 'NEW. per brawler base speed, dashes/jumps (speed, distance, duration), knock-backs/pulls, crowd control it '
                          'applies (stun/slow duration + strength), self buffs; global speed modifiers (bush gear, pickups, slow tiles).'),
        ('rules.json', 'NEW. global rules with source table/column for every value: units, super charge rule, hypercharge, ammo/reload, '
                       'regen (not in tables), respawn per mode, match length, overtime, showdown gas, power cubes, Brawl Ball ball, '
                       'destructible walls, healing, gadgets, gears, pickups, vision, `not_in_data` list.'),
        ('map_visuals.json', 'NEW. location themes: tileset prefix, map-preview ground colour, 3D model per tile code (walls M/X, crate Y, '
                             'barrel C, bushes F/R, water W, fences ...), mean sprite colour per tile code (with --sprites); every Brawl '
                             'Ball map -> theme(s) -> models/colours.'),
        ('coverage.md', 'NEW. completeness report: one line per playable brawler (main, super, gadgets, star powers, hypercharge, sprite) '
                        'and everything that could not be decoded, with the reason.'),
        ('sprites/ + sprites.json', 'only with `--sprites`: decoded textures. brawlers_3d (default-skin UV texture per brawler), ball '
                                    '(normal + charged), themes_3d (environment textures used by wall/bush/ground models), level_tiles '
                                    '(2D map tiles per theme + atlas), portraits (brawler icons + atlas), ui (super/gadget/hypercharge '
                                    'buttons, joysticks, gadget icons), projectiles (2D projectile sprites). sprites.json describes each file.'),
        ('EXTRACTION_PROGRESS.md', 'working notes of the extraction (status, findings).'),
    ]
    w('| file | content |\n|---|---|')
    for f, d in files:
        w('| `%s` | %s |' % (f, d))

    mech, rules = r.get('mech') or {}, r.get('rules') or {}
    if mech:
        w('\n## Game mechanics (attacks, supers, gadgets, rules)\n')
        w('All numbers are converted to tiles, tiles/s and seconds; the raw table value stays in `raw` / `*_units` / `*_raw`. '
          'Interpretations that the tables cannot prove are listed in `_meta.assumptions` of every new file:\n')
        for k, v in ASSUMPTIONS.items():
            w('* `%s`: %s' % (k, v))
        w('\nKey numbers:\n')
        sc = rules.get('super_charge', {})
        w('* **Super charge**: charge per hit = power-1 damage x `UltiChargeMul` / 100 (super hits: `UltiChargeUltiMul`), full bar = '
          '%d points (assumed). Examples (hits to Super): %s.' % (SUPER_FULL_CHARGE, ', '.join(
              '%s %s' % (k, mech['supers'][k]['charge'].get('hits_to_super_assumed')) for k in ('shelly', 'colt', 'bull', 'brock', 'piper', 'spike', 'el primo')
              if k in mech['supers'] and mech['supers'][k].get('charge', {}).get('hits_to_super_assumed'))))
        hb = next(iter(mech['hcs'].values()), {}).get('stat_boosts', {})
        w('* **Hypercharge**: +%s %% damage, +%s %% speed, +%s %% shield (characters.csv Overcharge*Percent; per brawler in '
          'hypercharges_params.json); duration not in the tables.' % (hb.get('damage_pct'), hb.get('speed_pct'), hb.get('shield_pct')))
        reg = rules.get('health_regen', {})
        w('* **Regeneration**: delay and rate are code constants (not in tables); gear +%s %%; Alli star power regen delay %s s.'
          % ((reg.get('gear_health_regen') or {}).get('value'), (reg.get('alli_star_power_regen_delay_s') or {}).get('value')))
        bb = rules.get('ball_brawl_ball', {})
        w('* **Ball**: radius %s tiles, kick %s tiles, super kick %s tiles, speed %s tiles/s, bounces off walls, kick cooldown %s s, '
          'cannot be kicked over walls, attack while carrying = no. Friction/pickup radius/carrier speed are not in the tables '
          '(rules.json gives the BasketBall CarryablePrecalculated constants as a reference).'
          % tuple((bb.get(k) or {}).get('value') for k in ('ball_collision_radius_tiles', 'kick_range_tiles', 'super_kick_range_tiles',
                                                            'ball_speed_tiles_s', 'kick_cooldown_s')))
        pc = rules.get('power_cubes', {})
        w('* **Power cubes**: +%s %% damage and +%s hp each, box %s hp. **Respawn**: Brawl Ball %s s, Gem Grab %s s, Bounty %s s. '
          '**Spawn protection** %s s.' % ((pc.get('per_cube_damage_pct') or {}).get('value'), (pc.get('per_cube_hp') or {}).get('value'),
                                          (pc.get('box_hp') or {}).get('value'), rules['respawn']['per_mode_s'].get('BrawlBall'),
                                          rules['respawn']['per_mode_s'].get('GemGrab'), rules['respawn']['per_mode_s'].get('Bounty'),
                                          rules['respawn']['spawn_protection'].get('value')))
        w('* **Status effects**: %d entries in status_effects.json (stuns: %d, slows: %d).' % (
            len(r['tables'].get('status_effects_logic', [])), sum(1 for x in r['tables'].get('status_effects_logic', []) if x.get('FullStun')),
            sum(1 for x in r['tables'].get('status_effects_logic', []) if x.get('SpeedReducePercent') or x.get('SpeedReduceAbsolute'))))
        ct = mech.get('coverage_totals', {})
        w('* **Coverage**: %s of %d playable brawlers have main, super, both gadgets, both star powers and hypercharge present '
          'with parameters; numbers fully converted for star power 1/2 %s/%s and hypercharge %s brawlers (the rest keep raw '
          '<VALUEn> values), see coverage.md.' % (r.get('coverage_full'), len(b), ct.get('sp1✓'), ct.get('sp2✓'), ct.get('hc✓')))
        w('\nSimulator / bot usage:\n')
        w('* Hit test: a projectile hits a brawler when the distance between centres < projectile `radius_tiles` + brawler '
          '`collision_radius_tiles` (characters.json). Fan attacks: `projectiles_per_attack` bullets spread over `spread_deg`; '
          'bursts fire every `burst_interval_s` starting after `first_shot_delay_s`.')
        w('* Lobs (`lob: true`) fly over walls; `fly_time_s` for constant-fly-time lobs. Areas spawned on hit (`areas_on_hit`) use the '
          'skill damage (assumption area_damage_override). `breaks_walls` tells whether an attack destroys walls.')
        w('* Damage at power 11 = power-1 value x 2 (`*_power11`). Status effect damage only scales when `scales_with_power` is true.')
        w('* Gadget cooldowns: gadgets_params.json `cooldown_s`; Super charge state: count hits x `per_hit_charge_assumed`.')
    w('\n## How the bot should use this\n')
    w('* **Distances**: measure in tiles on screen, compare with `characters.json[...]["weapon"]["range_tiles"]` (exact, = CastingRange/3). '
      'Projectile travel time to a target at distance d tiles = d / `speed_tiles_s` (lobs: `lob: true`, they fly over walls).')
    w('* **Dodging / leading**: projectile `speed_tiles_s` and `radius_tiles`; brawler `speed_tiles_s` (enemy max displacement per second).')
    w('* **Ball**: kick range %s tiles, super kick %s tiles, ball speed %s tiles/s, ball radius %s tiles (see `brawl_ball.json`).'
      % tuple(fmt(x) for x in ((r['skills'].get('DummySkillForLaserBall') or {}).get('CastingRange', 0) / 3.0,
                                (r['skills'].get('DummyUltiSkillForLaserBall') or {}).get('CastingRange', 0) / 3.0,
                                (r['projectiles'].get('DummyProjectileForLaserBall') or {}).get('Speed', 0) / TILE,
                                (r['ball'].get('CollisionRadius') or 0) / TILE)))
    w('* **Maps**: identify the map from its name (OCR on the loading screen / event slot; `brawl_ball.json` names_de/names_en) and load '
      'the grid: walls (`M`,`X`,`C`,`Y`,`T`,`B`,`N`,`I`,`J`,`E`...) block movement, bushes `F` hide, water `W` blocks walking but not '
      'shots. Use it for path planning and line-of-sight instead of guessing walls from pixels; calibrate the screen->tile '
      'homography with the known 21-tile field width.')
    bbm = r['bb_maps']
    n_ps = sum(1 for e in bbm.values() if e['point_symmetric_180'])
    n_tb = sum(1 for e in bbm.values() if e['mirror_symmetric_top_bottom'] and not e['point_symmetric_180'])
    w('* **Own team at the bottom**: in the grid team 1 (`1` spawn, `6` respawn in its goal pocket) is at the bottom and attacks the '
      'top goal. The game always shows the local team at the bottom. %d of %d Brawl Ball maps (including Flipperträume and '
      'Volltrefferpark) are 180-degree point symmetric (`point_symmetric_180`), so their grid is identical from both teams\' view and '
      'needs no flipping; %d more are top-bottom mirror symmetric. For the rest, the view of the top team is the grid rotated by '
      '180 degrees (or mirrored; the data does not say which) - check against the screen once.' % (n_ps, len(bbm), n_tb))
    w('* **English client support**: use `ui_strings.json` `bot_literals` (DE literal -> EN) or `de_to_en`; full table `texts_de_en.json`.')
    w('* Values are power-1 base stats; at power 11 multiply hp/damage by 2. Star powers, gadgets, gears and hypercharge modify them.\n')

    # comparison
    w('## Check against src/brawlers.json\n')
    w('Range in tiles (game = `CastingRange`/3), speed in tiles/s (game = `Speed`/300), base hp, reload.\n')
    w('| brawler | range game | range brawlers.json | speed game | speed brawlers.json | speed_units game / json | hp game / json base_hp | reload ms game / json s |')
    w('|---|---|---|---|---|---|---|---|')
    pick = ['shelly', 'colt', 'bull', 'brock', 'el primo', 'piper', 'mortis', '8-bit', 'amber', 'fang', 'janet', 'frank', 'alli', 'bonnie']
    for k in pick:
        g = b.get(k)
        j = bj.get(k)
        if not g or not j:
            continue
        wpn = g.get('weapon', {})
        w('| %s | %s | %s | %s | %s | %s / %s | %s / %s | %s / %s |' % (
            g.get('name_en'), fmt(wpn.get('range_tiles')), fmt(j.get('range')), fmt(g.get('speed_tiles_s')), fmt(j.get('speed')),
            fmt(g.get('speed_units_s')), fmt(j.get('speed_units')), fmt(g.get('hitpoints')), fmt(j.get('base_hp')),
            fmt(wpn.get('reload_ms')), fmt(j.get('reload'))))
    diffs = []
    for k, g in sorted(b.items()):
        j = bj.get(k)
        if not j:
            diffs.append('%s: not in brawlers.json' % k)
            continue
        wpn = g.get('weapon', {})
        rt = wpn.get('range_tiles')
        if rt is not None and isinstance(j.get('range'), (int, float)) and abs(rt - j['range']) > 0.051:
            diffs.append('%s: range game %.2f vs json %s' % (k, rt, j['range']))
        if j.get('speed_units') is not None and g.get('speed_units_s') != j.get('speed_units'):
            diffs.append('%s: speed_units game %s vs json %s' % (k, g.get('speed_units_s'), j.get('speed_units')))
        if j.get('base_hp') is not None and g.get('hitpoints') != j.get('base_hp'):
            diffs.append('%s: base hp game %s vs json %s' % (k, g.get('hitpoints'), j.get('base_hp')))
        if j.get('reload') is not None and wpn.get('reload_ms') is not None and abs(wpn['reload_ms'] / 1000.0 - j['reload']) > 0.051:
            diffs.append('%s: reload game %.2f s vs json %s s' % (k, wpn['reload_ms'] / 1000.0, j['reload']))
    missing = sorted(set(bj) - set(b))
    w('\nAll %d playable brawlers compared; differences (range > 0.05 tiles, speed, base hp, reload > 0.05 s):\n' % len(b))
    for d in diffs or ['none']:
        w('* ' + d)
    if missing:
        w('* in brawlers.json but not found as playable in the game data: ' + ', '.join(missing))
    w('\nNotes: brawlers with transformations have the other form in `other_heroes` (e.g. Meg without mech, Bonnie cannon/Bonnie); '
      'brawlers.json values marked `range_list` refer to other attacks (e.g. Fang kick vs. shoe). The game data is authoritative.\n')

    # Brawl Ball maps
    w('## Brawl Ball maps\n')
    w('| map id | EN | DE | modes | size | enabled location |\n|---|---|---|---|---|---|')
    for m, e in sorted(r['bb_maps'].items(), key=lambda kv: (kv[1]['disabled_everywhere'], kv[0])):
        w('| %s | %s | %s | %s | %dx%d | %s |' % (m, ', '.join(e['names_en']), ', '.join(e['names_de']), ', '.join(e['modes']),
                                                   e['width'], e['height'], 'no' if e['disabled_everywhere'] else 'yes'))
    want = []
    for m, e in r['bb_maps'].items():
        if any(n in ('Flipperträume', 'Volltrefferpark') for n in e['names_de']):
            want.append(m)
    lg = r['legend']
    for m in sorted(want):
        e = r['bb_maps'][m]
        w('\n### %s = "%s" / "%s"\n' % (m, ' / '.join(e['names_de']), ' / '.join(e['names_en'])))
        w('%d x %d tiles, point symmetric: %s. Objects (x, y): %s. Goals: top %s, bottom %s.\n' % (
            e['width'], e['height'], e['point_symmetric_180'],
            '; '.join('%s=%s' % (k, v) for k, v in e['objects'].items()), e['goals']['top'], e['goals']['bottom']))
        w('```\n' + ascii_grid(e['grid']) + '\n```')
        used = sorted(set(''.join(e['grid'])))
        w('Legend: ' + ', '.join('`%s` %s' % (c, lg.get(c) or MAP_OBJECT_CODES.get(c, '?')) for c in used) + '\n')

    w('## App bundle inventory\n')
    w('App %s (%s), %d files, %.2f GB uncompressed. `res/` folders:\n' % (
        bm['info_plist'].get('CFBundleIdentifier'), bm['info_plist'].get('CFBundleShortVersionString'), inv['total_files'],
        inv['total_bytes'] / 1e9))
    w('| folder | files | MB | types | content |\n|---|---|---|---|---|')
    for k, v in inv['res'].items():
        w('| %s | %d | %.1f | %s | %s |' % (k, v['files'], v['mb'], ', '.join('%s:%d' % kv for kv in v['extensions'].items()),
                                            v['description']))
    ex = bm['executable']
    w('\nOther top-level content: Frameworks/ (third-party SDK frameworks: Flutter, Firebase, Zendesk, Helpshift, Sentry, ...), '
      '_CodeSignature, *.lproj (InfoPlist.strings), Assets.car, Info.plist.\n')
    w('Executable `%s`: %s, %d bytes, LC_ENCRYPTION_INFO cryptid = %s (%s). Only header metadata was read.\n' % (
        ex['name'], '/'.join(ex['architectures']), ex['bytes'],
        ', '.join(str((s.get('encryption') or {}).get('cryptid')) for s in ex['macho']['slices']),
        'encrypted' if ex['encrypted'] else 'not encrypted / decrypted dump'))
    fc = bm.get('fingerprint_check', {})
    w('Integrity: %d extracted table files checked against `res/fingerprint.json` SHA-1: %d mismatches.\n' % (
        fc.get('checked', 0), len(fc.get('mismatch', []))))

    w('## Data format notes\n')
    w('* In this build the CSV tables are **plain text** (no `Sig:`/`SC` header, no LZMA/LZHAM/zstd), so the standard `csv` module reads them. '
      'Row 0 = column names, row 1 = types (int/string/boolean); a row whose first column is empty continues the previous entry '
      '(array values, e.g. the map grid lines). `raw/` keeps those as lists.')
    w('* Localisation: `localization/texts.csv` (EN) and one CSV per language (`de.csv`, ...): TID,text. `texts_patch.csv` has '
      'overrides for all languages and is applied on top.')
    w('* Map layout encoding: `maps.csv` column `Data`, one string per row (Brawl Ball 21 x 33, showdown 60 x 60), one character per '
      'tile; letters/symbols are `tiles.csv` TileCode, digits are objects placed by the game code (meaning inferred, see `tiles.json`). '
      '`locations.csv` links a location (display name TID) to a game mode and a map.')
    w('* Sprites/textures: `res/sc/*.sc` = SC v5 container (`SC` + version 5/6, flatbuffer export table, zstd payload with KTX 1.1 '
      'textures in ASTC 4x4/6x6/8x8). `res/sc3d/*.sctx` = size-prefixed flatbuffer (`SCTX`) header (MTLPixelFormat 204/208/212 = ASTC '
      '4x4/6x6/8x8, width, height, mips) + mip table + zstd ASTC data. Both decode with `zstandard` + `texture2ddecoder` (`--sprites`). '
      'Single 2D sprites are cut with the SC2 shape tables (export -> movie clip -> shape -> bitmap quad with UV). In battle brawlers, '
      'ball and most projectiles are 3D models: `res/sc3d/*.glb` use a proprietary `FLA2` flatbuffer chunk instead of glTF JSON, so '
      'standard glTF tools cannot load them. Synthetic training data from game assets would need a custom FLA2 -> glTF converter; '
      'screen captures remain the practical source.')
    if r['sprites']:
        cnt = collections.Counter(e['category'] for e in r['sprites'])
        w('* Decoded sprites in `sprites/` (index: sprites.json): ' + ', '.join('%s %d' % kv for kv in sorted(cnt.items())))
    (out / 'README.md').write_text('\n'.join(L) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('ipa', help='path to the .ipa file')
    ap.add_argument('--out', default=str(DEFAULT_OUT), help='output directory (default: data/game in the repo)')
    ap.add_argument('--sprites', action='store_true', help='also decode textures/sprites into sprites/ + sprites.json (needs zstandard, '
                                                           'texture2ddecoder, Pillow)')
    ap.add_argument('--keep-temp', metavar='DIR', help='unpack into this (new or empty) directory and keep it')
    a = ap.parse_args()

    out = Path(a.out).resolve()
    if a.keep_temp:
        tmp = Path(a.keep_temp).resolve()
        tmp.mkdir(parents=True, exist_ok=True)
        if any(tmp.iterdir()):
            raise SystemExit('--keep-temp directory must be empty: %s' % tmp)
    else:
        tmp = Path(tempfile.mkdtemp(prefix='bs_ipa_'))
    try:
        with zipfile.ZipFile(a.ipa) as zf:
            prefix = app_prefix(zf)
            n = extract_members(zf, prefix, tmp, NEEDED_DIRS, NEEDED_FILES)
            print('extracted %d files to %s' % (n, tmp))
            out.mkdir(parents=True, exist_ok=True)
            r = build(tmp, out, zf, prefix, a.sprites)
            if a.sprites:
                _plan, files = sprite_plan(r['tables'], r['brawlers'])
                n = extract_members(zf, prefix, tmp, (), tuple(sorted(files)))
                # second pass: textures referenced by name inside the extracted .glb models
                refs = set()
                for f in files:
                    if f.endswith('.glb'):
                        refs.update('res/sc3d/' + t for t in glb_texture_refs(tmp / f))
                n += extract_members(zf, prefix, tmp, (), tuple(sorted(refs - set(files))))
                print('extracted %d sprite source files' % n)
                r['sprite_index'] = extract_sprites(tmp, out / 'sprites', r['tables'], r['brawlers'], r['en'], zf, prefix)
                r['sprites'] = (r['sprite_index'] or {}).get('files', [])
        finalize(out, r)
        readme(out, r)
        print('wrote %s: %d brawlers, %d other heroes, %d maps (%d Brawl Ball), %d texts, %d sprites, coverage %d/%d'
              % (out, len(r['brawlers']), len(r['forms']), r['maps_count'], len(r['bb_maps']), len(r['texts']), len(r['sprites']),
                 r.get('coverage_full', 0), len(r['brawlers'])))
    finally:
        if not a.keep_temp:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()

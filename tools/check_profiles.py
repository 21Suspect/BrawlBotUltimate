"""Validate src/ability_profiles.json against src/brawlers.json (stdlib only).

Checks that every brawler in brawlers.json has a profile, all enum values are valid, numbers are in sane ranges and the
required fields exist. Prints warnings for suspicious-but-allowed values and a summary (counts per role / super kind /
confidence, over_walls corrections, low-confidence brawlers).

  python3 tools/check_profiles.py              # exit code 0 = ok, 1 = errors
  python3 tools/check_profiles.py --strict     # warnings count as errors
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BRAWLERS = ROOT / 'src' / 'brawlers.json'
PROFILES = ROOT / 'src' / 'ability_profiles.json'

# Canonical vocabulary; the copy inside the profile file must match exactly.
VOCAB = {
    'role': ['tank', 'assassin', 'marksman', 'thrower', 'support', 'controller', 'damage_dealer'],
    'attack_kind': ['projectile', 'spread', 'lob', 'cone', 'melee', 'beam', 'area', 'boomerang', 'other'],
    'attack_aim': ['direct', 'lead', 'lob', 'auto'],
    'super_kind': ['damage_aimed', 'damage_thrown', 'dash_engage', 'dash_escape', 'teleport', 'heal_team', 'heal_self', 'shield',
                   'spawn', 'area_control', 'buff', 'debuff', 'knockback', 'pull', 'mode_switch', 'other'],
    'super_aim': ['aimed', 'thrown', 'self', 'auto'],
    'gadget_aim': ['aimed', 'self', 'auto'],
    'use_when': ['enemy_in_range', 'enemy_close', 'enemy_low_hp', 'multiple_enemies', 'self_low_hp', 'mates_hurt', 'mates_near',
                 'engage', 'escape', 'defend_goal', 'carry_ball', 'clear_bush', 'break_walls', 'always_when_ready'],
    'confidence': ['high', 'medium', 'low'],
}

PROFILE_KEYS = {'name', 'role', 'preferred_distance', 'attack', 'super', 'gadgets', 'brawlball_notes', 'showdown_notes', 'confidence'}
ATTACK_KEYS = {'kind', 'range', 'over_walls', 'pierce', 'projectile_speed', 'aim', 'ammo', 'notes'}
SUPER_KEYS = {'kind', 'aim', 'range', 'use_when', 'avoid_when', 'notes'}
GADGET_KEYS = {'name', 'kind', 'aim', 'use_when', 'confidence'}

# Sane numeric ranges (tiles, tiles/s)
PREF_DIST = (0.5, 12.0)
ATTACK_RANGE = (1.0, 16.0)
PROJ_SPEED = (2.0, 30.0)
AMMO = (1, 6)
SUPER_RANGE = (0.5, 20.0)


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


class Checker:
    def __init__(self):
        self.errors = []
        self.warnings = []

    def err(self, key, msg):
        self.errors.append(f'{key}: {msg}')

    def warn(self, key, msg):
        self.warnings.append(f'{key}: {msg}')

    def keys(self, key, where, obj, expected):
        if not isinstance(obj, dict):
            self.err(key, f'{where} is not an object')
            return False
        for k in sorted(expected - set(obj)):
            self.err(key, f'{where}.{k} missing')
        for k in sorted(set(obj) - expected):
            self.warn(key, f'{where}.{k} is not part of the schema')
        return True

    def enum(self, key, where, value, vocab):
        if value not in VOCAB[vocab]:
            self.err(key, f'{where}={value!r} not in {vocab}')

    def number(self, key, where, value, lo, hi, allow_none=False):
        if value is None and allow_none:
            return
        if not _num(value):
            self.err(key, f'{where}={value!r} is not a number')
        elif not lo <= value <= hi:
            self.err(key, f'{where}={value} outside [{lo}, {hi}]')

    def text(self, key, where, value, required=True):
        if not isinstance(value, str):
            self.err(key, f'{where} is not a string')
        elif required and not value.strip():
            self.err(key, f'{where} is empty')

    def flags(self, key, where, value, required):
        if not isinstance(value, list):
            self.err(key, f'{where} is not a list')
            return []
        if required and not value:
            self.err(key, f'{where} is empty')
        for v in value:
            self.enum(key, where, v, 'use_when')
        if len(set(value)) != len(value):
            self.warn(key, f'{where} has duplicates')
        return value

    # ---- per profile ---------------------------------------------------------------------------------------------------------
    def profile(self, key, p, entry):
        if not self.keys(key, 'profile', p, PROFILE_KEYS):
            return
        if p.get('name') != entry.get('name'):
            self.err(key, f'name {p.get("name")!r} != brawlers.json name {entry.get("name")!r}')
        self.enum(key, 'role', p.get('role'), 'role')
        self.enum(key, 'confidence', p.get('confidence'), 'confidence')
        self.number(key, 'preferred_distance', p.get('preferred_distance'), *PREF_DIST)
        self.text(key, 'brawlball_notes', p.get('brawlball_notes'))
        self.text(key, 'showdown_notes', p.get('showdown_notes'))

        a = p.get('attack')
        if self.keys(key, 'attack', a, ATTACK_KEYS):
            self.enum(key, 'attack.kind', a.get('kind'), 'attack_kind')
            self.enum(key, 'attack.aim', a.get('aim'), 'attack_aim')
            self.number(key, 'attack.range', a.get('range'), *ATTACK_RANGE)
            self.number(key, 'attack.projectile_speed', a.get('projectile_speed'), *PROJ_SPEED, allow_none=True)
            for f in ('over_walls', 'pierce'):
                if not isinstance(a.get(f), bool):
                    self.err(key, f'attack.{f} is not a bool')
            ammo = a.get('ammo')
            if not isinstance(ammo, int) or isinstance(ammo, bool) or not AMMO[0] <= ammo <= AMMO[1]:
                self.err(key, f'attack.ammo={ammo!r} is not an int in [{AMMO[0]}, {AMMO[1]}]')
            self.text(key, 'attack.notes', a.get('notes'), required=False)
            # consistency hints
            if a.get('kind') == 'lob' and a.get('over_walls') is False:
                self.warn(key, 'attack.kind=lob but over_walls=false')
            if a.get('aim') == 'lob' and a.get('kind') not in ('lob', 'area'):
                self.warn(key, f'attack.aim=lob with kind={a.get("kind")}')
            if a.get('kind') == 'melee' and a.get('projectile_speed') is not None:
                self.warn(key, 'melee attack with projectile_speed')
            ref = entry.get('range')
            if _num(ref) and _num(a.get('range')) and abs(a['range'] - ref) > 0.01:
                self.warn(key, f'attack.range {a["range"]} differs from brawlers.json range {ref}')
            pd = p.get('preferred_distance')
            if _num(pd) and _num(a.get('range')) and pd > a['range'] + 1.5:
                self.warn(key, f'preferred_distance {pd} far beyond attack range {a["range"]}')

        s = p.get('super')
        if self.keys(key, 'super', s, SUPER_KEYS):
            self.enum(key, 'super.kind', s.get('kind'), 'super_kind')
            self.enum(key, 'super.aim', s.get('aim'), 'super_aim')
            self.number(key, 'super.range', s.get('range'), *SUPER_RANGE, allow_none=True)
            use = self.flags(key, 'super.use_when', s.get('use_when'), required=True)
            avoid = self.flags(key, 'super.avoid_when', s.get('avoid_when'), required=False)
            both = set(use) & set(avoid)
            if both:
                self.err(key, f'super use_when and avoid_when overlap: {sorted(both)}')
            self.text(key, 'super.notes', s.get('notes'), required=False)
            if s.get('aim') in ('aimed', 'thrown') and s.get('range') is None:
                self.warn(key, f'super.aim={s.get("aim")} but range is null')

        g = p.get('gadgets')
        if not isinstance(g, list):
            self.err(key, 'gadgets is not a list')
        else:
            if len(g) > 3:
                self.warn(key, f'{len(g)} gadgets listed')
            for i, gd in enumerate(g):
                w = f'gadgets[{i}]'
                if not self.keys(key, w, gd, GADGET_KEYS):
                    continue
                self.text(key, f'{w}.name', gd.get('name'))
                self.enum(key, f'{w}.kind', gd.get('kind'), 'super_kind')
                self.enum(key, f'{w}.aim', gd.get('aim'), 'gadget_aim')
                self.enum(key, f'{w}.confidence', gd.get('confidence'), 'confidence')
                self.flags(key, f'{w}.use_when', gd.get('use_when'), required=True)


def _table(title, counter, total):
    print(f'\n{title}:')
    for k, n in sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0]))):
        print(f'  {str(k):<16} {n:4d}  ({100.0 * n / total:4.1f} %)')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--brawlers', type=Path, default=BRAWLERS)
    ap.add_argument('--profiles', type=Path, default=PROFILES)
    ap.add_argument('--strict', action='store_true', help='treat warnings as errors')
    a = ap.parse_args(argv)

    try:
        db = json.loads(a.brawlers.read_text())['brawlers']
    except (OSError, ValueError, KeyError) as exc:
        print(f'ERROR: cannot load {a.brawlers}: {exc}')
        return 1
    try:
        doc = json.loads(a.profiles.read_text())
    except (OSError, ValueError) as exc:
        print(f'ERROR: cannot load {a.profiles}: {exc}')
        return 1

    c = Checker()
    if doc.get('version') != 1:
        c.err('file', f'version={doc.get("version")!r}, expected 1')
    if not isinstance(doc.get('note'), str):
        c.err('file', 'note missing')
    if doc.get('vocab') != VOCAB:
        c.err('file', 'vocab in profile file differs from the canonical vocab in tools/check_profiles.py')
    profiles = doc.get('brawlers')
    if not isinstance(profiles, dict):
        c.err('file', 'brawlers is not an object')
        profiles = {}

    for k in sorted(set(db) - set(profiles)):
        c.err(k, 'no profile for this brawler')
    for k in sorted(set(profiles) - set(db)):
        c.err(k, 'profile for a brawler that is not in brawlers.json')
    for k in sorted(set(db) & set(profiles)):
        c.profile(k, profiles[k], db[k])

    # ---- summary -------------------------------------------------------------------------------------------------------------
    ps = {k: v for k, v in profiles.items() if isinstance(v, dict)}
    n = max(1, len(ps))
    print(f'{len(ps)} profiles for {len(db)} brawlers in brawlers.json')
    _table('Role', Counter(p.get('role') for p in ps.values()), n)
    _table('Attack kind', Counter((p.get('attack') or {}).get('kind') for p in ps.values()), n)
    _table('Super kind', Counter((p.get('super') or {}).get('kind') for p in ps.values()), n)
    _table('Profile confidence', Counter(p.get('confidence') for p in ps.values()), n)
    gads = [g for p in ps.values() for g in (p.get('gadgets') or []) if isinstance(g, dict)]
    _table('Gadget confidence', Counter(g.get('confidence') for g in gads), max(1, len(gads)))
    unknown_g = sorted(k for k, p in ps.items() if any(isinstance(g, dict) and g.get('name') == 'unknown' for g in p.get('gadgets') or []))
    print(f'\nGadgets unknown (placeholder): {len(unknown_g)}')

    fixes = []
    for k, p in sorted(ps.items()):
        ow = (p.get('attack') or {}).get('over_walls')
        if k in db and isinstance(ow, bool) and bool(db[k].get('over_walls')) != ow:
            fixes.append(f'{k} {bool(db[k].get("over_walls"))}->{ow}')
    print(f'over_walls corrected vs brawlers.json ({len(fixes)}): ' + (', '.join(fixes) or '-'))
    over = sorted(k for k, p in ps.items() if (p.get('attack') or {}).get('over_walls') is True)
    print(f'attacks over walls ({len(over)}): ' + ', '.join(over))
    ms = sorted(k for k, p in ps.items() if (p.get('super') or {}).get('kind') == 'mode_switch')
    print(f'mode_switch supers ({len(ms)}): ' + ', '.join(ms))
    low = sorted(k for k, p in ps.items() if p.get('confidence') == 'low')
    print(f'low confidence ({len(low)}): ' + ', '.join(low))

    if c.warnings:
        print(f'\n{len(c.warnings)} warning(s):')
        for w in c.warnings:
            print('  WARN ', w)
    if c.errors:
        print(f'\n{len(c.errors)} error(s):')
        for e in c.errors:
            print('  ERROR', e)
    failed = bool(c.errors) or (a.strict and bool(c.warnings))
    print('\nFAILED' if failed else '\nOK')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())

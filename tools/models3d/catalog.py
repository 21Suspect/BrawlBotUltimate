"""Inventory of brawler 3D assets: brawler -> skins -> geo .glb, animation .glb (+ played frame range), textures.

Sources: data/game/raw/{characters,skins,skin_confs,animations}.json (extracted game tables) + the file list of
res/sc3d; skins whose model is missing from the tables fall back to file-name patterns (<item>_<skin>_geo.glb).

  python -I tools/models3d/catalog.py [--res RES_DIR]            # -> data/game/models/catalog.json
  python -I tools/models3d/catalog.py --convert [--only shelly] [--anims idle,walk,attack]
        # converts geo (+ selected animations, textures) to data/game/models/<brawler>/<skin>/ with fla2.py

The game files are only parsed (never executed).
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data' / 'game' / 'raw'
OUT = ROOT / 'data' / 'game' / 'models'
SPRITES = ROOT / 'data' / 'game' / 'sprites' / 'brawlers_3d'
DEFAULT_RES = Path('/private/tmp/claude-501/-Users-oscargohr-Projects-BrawlBotUltimate/'
                   'ccbb50d3-66c5-4423-9db7-d386b3d11294/scratchpad/ipa/Payload/laser.app/res')
# animation roles used by the renderer -> skin_confs column
ROLES = {'idle': 'IdleAnim', 'walk': 'WalkAnim', 'attack': 'PrimarySkillAnim', 'attack_recoil': 'PrimarySkillRecoilAnim',
         'super': 'SecondarySkillAnim', 'reload': 'ReloadingAnim', 'pushback': 'PushbackAnim', 'win': 'HappyAnim',
         'win_loop': 'HappyLoopAnim', 'lose': 'SadAnim', 'lose_loop': 'SadLoopAnim', 'gadget': 'GadgetActiveAnim'}


def _load(name):
    return json.loads((RAW / f'{name}.json').read_text())


def _base(s):
    return (s or '').split('#')[0].split('/')[-1] or None


def build(res=DEFAULT_RES):
    sc3d = Path(res) / 'sc3d'
    files = {p.name for p in sc3d.iterdir()} if sc3d.is_dir() else set()
    chars = [c for c in _load('characters') if c.get('Type') == 'Hero' and c.get('ItemName') and not c.get('Disabled')]
    skins = _load('skins')
    confs = {c['Name']: c for c in _load('skin_confs')}
    anims = {a['Name']: a for a in _load('animations')}
    sprite_files = {p.name for p in SPRITES.glob('*.png')} if SPRITES.is_dir() else set()

    def anim_entry(name):
        a = anims.get(name)
        if not a:
            return None
        fn = a.get('FileName')
        return {'name': name, 'file': fn, 'exists': fn in files,
                'start': a.get('StartFrame', 0) or 0, 'end': a.get('EndFrame', -1),
                'looping': bool(a.get('Looping'))}

    out, used_geo = {}, set()
    for c in chars:
        item = c['ItemName']
        ent = {'character': c['Name'], 'item': item, 'default_skin': c.get('DefaultSkin'),
               'scale': c.get('Scale', 100), 'collision_radius': c.get('CollisionRadius', 120),
               'health_bar': c.get('HealthBar'), 'health_bar_offset_y': c.get('HealthBarOffsetY'), 'skins': {}}
        for s in skins:
            conf = confs.get(s.get('Conf'))
            if not conf or c['Name'] not in str(conf.get('Character') or '').split(';'):
                continue
            geo = conf.get('Model')
            tex = _base(s.get('DiffuseTexture'))
            sk = {'conf': conf['Name'], 'geo': geo, 'geo_exists': geo in files,
                  'diffuse': tex, 'diffuse_exists': tex in files if tex else False,
                  'specular': _base(s.get('SpecularTexture')),
                  'decoded_texture': None, 'disabled': bool(s.get('Disabled')),
                  'is_default': s['Name'] == c.get('DefaultSkin'), 'anims': {}}
            if tex:
                cand = f'{item}__{Path(tex).stem}.png'
                if cand in sprite_files:
                    sk['decoded_texture'] = str((SPRITES / cand).relative_to(ROOT))
            for role, col in ROLES.items():
                e = anim_entry(conf.get(col))
                if e:
                    sk['anims'][role] = e
            used_geo.add(geo)
            ent['skins'][s['Name']] = sk
        out[item] = ent

    # file-name fallback: geo files of a brawler not referenced by any skin (unreleased / chroma variants)
    for item, ent in out.items():
        rx = re.compile(rf'^{re.escape(item)}_(.+)_geo\.glb$')
        extra = {}
        for fn in sorted(files):
            m = rx.match(fn)
            if m and fn not in used_geo:
                stem = fn[:-len('_geo.glb')]
                tex = f'{stem}_tex.sctx'
                anim_files = {r: f'{stem}_{r}.glb' for r in ('idle', 'walk', 'attack', 'reload', 'win', 'lose')
                              if f'{stem}_{r}.glb' in files}
                extra[stem] = {'geo': fn, 'geo_exists': True, 'diffuse': tex if tex in files else None,
                               'from_filename': True,
                               'anims': {r: {'file': f, 'exists': True, 'start': 1, 'end': -1} for r, f in anim_files.items()}}
        if extra:
            ent['unlisted_geo'] = extra
    n_sk = sum(len(e['skins']) for e in out.values())
    n_ok = sum(1 for e in out.values() for s in e['skins'].values() if s['geo_exists'])
    meta = {'res': str(res), 'brawlers': len(out), 'skins': n_sk, 'skins_with_geo': n_ok,
            'unlisted_geo': sum(len(e.get('unlisted_geo', {})) for e in out.values()),
            'anim_files_referenced': len({a['file'] for e in out.values() for s in e['skins'].values()
                                          for a in s['anims'].values() if a['exists']}),
            'roles': ROLES}
    return {'_meta': meta, 'brawlers': out}


def _safe(s):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', s)


def convert(cat, res=DEFAULT_RES, only=None, roles=('idle', 'walk', 'attack'), limit=None):
    """Convert geo + selected animations (+ diffuse texture as PNG) per skin with fla2.py."""
    sys.path.insert(0, str(ROOT / 'tools'))
    from models3d import fla2
    sc3d = Path(res) / 'sc3d'
    done = errs = 0
    for item, ent in sorted(cat['brawlers'].items()):
        if only and item not in only:
            continue
        for sname, sk in ent['skins'].items():
            if not sk.get('geo_exists'):
                continue
            d = OUT / _safe(item) / _safe(sname)
            d.mkdir(parents=True, exist_ok=True)
            tex = _decode_texture(sc3d, sk.get('diffuse'), d)
            try:
                gl = fla2.convert(sc3d / sk['geo'], d / 'geo.glb', texture=tex.name if tex else None)
                for role in roles:
                    a = sk['anims'].get(role)
                    if not a or not a.get('exists'):
                        continue
                    end = a['end'] if a['end'] is not None and a['end'] >= 0 else 10 ** 6
                    fla2.convert(sc3d / sk['geo'], d / f'{role}.glb', texture=tex.name if tex else None,
                                 anim=sc3d / a['file'], frame_range=(a['start'] or 0, end))
                done += 1
            except Exception as e:  # keep going; record
                errs += 1
                (d / 'error.txt').write_text(repr(e))
            if limit and done >= limit:
                return done, errs
    return done, errs


def _decode_texture(sc3d, name, d):
    if not name or not (sc3d / name).exists():
        return None
    dst = d / (Path(name).stem + '.png')
    if dst.exists():
        return dst
    try:
        import texture2ddecoder
        import zstandard
        from PIL import Image
        sys.path.insert(0, str(ROOT / 'tools'))
        from extract_game_data import decode_sctx
        decode_sctx((sc3d / name).read_bytes(), zstandard, texture2ddecoder, Image).save(dst)
        return dst
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--res', default=str(DEFAULT_RES))
    ap.add_argument('--convert', action='store_true')
    ap.add_argument('--only', help='comma separated item names (e.g. shelly,colt)')
    ap.add_argument('--anims', default='idle,walk,attack')
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    cat = build(a.res)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'catalog.json').write_text(json.dumps(cat, indent=1))
    print(json.dumps(cat['_meta']))
    if a.convert:
        only = set(a.only.split(',')) if a.only else None
        print('converted', convert(cat, a.res, only, tuple(a.anims.split(',')), a.limit))


if __name__ == '__main__':
    main()

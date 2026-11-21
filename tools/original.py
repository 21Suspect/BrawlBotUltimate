"""The ORIGINAL bot (the friend's version, git commit afdf77d = 'BrawlBotUltimate 2.zip') loaded next to the current code, for fair
before/after benchmarks on the same data:

    import original
    o = original.load(['tracker', 'scene', 'motion', 'screens', 'strategy'])
    o['strategy'].Strategy()          # the original decision logic, untouched

The source is taken with `git archive` from the commit (no files of the current tree are touched) into data/orig/<commit>/src. Both
versions use the same bare module names (import scene, tracker ...), so the original modules are imported in isolation: the current ones
are taken out of sys.modules for the import and put back afterwards; the original modules keep references to their own siblings."""
import importlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMMIT = 'afdf77d'
_CACHE = {}


def source(commit=COMMIT):
    dst = ROOT / 'data' / 'orig' / commit
    if not (dst / 'src' / 'strategy.py').exists():
        dst.mkdir(parents=True, exist_ok=True)
        tar = subprocess.run(['git', '-C', str(ROOT), 'archive', commit, 'src'], check=True, capture_output=True).stdout
        subprocess.run(['tar', '-x', '-C', str(dst)], input=tar, check=True)
    return dst / 'src'


def load(names, commit=COMMIT):
    key = (commit, tuple(sorted(names)))
    if key in _CACHE:
        return _CACHE[key]
    src = source(commit)
    own = {p.stem for p in src.glob('*.py')}
    cur_src = ROOT / 'src'
    own |= {p.stem for p in cur_src.glob('*.py')}
    saved = {n: sys.modules.pop(n) for n in list(sys.modules) if n in own}
    path_saved = list(sys.path)
    sys.path[:] = [str(src)] + [p for p in sys.path if Path(p).resolve() != cur_src.resolve()]
    loaded = {}
    try:
        mods = {n: importlib.import_module(n) for n in names}
        loaded = {n: sys.modules[n] for n in list(sys.modules) if n in own}
    finally:
        for n in loaded:
            sys.modules.pop(n, None)
        sys.path[:] = path_saved
        sys.modules.update(saved)
    _CACHE[key] = mods
    return mods

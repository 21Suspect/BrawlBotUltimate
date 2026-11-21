"""Gemeinsame Hilfen für die Tests: src/ in den Suchpfad, kleine Figuren-Bausteine."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

import strategy                                                    # noqa: E402

TW, VY, FY = strategy.TW, strategy.VY, strategy.FY


def fig(x, y, r=.015):
    return dict(x=x, y=y, rx=r, ry=r * .66 * 2)


def at(me, dx_tiles, dy_tiles, r=.015):
    """Figur dx/dy Kacheln (Bodenmaß) vom Spieler entfernt (Kameramodell, wie strategy.tile_vec)."""
    import camera
    x, y = camera.offset(me, dx_tiles, dy_tiles)
    return fig(x, y, r)


def ball_at(me, dx_tiles, dy_tiles):
    b = at(me, dx_tiles, dy_tiles)
    return dict(x=b['x'], y=b['y'], r=.02)


def tracks(me, enemies=(), mates=(), ball=None, hp=1.0):
    return dict(me=me, enemies=list(enemies), mates=list(mates), ball=ball, hp=hp)

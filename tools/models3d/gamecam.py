"""Game camera as a pinhole model, fitted to the measured ground homography in src/camera.json.

World frame used by all renderers here: X = tiles to the right, Y = tiles down the screen (towards the
bottom of the frame), Z = tiles up. Ground plane Z = 0. The homography maps ground points (relative to
the ground point under the screen centre) to pixels of the 1448x664 frame; the fitted camera reproduces
it (sub-pixel) and adds the vertical direction, which a homography alone cannot give.

  python -I gamecam.py      # fit and print camera parameters + reprojection error
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAM_JSON = ROOT / 'src' / 'camera.json'


def load_h(path=CAM_JSON):
    d = json.loads(Path(path).read_text())
    return np.array(d['H'], float), tuple(d['frame'])


def apply_h(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class GameCamera:
    """Pinhole camera; params: f (px), pitch (rad below horizontal), dist (tiles to the look-at point),
    yaw, roll (rad), tx, ty (look-at ground point offset), cx, cy (principal point)."""

    def __init__(self, f, pitch, dist, yaw=0.0, roll=0.0, tx=0.0, ty=0.0, cx=724.0, cy=332.0, size=(1448, 664)):
        self.f, self.pitch, self.dist, self.yaw, self.roll = f, pitch, dist, yaw, roll
        self.tx, self.ty, self.cx, self.cy = tx, ty, cx, cy
        self.size = size
        self._build()

    def _build(self):
        # camera axes in world: looking along +... camera sits at +Y (towards the bottom of the screen), up in Z
        # base rotation: camera looks towards -Y, tilted down by pitch
        th = self.pitch
        fwd = np.array([0.0, -np.cos(th), -np.sin(th)])
        right = np.array([1.0, 0.0, 0.0])
        down = np.array([0.0, np.sin(th), -np.cos(th)])  # image y axis: towards the viewer and down
        R = np.stack([right, down, fwd])  # rows: camera x, y, z axes expressed in world
        R = rot_z(self.roll) @ R @ rot_z(self.yaw).T
        self.R = R
        target = np.array([self.tx, self.ty, 0.0])
        self.C = target - self.dist * R[2]
        self.K = np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])

    # world (N,3) relative to the camera's ground anchor -> pixels (N,2), depth (N,)
    def project(self, P, anchor=(0.0, 0.0)):
        P = np.asarray(P, float).reshape(-1, 3) - [anchor[0], anchor[1], 0.0]
        pc = (P - self.C) @ self.R.T
        z = pc[:, 2]
        uv = pc[:, :2] / z[:, None] * self.f + [self.cx, self.cy]
        return uv, z

    def ground_h(self):
        """3x3 homography ground(x,y) -> pixel implied by the camera."""
        M = self.K @ np.c_[self.R, -self.R @ self.C]
        Hc = M[:, [0, 1, 3]]
        return Hc / Hc[2, 2]

    def unproject_ground(self, uv, anchor=(0.0, 0.0)):
        Hi = np.linalg.inv(self.ground_h())
        return apply_h(Hi, np.asarray(uv, float).reshape(-1, 2)) + anchor

    def gl_matrices(self, near=1.0, far=200.0, anchor=(0.0, 0.0)):
        """OpenGL view and projection matrices (column-vector convention, 4x4 numpy) for this camera."""
        W, H = self.size
        # world -> camera (x right, y down, z forward) -> GL camera (x right, y up, z backward)
        flip = np.diag([1.0, -1.0, -1.0])
        Rv = flip @ self.R
        C = self.C + [anchor[0], anchor[1], 0.0]
        V = np.eye(4)
        V[:3, :3] = Rv
        V[:3, 3] = -Rv @ C
        P = np.zeros((4, 4))
        P[0, 0] = 2 * self.f / W
        P[1, 1] = 2 * self.f / H
        P[0, 2] = 1 - 2 * self.cx / W
        P[1, 2] = 2 * self.cy / H - 1
        P[2, 2] = -(far + near) / (far - near)
        P[2, 3] = -2 * far * near / (far - near)
        P[3, 2] = -1.0
        return V, P

    def params(self):
        return dict(f=self.f, pitch_deg=float(np.degrees(self.pitch)), dist=self.dist, yaw_deg=float(np.degrees(self.yaw)),
                    roll_deg=float(np.degrees(self.roll)), tx=self.tx, ty=self.ty, cx=self.cx, cy=self.cy,
                    height_tiles=float(self.C[2]))

    def px_per_tile(self, y_px):
        """Approximate horizontal pixels per tile at screen row y_px (ground)."""
        g = self.unproject_ground([[self.size[0] / 2, y_px]])[0]
        a, _ = self.project([[g[0] - .5, g[1], 0], [g[0] + .5, g[1], 0]])
        return float(np.linalg.norm(a[1] - a[0]))


def fit(H=None, size=(1448, 664)):
    from scipy.optimize import least_squares
    if H is None:
        H, size = load_h()
    xs, ys = np.meshgrid(np.linspace(-14, 14, 15), np.linspace(-7, 8, 11))
    G = np.c_[xs.ravel(), ys.ravel()]
    T = apply_h(H, G)
    keep = (T[:, 0] > -200) & (T[:, 0] < size[0] + 200) & (T[:, 1] > -100) & (T[:, 1] < size[1] + 100)
    G, T = G[keep], T[keep]

    def res(p):
        cam = GameCamera(*p, size=size)
        uv, z = cam.project(np.c_[G, np.zeros(len(G))])
        return (uv - T).ravel()

    # principal point at the frame centre (the homography maps the ground origin there), camera above the
    # ground looking down (pitch in (0.2, 1.5) rad); fit focal length, pitch, distance, yaw, roll
    cx, cy = size[0] / 2, size[1] / 2

    def full(q):
        return [q[0], q[1], q[2], q[3], q[4], 0.0, 0.0, cx, cy]

    best = None
    for f0 in (600, 1000, 1500, 2500, 4000):
        for th0 in (0.6, 0.9, 1.2):
            q0 = [f0, th0, f0 / 47.0, 0.0, 0.0]
            r = least_squares(lambda q: res(full(q)), q0, x_scale=[100, .1, 1, .01, .01],
                              bounds=([100, 0.2, 1, -0.5, -0.5], [20000, 1.5, 1000, 0.5, 0.5]))
            if best is None or r.cost < best.cost:
                best = r
    # stage 2: also free the principal point and look-at offset (absorbs the small skew of the measured H),
    # starting from the upright solution so the fit cannot flip below the ground
    x1 = np.array(full(best.x))
    lo = [100, 0.2, 1, -0.5, -0.5, -20, -20, 0, -size[1]]
    hi = [20000, 1.5, 1000, 0.5, 0.5, 20, 20, size[0], 2 * size[1]]
    r2 = least_squares(res, x1, x_scale=[100, .1, 1, .01, .01, .1, .1, 10, 10], bounds=(lo, hi))
    best.x = r2.x if r2.cost < best.cost else x1
    cam = GameCamera(*best.x, size=size)
    err = np.abs(res(best.x)).reshape(-1, 2)
    return cam, float(np.sqrt((err ** 2).sum(1)).max())


@lru_cache(maxsize=1)
def default_camera():
    cache = Path(__file__).with_name('gamecam_fit.json')
    try:
        st = CAM_JSON.stat().st_mtime
        d = json.loads(cache.read_text())
        if d.get('src_mtime') == st:
            return GameCamera(**d['p'])
    except Exception:
        pass
    cam, err = fit()
    p = dict(f=cam.f, pitch=cam.pitch, dist=cam.dist, yaw=cam.yaw, roll=cam.roll, tx=cam.tx, ty=cam.ty,
             cx=cam.cx, cy=cam.cy, size=list(cam.size))
    try:
        cache.write_text(json.dumps({'src_mtime': CAM_JSON.stat().st_mtime, 'p': p, 'max_err_px': err}, indent=1))
    except OSError:
        pass
    return cam


if __name__ == '__main__':
    cam, err = fit()
    print(json.dumps(cam.params(), indent=1))
    print('max reprojection error px', round(err, 3))
    for y in (40, 332, 620):
        print('px/tile at y=%d: %.1f' % (y, cam.px_per_tile(y)))
    uv0, _ = cam.project([[0, 0, 0], [0, 0, 1.0]])
    print('1 tile up at screen centre = %.1f px' % (uv0[0, 1] - uv0[1, 1]))

"""Load a standard glTF 2.0 (.glb / .gltf) into numpy: node hierarchy, skins, animations, textures;
pose it at a time t and CPU-skin it. Generic: works for any glTF (e.g. fla2.py output or standin.py figures).
"""
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from .fla2 import quat_to_mat

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}


def _read_gltf(path):
    path = Path(path)
    data = path.read_bytes()
    if data[:4] == b'glTF':
        o, js, binc = 12, None, b''
        while o + 8 <= len(data):
            ln, ty = struct.unpack_from('<I4s', data, o)
            chunk = data[o + 8:o + 8 + ln]
            if ty == b'JSON':
                js = json.loads(chunk)
            elif ty[:3] == b'BIN':
                binc = chunk
            o += 8 + ln
        return js, [binc], path.parent
    js = json.loads(data)
    bufs = [(path.parent / b['uri']).read_bytes() if 'uri' in b else b'' for b in js.get('buffers', [])]
    return js, bufs, path.parent


class Prim:
    __slots__ = ('pos', 'nrm', 'uv', 'joints', 'weights', 'idx', 'tex', 'color', 'alpha_blend', 'double_sided', 'name')

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))


class Model:
    def __init__(self, path, texture_override=None):
        js, bufs, base = _read_gltf(path)
        self.path = str(path)
        self.js = js
        self._bufs = bufs
        nodes = js.get('nodes', [])
        self.names = [n.get('name', f'n{i}') for i, n in enumerate(nodes)]
        self.parent = [None] * len(nodes)
        for i, n in enumerate(nodes):
            for c in n.get('children', []):
                self.parent[c] = i
        self.rest_t = np.array([n.get('translation', [0, 0, 0]) for n in nodes], float).reshape(-1, 3)
        self.rest_r = np.array([n.get('rotation', [0, 0, 0, 1]) for n in nodes], float).reshape(-1, 4)
        self.rest_s = np.array([n.get('scale', [1, 1, 1]) for n in nodes], float).reshape(-1, 3)
        self.rest_m = {i: np.array(n['matrix'], float).reshape(4, 4).T for i, n in enumerate(nodes) if 'matrix' in n}
        self.order = self._topo()
        # textures
        imgs = []
        for im in js.get('images', []):
            try:
                if 'uri' in im:
                    p = Path(im['uri'])
                    p = p if p.is_absolute() else base / p
                    imgs.append(np.asarray(Image.open(p).convert('RGBA')))
                elif 'bufferView' in im:
                    import io
                    imgs.append(np.asarray(Image.open(io.BytesIO(self._view(im['bufferView']))).convert('RGBA')))
                else:
                    imgs.append(None)
            except (OSError, ValueError):
                imgs.append(None)
        if texture_override is not None:
            tex = texture_override if isinstance(texture_override, np.ndarray) else \
                np.asarray(Image.open(texture_override).convert('RGBA'))
        mats = []
        for m in js.get('materials', []):
            pbr = m.get('pbrMetallicRoughness', {})
            ti = pbr.get('baseColorTexture', {}).get('index')
            t = None
            if ti is not None and ti < len(js.get('textures', [])):
                src = js['textures'][ti].get('source')
                t = imgs[src] if src is not None and src < len(imgs) else None
            if texture_override is not None:
                t = tex
            mats.append(dict(tex=t, color=np.array(pbr.get('baseColorFactor', [1, 1, 1, 1]), float),
                             blend=m.get('alphaMode') == 'BLEND', ds=bool(m.get('doubleSided'))))
        # meshes
        self.meshes = []
        for me in js.get('meshes', []):
            prims = []
            for p in me.get('primitives', []):
                if p.get('mode', 4) != 4:
                    continue
                a = p['attributes']
                mat = mats[p['material']] if 'material' in p and p['material'] < len(mats) else \
                    dict(tex=tex if texture_override is not None else None, color=np.ones(4), blend=False, ds=False)
                pos = self.accessor(a['POSITION']).astype(np.float32)
                idx = self.accessor(p['indices']).astype(np.int32).ravel() if 'indices' in p else np.arange(len(pos), dtype=np.int32)
                prims.append(Prim(
                    pos=pos,
                    nrm=self.accessor(a['NORMAL']).astype(np.float32) if 'NORMAL' in a else None,
                    uv=self.accessor(a['TEXCOORD_0']).astype(np.float32) if 'TEXCOORD_0' in a else None,
                    joints=self.accessor(a['JOINTS_0']).astype(np.int32) if 'JOINTS_0' in a else None,
                    weights=self.accessor(a['WEIGHTS_0']).astype(np.float32) if 'WEIGHTS_0' in a else None,
                    idx=idx, tex=mat['tex'], color=mat['color'], alpha_blend=mat['blend'], double_sided=mat['ds'],
                    name=me.get('name')))
            self.meshes.append(prims)
        self.mesh_nodes = [(i, n['mesh'], n.get('skin')) for i, n in enumerate(nodes) if 'mesh' in n]
        self.skins = []
        for s in js.get('skins', []):
            j = s['joints']
            ibm = self.accessor(s['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1) \
                if 'inverseBindMatrices' in s else np.tile(np.eye(4), (len(j), 1, 1))
            self.skins.append((np.array(j), ibm.astype(np.float64)))
        self.animations = {}
        for k, an in enumerate(js.get('animations', [])):
            ch = {}
            dur = 0.0
            for c in an.get('channels', []):
                smp = an['samplers'][c['sampler']]
                tm = self.accessor(smp['input']).astype(np.float64).ravel()
                vals = self.accessor(smp['output']).astype(np.float64)
                vals = vals.reshape(len(tm), -1) if vals.size % max(len(tm), 1) == 0 else vals
                node = c['target'].get('node')
                if node is None:
                    continue
                ch.setdefault(node, {})[c['target']['path']] = (tm, vals, smp.get('interpolation', 'LINEAR'))
                dur = max(dur, float(tm[-1]) if len(tm) else 0.0)
            self.animations[an.get('name') or f'anim{k}'] = dict(channels=ch, duration=dur)

    # ----------------------------------------------------------------------------------------
    def _view(self, i):
        bv = self.js['bufferViews'][i]
        b = self._bufs[bv.get('buffer', 0)]
        o = bv.get('byteOffset', 0)
        return b[o:o + bv['byteLength']]

    def accessor(self, i):
        a = self.js['accessors'][i]
        dt = np.dtype(CT[a['componentType']]).newbyteorder('<')
        nc = NC[a['type']]
        if 'bufferView' not in a:
            return np.zeros((a['count'], nc), dt)
        bv = self.js['bufferViews'][a['bufferView']]
        raw = self._view(a['bufferView'])
        stride = bv.get('byteStride', 0)
        es = dt.itemsize * nc
        off = a.get('byteOffset', 0)
        if stride and stride != es:
            ix = off + np.arange(a['count'])[:, None] * stride + np.arange(es)[None]
            arr = np.frombuffer(raw, np.uint8)[ix].copy().view(dt).reshape(a['count'], nc)
        else:
            arr = np.frombuffer(raw, dt, a['count'] * nc, off).reshape(a['count'], nc)
        if a.get('normalized'):
            arr = arr / float(np.iinfo(dt).max)
        return arr if nc > 1 else arr[:, 0]

    def _topo(self):
        order, seen = [], set()

        def visit(i):
            if i in seen:
                return
            if self.parent[i] is not None:
                visit(self.parent[i])
            seen.add(i)
            order.append(i)

        for i in range(len(self.parent)):
            visit(i)
        return order

    def anim_names(self):
        return list(self.animations)

    def local_matrices(self, anim=None, t=0.0, loop=True, strip_root_motion=None):
        T, R, S = self.rest_t.copy(), self.rest_r.copy(), self.rest_s.copy()
        animated = set()
        if anim is not None and anim in self.animations:
            A = self.animations[anim]
            tt = (t % A['duration']) if (loop and A['duration'] > 0) else min(t, A['duration'])
            for node, paths in A['channels'].items():
                for path, (tm, vals, interp) in paths.items():
                    v = _sample(tm, vals, tt, interp, path == 'rotation')
                    if path == 'translation':
                        T[node] = v[:3]
                    elif path == 'rotation':
                        R[node] = v[:4]
                    elif path == 'scale':
                        S[node] = v[:3]
                    animated.add(node)
        if strip_root_motion:
            for node in strip_root_motion:
                T[node, [0, 2]] = self.rest_t[node, [0, 2]]
        out = []
        for i in range(len(self.names)):
            if i in self.rest_m and i not in animated:
                out.append(self.rest_m[i])
                continue
            m = np.eye(4)
            m[:3, :3] = quat_to_mat(R[i] / max(np.linalg.norm(R[i]), 1e-9)) * S[i][None, :]
            m[:3, 3] = T[i]
            out.append(m)
        return out

    def world_matrices(self, anim=None, t=0.0, **kw):
        L = self.local_matrices(anim, t, **kw)
        W = [None] * len(L)
        for i in self.order:
            p = self.parent[i]
            W[i] = L[i] if p is None else W[p] @ L[i]
        return W

    def posed(self, anim=None, t=0.0, **kw):
        """-> list of (positions (n,3), normals (n,3), prim) in model space for the pose at time t."""
        W = self.world_matrices(anim, t, **kw)
        out = []
        for node, mi, si in self.mesh_nodes:
            for p in self.meshes[mi]:
                if si is not None and p.joints is not None and p.weights is not None and si < len(self.skins):
                    joints, ibm = self.skins[si]
                    J = np.stack([W[j] for j in joints]) @ ibm  # (nj,4,4)
                    jj = np.clip(p.joints, 0, len(joints) - 1)
                    M = (J[jj] * p.weights[..., None, None]).sum(1)  # (n,4,4)
                    pos = np.einsum('nij,nj->ni', M[:, :3, :3], p.pos) + M[:, :3, 3]
                    nrm = np.einsum('nij,nj->ni', M[:, :3, :3], p.nrm) if p.nrm is not None else None
                else:
                    M = W[node]
                    pos = p.pos @ M[:3, :3].T + M[:3, 3]
                    nrm = p.nrm @ M[:3, :3].T if p.nrm is not None else None
                if nrm is not None:
                    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
                out.append((pos.astype(np.float32), None if nrm is None else nrm.astype(np.float32), p))
        return out

    def bounds(self, anim=None, t=0.0):
        P = np.concatenate([p for p, _, _ in self.posed(anim, t)]) if self.mesh_nodes else np.zeros((1, 3))
        return P.min(0), P.max(0)


def _sample(tm, vals, t, interp, is_quat):
    n = len(tm)
    if n == 0:
        return np.zeros(vals.shape[1] if vals.ndim > 1 else 1)
    cubic = interp == 'CUBICSPLINE'
    if cubic:  # (in-tangent, value, out-tangent) triplets: use the values only
        vals = vals.reshape(n, 3, -1)[:, 1]
    if t <= tm[0] or n == 1:
        return vals[0]
    if t >= tm[-1]:
        return vals[-1]
    k = int(np.searchsorted(tm, t) - 1)
    k = max(0, min(n - 2, k))
    if interp == 'STEP':
        return vals[k]
    a = (t - tm[k]) / max(tm[k + 1] - tm[k], 1e-9)
    v0, v1 = vals[k], vals[k + 1]
    if is_quat and np.dot(v0, v1) < 0:
        v1 = -v1
    v = v0 * (1 - a) + v1 * a
    if is_quat:
        v = v / max(np.linalg.norm(v), 1e-9)
    return v

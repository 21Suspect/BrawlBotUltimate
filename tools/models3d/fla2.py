"""FLA2 glb (Supercell sc3d) -> standard glTF 2.0.

The game's .glb files use the normal glTF binary container (magic 'glTF', version 2, chunks), but the
first chunk is 'FLA2' instead of 'JSON': the glTF scene description serialized as a FlatBuffer.

Layout (worked out from the files alone, see PROGRESS.md):
  * The FlatBuffer schema is the glTF 2.0 JSON schema with every object's properties numbered in
    alphabetical order (root: 0 accessors, 1 animations, 2 asset, 3 bufferViews, 4 buffers, 5 cameras,
    6 extensions, 7 extensionsRequired, 8 extensionsUsed, 9 extras, 10 images, 11 materials, 12 meshes,
    13 nodes, 14 samplers, 15 scene, 16 scenes, 17 skins, 18 textures; accessor: 0 bufferView,
    1 byteOffset, 2 componentType(u16), 3 count, ..., 11 type(u8 enum SCALAR..MAT4) ...).
  * `extensions` / `extras` fields are FlexBuffers blobs (schemaless JSON). Everything Supercell
    specific lives in extension 'SC_odin_format':
      root:   materials (shader 'uber', textures by path), meshDataInfos (interleaved vertex streams:
              attribute name, Metal-style vertex format code, offset, stride), animation (packed)
      mesh:   bounds, skinnedSubMeshMask, inversePretransform
      prim:   meshDataInfoIndex  (glTF `attributes` is unused; only `indices` + `material`)
      node:   parent             (glTF `children` is unused; hierarchy is parent links)
  * Bone weights (a_boneweights, format 36 = one uint32): weights sorted descending; w1, w2, w3 are
    11/11/10-bit fields (bits 31-21, 20-10, 9-0) with a common step of 0.5/2047, w0 = 1 - w1 - w2 - w3.
  * Packed animation: per animated node 8 floats (base translation xyz, base scale xyz, translation
    step, scale step), 4 int16 (base rotation quaternion xyzw, snorm16) and an int16 data run.
    Node flags: 2 rotation (4 comps, snorm16 absolute quaternion), 4 translation (3 comps,
    base + q * tstep), 8 scale (1 comp, uniform unless 16), 16 scale y/z (2 comps); base + q * sstep.
    Data run per node: n0, n0 keys, then repeated (-skip, n, n keys); skipped frames are interpolated
    (trailing skips hold the last key). Frame 0 is the reference pose; the animations table gives the
    played range (e.g. walk StartFrame 1 .. EndFrame 30).

Usage (python -I):
  fla2.py convert IN.glb OUT.glb [--texture tex.png] [--anim ANIM.glb]    # standard .glb
  fla2.py dump IN.glb                                                     # decoded scene as JSON
  fla2.py info IN.glb                                                     # counts / bounds
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

try:
    import flatbuffers.flexbuffers as _flex
except ImportError:  # pragma: no cover
    _flex = None

# ----------------------------------------------------------------------------------------------
# FlatBuffer schema: glTF objects, properties in alphabetical order. Types:
#   'u8','u16','u32','i32','f32','bool' scalars; 'str'; '[str]'; '[f32]'; '[u32]'; 'flex'
#   ('T', Name) table; ('[T]', Name) vector of tables
EXT = ('extensions', 'flex')
EXTRAS = ('extras', 'flex')
SCHEMA = {
    'Root': [('accessors', ('[T]', 'Accessor')), ('animations', ('[T]', 'Animation')), ('asset', ('T', 'Asset')),
             ('bufferViews', ('[T]', 'BufferView')), ('buffers', ('[T]', 'Buffer')), ('cameras', ('[T]', 'Camera')),
             EXT, ('extensionsRequired', '[str]'), ('extensionsUsed', '[str]'), EXTRAS,
             ('images', ('[T]', 'Image')), ('materials', ('[T]', 'Material')), ('meshes', ('[T]', 'Mesh')),
             ('nodes', ('[T]', 'Node')), ('samplers', ('[T]', 'Sampler')), ('scene', 'u32'),
             ('scenes', ('[T]', 'Scene')), ('skins', ('[T]', 'Skin')), ('textures', ('[T]', 'Texture'))],
    'Accessor': [('bufferView', 'u32'), ('byteOffset', 'u32'), ('componentType', 'u16'), ('count', 'u32'), EXT, EXTRAS,
                 ('max', '[f32]'), ('min', '[f32]'), ('name', 'str'), ('normalized', 'bool'), ('sparse', 'flex'),
                 ('type', 'u8')],
    'Animation': [('channels', ('[T]', 'AnimationChannel')), EXT, EXTRAS, ('name', 'str'),
                  ('samplers', ('[T]', 'AnimationSampler'))],
    'AnimationChannel': [EXT, EXTRAS, ('sampler', 'u32'), ('target', ('T', 'AnimationTarget'))],
    'AnimationTarget': [EXT, EXTRAS, ('node', 'u32'), ('path', 'u8')],
    'AnimationSampler': [EXT, EXTRAS, ('input', 'u32'), ('interpolation', 'u8'), ('output', 'u32')],
    'Asset': [('copyright', 'str'), EXT, EXTRAS, ('generator', 'str'), ('minVersion', 'str'), ('version', 'str')],
    'Buffer': [('byteLength', 'u32'), EXT, EXTRAS, ('name', 'str'), ('uri', 'str')],
    'BufferView': [('buffer', 'u32'), ('byteLength', 'u32'), ('byteOffset', 'u32'), ('byteStride', 'u32'), EXT, EXTRAS,
                   ('name', 'str'), ('target', 'u32')],
    'Camera': [EXT, EXTRAS, ('name', 'str'), ('orthographic', 'flex'), ('perspective', ('T', 'Perspective')),
               ('type', 'u8')],
    'Perspective': [('aspectRatio', 'f32'), EXT, EXTRAS, ('yfov', 'f32'), ('zfar', 'f32'), ('znear', 'f32')],
    'Image': [('bufferView', 'u32'), EXT, EXTRAS, ('mimeType', 'str'), ('name', 'str'), ('uri', 'str')],
    'Material': [('alphaCutoff', 'f32'), ('alphaMode', 'u8'), ('doubleSided', 'bool'), ('emissiveFactor', '[f32]'),
                 ('emissiveTexture', 'flex'), EXT, EXTRAS, ('name', 'str'), ('normalTexture', 'flex'),
                 ('occlusionTexture', 'flex'), ('pbrMetallicRoughness', 'flex')],
    'Mesh': [EXT, EXTRAS, ('name', 'str'), ('primitives', ('[T]', 'Primitive')), ('weights', '[f32]')],
    'Primitive': [('attributes', 'flex'), EXT, EXTRAS, ('indices', 'u32'), ('material', 'u32'), ('mode', 'u8'),
                  ('targets', 'flex')],
    'Node': [('camera', 'u32'), ('children', '[u32]'), EXT, EXTRAS, ('matrix', '[f32]'), ('mesh', 'u32'),
             ('name', 'str'), ('rotation', '[f32]'), ('scale', '[f32]'), ('skin', 'u32'), ('translation', '[f32]'),
             ('weights', '[f32]')],
    'Sampler': [EXT, EXTRAS, ('magFilter', 'u16'), ('minFilter', 'u16'), ('name', 'str'), ('wrapS', 'u16'),
                ('wrapT', 'u16')],
    'Scene': [EXT, EXTRAS, ('name', 'str'), ('nodes', '[u32]')],
    'Skin': [EXT, EXTRAS, ('inverseBindMatrices', 'u32'), ('joints', '[u32]'), ('name', 'str'), ('skeleton', 'u32')],
    'Texture': [EXT, EXTRAS, ('name', 'str'), ('sampler', 'u32'), ('source', 'u32')],
}
ACCESSOR_TYPES = ['SCALAR', 'VEC2', 'VEC3', 'VEC4', 'MAT2', 'MAT3', 'MAT4']
NCOMP = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}
CTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}


class FlaError(ValueError):
    pass


class _FB:
    """Minimal bounds-checked FlatBuffer reader."""

    def __init__(self, buf):
        self.b = memoryview(buf)
        self.n = len(buf)

    def _chk(self, o, size):
        if o < 0 or o + size > self.n:
            raise FlaError(f'out of bounds read at {o}+{size} (len {self.n})')

    def u8(self, o):
        self._chk(o, 1); return self.b[o]

    def u16(self, o):
        self._chk(o, 2); return struct.unpack_from('<H', self.b, o)[0]

    def u32(self, o):
        self._chk(o, 4); return struct.unpack_from('<I', self.b, o)[0]

    def i32(self, o):
        self._chk(o, 4); return struct.unpack_from('<i', self.b, o)[0]

    def f32(self, o):
        self._chk(o, 4); return struct.unpack_from('<f', self.b, o)[0]

    def fields(self, t):
        vt = t - self.i32(t)
        vs = self.u16(vt)
        out = {}
        for k in range((vs - 4) // 2):
            o = self.u16(vt + 4 + 2 * k)
            if o:
                out[k] = t + o
        return out

    def deref(self, p):
        return p + self.u32(p)

    def vec(self, p):
        v = self.deref(p)
        n = self.u32(v)
        self._chk(v + 4, n)
        return v + 4, n

    def string(self, p):
        st, n = self.vec(p)
        return bytes(self.b[st:st + n]).decode('utf-8', 'replace')

    def raw(self, p):
        st, n = self.vec(p)
        return bytes(self.b[st:st + n])


def _read_table(fb, t, name, depth=0):
    if depth > 8:
        raise FlaError('nesting too deep')
    props = SCHEMA[name]
    fl = fb.fields(t)
    out = {}
    for k, p in fl.items():
        if k >= len(props):
            out[f'_unknown{k}'] = None
            continue
        key, ty = props[k]
        if ty == 'u8':
            v = fb.u8(p)
        elif ty == 'bool':
            v = bool(fb.u8(p))
        elif ty == 'u16':
            v = fb.u16(p)
        elif ty == 'u32':
            v = fb.u32(p)
        elif ty == 'i32':
            v = fb.i32(p)
        elif ty == 'f32':
            v = fb.f32(p)
        elif ty == 'str':
            v = fb.string(p)
        elif ty == '[str]':
            st, n = fb.vec(p)
            v = [fb.string(st + 4 * i) for i in range(n)]
        elif ty == '[f32]':
            st, n = fb.vec(p)
            fb._chk(st, 4 * n)
            v = list(struct.unpack_from('<%df' % n, fb.b, st))
        elif ty == '[u32]':
            st, n = fb.vec(p)
            fb._chk(st, 4 * n)
            v = list(struct.unpack_from('<%dI' % n, fb.b, st))
        elif ty == 'flex':
            v = _flex_load(fb.raw(p))
        elif ty[0] == 'T':
            v = _read_table(fb, fb.deref(p), ty[1], depth + 1)
        elif ty[0] == '[T]':
            st, n = fb.vec(p)
            v = [_read_table(fb, fb.deref(st + 4 * i), ty[1], depth + 1) for i in range(n)]
        else:  # pragma: no cover
            raise FlaError(ty)
        out[key] = v
    return out


def _flex_load(raw):
    if not raw:
        return None
    if _flex is None:
        raise FlaError('flatbuffers package (flexbuffers) needed: pip install flatbuffers')
    return _flex.Loads(raw)


# ----------------------------------------------------------------------------------------------
def read_container(data):
    if len(data) < 20 or data[:4] != b'glTF':
        raise FlaError('not a glb')
    ver, total = struct.unpack_from('<II', data, 4)
    o, chunks = 12, []
    while o + 8 <= min(len(data), total):
        ln, = struct.unpack_from('<I', data, o)
        ty = bytes(data[o + 4:o + 8])
        if o + 8 + ln > len(data):
            raise FlaError('truncated chunk')
        chunks.append((ty, data[o + 8:o + 8 + ln]))
        o += 8 + ln + (-ln % 4 if ty == b'JSON' else 0)
    return ver, chunks


class Fla2:
    """A parsed FLA2 file: `.doc` (glTF-JSON-like dict, extensions decoded) and `.bin` (BIN chunk)."""

    def __init__(self, path_or_bytes):
        data = Path(path_or_bytes).read_bytes() if isinstance(path_or_bytes, (str, Path)) else path_or_bytes
        self.path = str(path_or_bytes) if isinstance(path_or_bytes, (str, Path)) else None
        ver, chunks = read_container(data)
        kinds = [c[0] for c in chunks]
        if not chunks or chunks[0][0] != b'FLA2':
            raise FlaError(f'first chunk is {kinds[:1]}, not FLA2')
        fb = _FB(chunks[0][1])
        self.doc = _read_table(fb, fb.u32(0), 'Root')
        self.bin = bytes(chunks[1][1]) if len(chunks) > 1 and chunks[1][0][:3] == b'BIN' else b''
        self.odin = ((self.doc.get('extensions') or {}).get('SC_odin_format')) or {}

    # -- raw data access -------------------------------------------------------------------
    def view_bytes(self, bv_index):
        bv = self.doc['bufferViews'][bv_index]
        o = bv.get('byteOffset', 0)
        n = bv.get('byteLength', len(self.bin) - o)
        if o + n > len(self.bin):
            raise FlaError('bufferView exceeds BIN')
        return self.bin[o:o + n], bv.get('byteStride', 0)

    def accessor(self, i):
        a = self.doc['accessors'][i]
        ty = ACCESSOR_TYPES[a.get('type', 0)]
        nc = NCOMP[ty]
        dt = np.dtype(CTYPE[a.get('componentType', 5126)]).newbyteorder('<')
        raw, stride = self.view_bytes(a.get('bufferView', 0))
        off, cnt = a.get('byteOffset', 0), a.get('count', 0)
        es = dt.itemsize * nc
        if stride and stride != es:
            idx = off + np.arange(cnt)[:, None] * stride + np.arange(es)[None]
            arr = np.frombuffer(raw, np.uint8)[idx].copy().view(dt).reshape(cnt, nc)
        else:
            if off + cnt * es > len(raw):
                raise FlaError('accessor exceeds bufferView')
            arr = np.frombuffer(raw, dt, cnt * nc, off).reshape(cnt, nc)
        if a.get('normalized'):
            arr = _normalize(arr)
        return arr if nc > 1 else arr[:, 0]

    def parents(self):
        out = []
        for n in self.doc.get('nodes', []):
            p = ((n.get('extensions') or {}).get('SC_odin_format') or {}).get('parent')
            out.append(p)
        return out

    def vertex_streams(self, mdi_index):
        """-> dict attribute name -> float/int array (n_vertices, k), decoded."""
        mdi = self.odin['meshDataInfos'][mdi_index]
        bv_i = self.odin.get('bufferView', 0)
        raw, _ = self.view_bytes(bv_i)
        raw = np.frombuffer(raw, np.uint8)
        # region starts inside the view (all vertex streams of all meshDataInfos, index arrays):
        # the next region (or the end of the view) bounds each stream; take the smallest count
        starts = {d['offset'] for m in self.odin['meshDataInfos'] for d in m['vertexDescriptors']}
        starts |= {a.get('byteOffset', 0) for a in self.doc.get('accessors', []) if a.get('bufferView', 0) == bv_i}
        starts = sorted(starts | {len(raw)})
        out, nverts = {}, None
        for vd in mdi['vertexDescriptors']:
            stride, base = vd['stride'], vd['offset']
            end = min([s for s in starts if s > base] or [len(raw)])
            n = (end - base) // stride
            nverts = n if nverts is None else min(nverts, n)
        for vd in mdi['vertexDescriptors']:
            stride, base = vd['stride'], vd['offset']
            block = raw[base:base + nverts * stride].reshape(nverts, stride)
            for at in vd['attributes']:
                out[at['name']] = decode_attr(block, at['offset'], at['format'], at['name'])
        return out, nverts


def _normalize(arr):
    if arr.dtype == np.int8:
        return np.maximum(arr / 127.0, -1).astype(np.float32)
    if arr.dtype == np.uint8:
        return (arr / 255.0).astype(np.float32)
    if arr.dtype == np.int16:
        return np.maximum(arr / 32767.0, -1).astype(np.float32)
    if arr.dtype == np.uint16:
        return (arr / 65535.0).astype(np.float32)
    return arr.astype(np.float32)


# Metal-style vertex formats (MTLVertexFormat numbering): code -> (numpy dtype, components, normalized)
VFMT = {1: ('u1', 2, 0), 2: ('u1', 3, 0), 3: ('u1', 4, 0), 4: ('i1', 2, 0), 5: ('i1', 3, 0), 6: ('i1', 4, 0),
        7: ('u1', 2, 1), 8: ('u1', 3, 1), 9: ('u1', 4, 1), 10: ('i1', 2, 1), 11: ('i1', 3, 1), 12: ('i1', 4, 1),
        13: ('<u2', 2, 0), 14: ('<u2', 3, 0), 15: ('<u2', 4, 0), 16: ('<i2', 2, 0), 17: ('<i2', 3, 0), 18: ('<i2', 4, 0),
        19: ('<u2', 2, 1), 20: ('<u2', 3, 1), 21: ('<u2', 4, 1), 22: ('<i2', 2, 1), 23: ('<i2', 3, 1), 24: ('<i2', 4, 1),
        25: ('<f2', 2, 0), 26: ('<f2', 3, 0), 27: ('<f2', 4, 0), 28: ('<f4', 1, 0), 29: ('<f4', 2, 0), 30: ('<f4', 3, 0),
        31: ('<f4', 4, 0), 32: ('<i4', 1, 0), 33: ('<i4', 2, 0), 34: ('<i4', 3, 0), 35: ('<i4', 4, 0),
        36: ('<u4', 1, 0), 37: ('<u4', 2, 0), 38: ('<u4', 3, 0), 39: ('<u4', 4, 0),
        42: ('u1', 4, 1), 45: ('u1', 1, 0), 46: ('i1', 1, 0), 47: ('u1', 1, 1), 48: ('i1', 1, 1),
        49: ('<u2', 1, 0), 50: ('<i2', 1, 0), 51: ('<u2', 1, 1), 52: ('<i2', 1, 1), 53: ('<f2', 1, 0)}


def decode_attr(block, off, fmt, name=''):
    if fmt not in VFMT:
        raise FlaError(f'unknown vertex format {fmt} for {name}')
    dt, nc, norm = VFMT[fmt]
    dt = np.dtype(dt)
    raw = np.ascontiguousarray(block[:, off:off + dt.itemsize * nc])
    arr = raw.view(dt).reshape(len(block), nc)
    if name == 'a_boneweights' and fmt == 36:
        return unpack_weights(arr[:, 0])
    if fmt == 42:  # BGRA
        arr = arr[:, [2, 1, 0, 3]]
    if norm:
        return _normalize(arr)
    return arr.astype(np.float32) if dt.kind == 'f' else arr


def unpack_weights(v):
    v = v.astype(np.int64)
    step = 0.5 / 2047
    w1 = ((v >> 21) & 2047) * step
    w2 = ((v >> 10) & 2047) * step
    w3 = (v & 1023) * step
    w0 = 1.0 - w1 - w2 - w3
    return np.stack([w0, w1, w2, w3], 1).astype(np.float32)


# ----------------------------------------------------------------------------------------------
# packed animation
def decode_animation(f):
    """-> dict with frameRate, keyframeCount and tracks {node_index: {'rotation': (N,4) xyzw,
    'translation': (N,3), 'scale': (N,3), 'animated': set(paths)}} (all N frames, reference frame 0 included)."""
    an = f.odin.get('animation')
    if not an:
        return None
    pk = an['packed']
    N = int(an['keyframeCount'])
    data = f.accessor(pk['dataAccessor']).astype(np.int32)
    nf = f.accessor(pk['nodeAccessor']).astype(np.float64).reshape(-1, 8)
    nu = f.accessor(pk['uintAccessor']).astype(np.int64)
    nu = np.where(nu > 32767, nu - 65536, nu).reshape(-1, 4) / 32767.0
    tracks, off = {}, 0
    for i, nd in enumerate(pk['nodes']):
        fl, size = nd['flags'], nd['dataSize']
        run = data[off:off + size]
        off += size
        comps = []
        if fl & 2: comps.append(('rotation', 4))
        if fl & 4: comps.append(('translation', 3))
        if fl & 8: comps.append(('scale', 1))
        if fl & 16: comps.append(('scaleyz', 2))
        width = sum(c for _, c in comps)
        keys = _expand_run(run, N, width) if width else np.zeros((N, 0))
        base_t, base_s, tstep, sstep = nf[i, 0:3], nf[i, 3:6], nf[i, 6], nf[i, 7]
        rot = np.tile(nu[i], (N, 1))
        tr = np.tile(base_t, (N, 1))
        sc = np.tile(base_s, (N, 1))
        animated, c0 = set(), 0
        for name, c in comps:
            q = keys[:, c0:c0 + c]
            c0 += c
            if name == 'rotation':
                rot = q / 32767.0
                animated.add('rotation')
            elif name == 'translation':
                tr = base_t + q * tstep
                animated.add('translation')
            elif name == 'scale':
                sc = base_s + np.repeat(q, 3, 1) * sstep
                animated.add('scale')
            elif name == 'scaleyz':
                sc[:, 1:3] = base_s[1:3] + q * sstep
        nrm = np.linalg.norm(rot, axis=1, keepdims=True)
        rot = rot / np.where(nrm > 0, nrm, 1)
        tracks[nd['nodeIndex']] = {'rotation': rot.astype(np.float32), 'translation': tr.astype(np.float32),
                                   'scale': sc.astype(np.float32), 'animated': animated, 'flags': fl}
    if off != len(data):
        raise FlaError(f'animation data not fully consumed ({off} of {len(data)})')
    return {'frameRate': float(an.get('frameRate', 30.0)), 'keyframeCount': N, 'tracks': tracks}


def _expand_run(run, N, width):
    """Key runs: n0, n0*width values, then (-skip, n, n*width values)...; skipped frames interpolated."""
    out = np.full((N, width), np.nan)
    known = np.zeros(N, bool)
    p, fr = 0, 0
    first = True
    while fr < N and p < len(run):
        if first:
            n = int(run[p]); p += 1; first = False
        else:
            s = int(run[p]); p += 1
            if s >= 0:
                raise FlaError(f'bad skip token {s}')
            fr += -s
            if fr >= N or p >= len(run):
                break
            n = int(run[p]); p += 1
        if n < 0 or fr + n > N or p + n * width > len(run):
            raise FlaError('bad key run')
        out[fr:fr + n] = run[p:p + n * width].reshape(n, width)
        known[fr:fr + n] = True
        p += n * width
        fr += n
    if p != len(run):
        raise FlaError(f'key run not consumed ({p}/{len(run)})')
    if not known.any():
        return np.zeros((N, width))
    idx = np.where(known)[0]
    allf = np.arange(N)
    for c in range(width):
        out[:, c] = np.interp(allf, idx, out[idx, c])  # holds ends, interpolates gaps
    return out


# ----------------------------------------------------------------------------------------------
# standard glTF builder
class _Bin:
    def __init__(self):
        self.parts, self.size = [], 0
        self.views, self.accessors = [], []

    def add(self, arr, ctype, atype, target=None, minmax=False, normalized=False):
        arr = np.ascontiguousarray(arr)
        b = arr.tobytes()
        pad = -self.size % 4
        if pad:
            self.parts.append(b'\0' * pad); self.size += pad
        bv = {'buffer': 0, 'byteOffset': self.size, 'byteLength': len(b)}
        if target:
            bv['target'] = target
        self.views.append(bv)
        self.parts.append(b); self.size += len(b)
        acc = {'bufferView': len(self.views) - 1, 'componentType': ctype,
               'count': int(arr.shape[0]), 'type': atype}
        if normalized:
            acc['normalized'] = True
        if minmax:
            a2 = arr.reshape(arr.shape[0], -1)
            acc['min'] = [float(x) for x in a2.min(0)]
            acc['max'] = [float(x) for x in a2.max(0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def blob(self):
        b = b''.join(self.parts)
        return b + b'\0' * (-len(b) % 4)


def _node_matrix(n):
    if 'matrix' in n:
        return np.array(n['matrix'], np.float64).reshape(4, 4).T
    t = np.array(n.get('translation', [0, 0, 0]), np.float64)
    q = np.array(n.get('rotation', [0, 0, 0, 1]), np.float64)
    s = np.array(n.get('scale', [1, 1, 1]), np.float64)
    return trs_matrix(t, q, s)


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def trs_matrix(t, q, s):
    m = np.eye(4)
    m[:3, :3] = quat_to_mat(q) * np.asarray(s)[None, :]
    m[:3, 3] = t
    return m


def world_matrices(nodes, parents, local=None):
    local = local or [_node_matrix(n) for n in nodes]
    out = [None] * len(nodes)

    def get(i, depth=0):
        if out[i] is None:
            p = parents[i]
            if depth > 256:
                raise FlaError('cycle in node hierarchy')
            out[i] = local[i] if p is None else get(p, depth + 1) @ local[i]
        return out[i]

    for i in range(len(nodes)):
        get(i)
    return out


def to_gltf(f, texture=None, anim=None, anim_name=None, frame_range=None, keep_unused_vertices=False):
    """Build a standard glTF (json dict, bin bytes) from a parsed Fla2.

    texture:  optional image path (relative URI written into the glTF) or (bytes, mime) to embed;
              used as baseColorTexture of every material that has no own texture.
    anim:     optional parsed Fla2 animation file; its tracks are mapped onto this file's nodes by name.
    frame_range: (start, end) inclusive frames of the animation to export (default: all).
    """
    d = f.doc
    B = _Bin()
    parents = f.parents()
    nodes_in = d.get('nodes', [])
    gl = {'asset': {'version': '2.0', 'generator': 'BrawlBot models3d/fla2.py'},
          'scene': 0, 'scenes': [{'nodes': [i for i, p in enumerate(parents) if p is None]}],
          'nodes': [], 'buffers': [], 'bufferViews': [], 'accessors': []}
    children = {}
    for i, p in enumerate(parents):
        if p is not None:
            if not (0 <= p < len(nodes_in)):
                raise FlaError('bad parent index')
            children.setdefault(p, []).append(i)
    for i, n in enumerate(nodes_in):
        o = {'name': n.get('name', f'node{i}')}
        for k in ('translation', 'rotation', 'scale', 'matrix', 'mesh', 'skin', 'camera'):
            if k in n:
                o[k] = n[k]
        if 'camera' in o:
            del o['camera']  # cameras are not exported
        if i in children:
            o['children'] = children[i]
        gl['nodes'].append(o)

    # materials
    mats_in = f.odin.get('materials') or []
    images, textures, materials = [], [], []
    tex_index = None
    if texture is not None:
        if isinstance(texture, tuple):
            data, mime = texture
            bv_i = len(B.views)
            B.add(np.frombuffer(data, np.uint8), 5121, 'SCALAR')
            B.accessors.pop()
            images.append({'bufferView': bv_i, 'mimeType': mime})
        else:
            images.append({'uri': str(texture)})
        textures.append({'source': 0, 'sampler': 0})
        tex_index = 0
    for m in mats_in:
        mo = {'name': m.get('name', 'mat'), 'doubleSided': bool(m.get('doubleSided', False)),
              'pbrMetallicRoughness': {'metallicFactor': 0.0, 'roughnessFactor': 1.0},
              'extras': {'sc_shader': m.get('shader'), 'sc_blendMode': m.get('blendMode'),
                         'sc_constants': m.get('constants'), 'sc_variables': m.get('variables')}}
        if m.get('blendMode') not in (None, 4, 0):
            mo['alphaMode'] = 'BLEND'
        if tex_index is not None:
            mo['pbrMetallicRoughness']['baseColorTexture'] = {'index': tex_index}
        materials.append(mo)

    # meshes
    vcache = {}
    meshes = []
    for mi, m in enumerate(d.get('meshes', [])):
        mext = (m.get('extensions') or {}).get('SC_odin_format') or {}
        prims = []
        for pi, pr in enumerate(m.get('primitives', [])):
            pext = (pr.get('extensions') or {}).get('SC_odin_format') or {}
            mdi = pext.get('meshDataInfoIndex', 0)
            if mdi not in vcache:
                vcache[mdi] = f.vertex_streams(mdi)
            streams, nv = vcache[mdi]
            if 'indices' not in pr:
                continue
            idx = f.accessor(pr['indices']).astype(np.int64)
            if idx.size and (idx.max() >= nv or idx.min() < 0):
                raise FlaError('index out of range')
            if keep_unused_vertices:
                used, local_idx = np.arange(nv), idx
            else:
                used, local_idx = np.unique(idx, return_inverse=True)
            po = {'attributes': {}, 'mode': pr.get('mode', 4)}
            if 'a_pos' in streams:
                pos = streams['a_pos'][used, :3].astype(np.float32)
                ipt = mext.get('inversePretransform')
                if ipt and not np.allclose(np.array(ipt, float), [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]):
                    M = np.array(ipt, np.float64)  # 4 columns (x, y, z axes, translation)
                    pos = (pos @ M[:3] + M[3]).astype(np.float32)
                po['attributes']['POSITION'] = B.add(pos, 5126, 'VEC3', 34962, minmax=True)
            if 'a_normal' in streams:
                nrm = streams['a_normal'][used, :3].astype(np.float32)
                ln = np.linalg.norm(nrm, axis=1, keepdims=True)
                nrm = np.where(ln > 1e-6, nrm / np.maximum(ln, 1e-6), [0, 0, 1]).astype(np.float32)
                po['attributes']['NORMAL'] = B.add(nrm, 5126, 'VEC3', 34962)
            for k_in, k_out in (('a_uv0', 'TEXCOORD_0'), ('a_uv1', 'TEXCOORD_1')):
                if k_in in streams:
                    po['attributes'][k_out] = B.add(streams[k_in][used, :2].astype(np.float32), 5126, 'VEC2', 34962)
            if 'a_color' in streams:
                c = streams['a_color'][used].astype(np.float32)
                if c.max() > 1.0:
                    c = c / 255.0
                po['attributes']['COLOR_0'] = B.add(c[:, :4] if c.shape[1] >= 4 else c[:, :3], 5126,
                                                    'VEC4' if c.shape[1] >= 4 else 'VEC3', 34962)
            if 'a_boneindex' in streams and 'a_boneweights' in streams:
                j = streams['a_boneindex'][used, :4].astype(np.uint16)
                w = streams['a_boneweights'][used, :4].astype(np.float32)
                w = np.clip(w, 0, 1)
                w = w / np.maximum(w.sum(1, keepdims=True), 1e-6)
                j = np.where(w > 0, j, 0).astype(np.uint16)
                po['attributes']['JOINTS_0'] = B.add(j, 5123, 'VEC4', 34962)
                po['attributes']['WEIGHTS_0'] = B.add(w, 5126, 'VEC4', 34962)
            if not po['attributes']:
                continue
            nmax = int(local_idx.max()) if local_idx.size else 0
            ict = 5123 if nmax < 65535 else 5125
            po['indices'] = B.add(local_idx.astype(np.uint16 if ict == 5123 else np.uint32), ict, 'SCALAR', 34963)
            if 'material' in pr and pr['material'] < len(materials):
                po['material'] = pr['material']
            prims.append(po)
        mo = {'name': m.get('name') or f'mesh{mi}', 'primitives': prims,
              'extras': {'sc_bounds': mext.get('bounds'), 'sc_skinnedSubMeshMask': mext.get('skinnedSubMeshMask')}}
        meshes.append(mo)

    # drop mesh refs to empty meshes
    for o in gl['nodes']:
        if 'mesh' in o and (o['mesh'] >= len(meshes) or not meshes[o['mesh']]['primitives']):
            o.pop('mesh'); o.pop('skin', None)

    # skins
    skins = []
    for s in d.get('skins', []):
        so = {'joints': s.get('joints', [])}
        if 'inverseBindMatrices' in s:
            ibm = f.accessor(s['inverseBindMatrices']).astype(np.float32).reshape(-1, 16)
            so['inverseBindMatrices'] = B.add(ibm, 5126, 'MAT4')
        if 'skeleton' in s:
            so['skeleton'] = s['skeleton']
        skins.append(so)
    for o in gl['nodes']:
        if 'skin' in o and o['skin'] >= len(skins):
            o.pop('skin')

    # animations
    animations = []
    if anim is not None:
        src = anim if isinstance(anim, dict) else decode_animation(anim)
        src_nodes = anim.doc.get('nodes', []) if not isinstance(anim, dict) else anim.get('_nodes', [])
        name_to_idx = {n.get('name'): i for i, n in enumerate(nodes_in)}
        if src and src['tracks']:
            animations.append(_build_animation(B, src, src_nodes, name_to_idx, frame_range, anim_name))
    own = decode_animation(f) if f.odin.get('animation') else None
    if own and own['tracks']:
        ident = {n.get('name'): i for i, n in enumerate(nodes_in)}
        animations.append(_build_animation(B, own, nodes_in, ident, frame_range, anim_name or 'anim'))

    if meshes: gl['meshes'] = meshes
    if materials: gl['materials'] = materials
    if images:
        gl['images'] = images
        gl['textures'] = textures
        gl['samplers'] = [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}]
    if skins: gl['skins'] = skins
    if animations: gl['animations'] = [a for a in animations if a['channels']]
    if not gl.get('animations'):
        gl.pop('animations', None)
    blob = B.blob()
    gl['buffers'] = [{'byteLength': len(blob)}]
    gl['bufferViews'] = B.views
    gl['accessors'] = B.accessors
    return gl, blob


def _build_animation(B, src, src_nodes, name_to_idx, frame_range, name):
    N = src['keyframeCount']
    a, b = (0, N - 1) if frame_range is None else frame_range
    a = max(0, min(N - 1, a)); b = max(a, min(N - 1, b))
    times = (np.arange(a, b + 1) - a) / src['frameRate']
    t_acc = B.add(times.astype(np.float32), 5126, 'SCALAR', minmax=True)
    out = {'name': name or 'anim', 'channels': [], 'samplers': [],
           'extras': {'frameRate': src['frameRate'], 'frames': [a, b], 'keyframeCount': N}}
    for ni, tr in src['tracks'].items():
        nm = src_nodes[ni].get('name') if ni < len(src_nodes) else None
        if nm not in name_to_idx:
            continue
        tgt = name_to_idx[nm]
        for path, at in (('rotation', 'VEC4'), ('translation', 'VEC3'), ('scale', 'VEC3')):
            vals = tr[path][a:b + 1]
            acc = B.add(vals.astype(np.float32), 5126, at)
            out['samplers'].append({'input': t_acc, 'output': acc, 'interpolation': 'LINEAR'})
            out['channels'].append({'sampler': len(out['samplers']) - 1, 'target': {'node': tgt, 'path': path}})
    # nodes of the animation file without a track: their transform in the animation file's node table is
    # the pose for this animation (e.g. weapon bones re-parented/offset per animation) -> constant channels
    tracked = {src_nodes[ni].get('name') for ni in src['tracks'] if ni < len(src_nodes)}
    t2 = None
    for n in src_nodes:
        nm = n.get('name')
        if nm in tracked or nm not in name_to_idx or not any(k in n for k in ('translation', 'rotation', 'scale')):
            continue
        if t2 is None:
            t2 = B.add(np.array([0.0, max(times[-1], 1e-3)], np.float32), 5126, 'SCALAR', minmax=True)
        tgt = name_to_idx[nm]
        for path, at, dflt in (('rotation', 'VEC4', [0, 0, 0, 1]), ('translation', 'VEC3', [0, 0, 0]),
                               ('scale', 'VEC3', [1, 1, 1])):
            v = np.array([n.get(path, dflt)] * 2, np.float32)
            acc = B.add(v, 5126, at)
            out['samplers'].append({'input': t2, 'output': acc, 'interpolation': 'LINEAR'})
            out['channels'].append({'sampler': len(out['samplers']) - 1, 'target': {'node': tgt, 'path': path}})
    return out


def write_glb(gl, blob, path):
    js = json.dumps(gl, separators=(',', ':')).encode()
    js += b' ' * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, 'wb') as fh:
        fh.write(struct.pack('<4sII', b'glTF', 2, total))
        fh.write(struct.pack('<I4s', len(js), b'JSON')); fh.write(js)
        fh.write(struct.pack('<I4s', len(blob), b'BIN\0')); fh.write(blob)
    return total


def convert(src, dst, texture=None, anim=None, frame_range=None, embed_texture=False):
    f = Fla2(src)
    a = Fla2(anim) if anim else None
    tex = texture
    if texture and embed_texture:
        p = Path(texture)
        tex = (p.read_bytes(), 'image/png' if p.suffix.lower() == '.png' else 'image/jpeg')
    gl, blob = to_gltf(f, texture=tex, anim=a, frame_range=frame_range,
                       anim_name=Path(anim).stem if anim else None)
    write_glb(gl, blob, dst)
    return gl


def info(f):
    d = f.doc
    out = {'nodes': len(d.get('nodes', [])), 'meshes': len(d.get('meshes', [])), 'skins': len(d.get('skins', [])),
           'materials': [m.get('name') for m in f.odin.get('materials') or []],
           'textures': sorted({v for m in f.odin.get('materials') or []
                               for v in (((m.get('variables') or {}).get('textures')) or {}).values()})}
    if f.odin.get('meshDataInfos'):
        nv = nt = 0
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for mdi in range(len(f.odin['meshDataInfos'])):
            s, n = f.vertex_streams(mdi)
            nv += n
            if 'a_pos' in s:
                lo = np.minimum(lo, s['a_pos'].min(0)); hi = np.maximum(hi, s['a_pos'].max(0))
        for m in d.get('meshes', []):
            for p in m.get('primitives', []):
                if 'indices' in p:
                    nt += d['accessors'][p['indices']]['count'] // 3
        out.update(vertices=nv, triangles=nt, bbox=[lo.round(3).tolist(), hi.round(3).tolist()])
    an = f.odin.get('animation')
    if an:
        out['animation'] = {'frameRate': an.get('frameRate'), 'keyframeCount': an.get('keyframeCount'),
                            'nodes': len(an['packed']['nodes'])}
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (bytes, bytearray, memoryview)):
        return f'<{len(o)} bytes>'
    return o


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('convert'); c.add_argument('src'); c.add_argument('dst')
    c.add_argument('--texture'); c.add_argument('--embed', action='store_true'); c.add_argument('--anim')
    c.add_argument('--frames', help='start,end (inclusive)')
    s = sub.add_parser('dump'); s.add_argument('src')
    i = sub.add_parser('info'); i.add_argument('src', nargs='+')
    a = ap.parse_args(argv)
    if a.cmd == 'convert':
        fr = tuple(int(x) for x in a.frames.split(',')) if a.frames else None
        gl = convert(a.src, a.dst, a.texture, a.anim, fr, a.embed)
        print(json.dumps({'meshes': len(gl.get('meshes', [])), 'nodes': len(gl['nodes']),
                          'animations': len(gl.get('animations', [])), 'bytes': Path(a.dst).stat().st_size}))
    elif a.cmd == 'dump':
        print(json.dumps(_jsonable(Fla2(a.src).doc), indent=1))
    else:
        for p in a.src:
            print(Path(p).name, json.dumps(info(Fla2(p))))


if __name__ == '__main__':
    main()

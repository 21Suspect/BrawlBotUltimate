"""Headless OpenGL (moderngl) renderer for posed meshes seen through the game camera.

Draws textured triangle meshes given in world coordinates (tiles; X right, Y down the screen, Z up) with a
simple game-like toon lighting (strong ambient, soft key light from the upper left, rim light) into an
RGBA layer (premultiplied alpha) that is composited onto backgrounds. Super-sampled for clean edges.
"""
import numpy as np

try:
    import moderngl
except ImportError:  # pragma: no cover
    moderngl = None

VS = """
#version 330
uniform mat4 u_vp;
in vec3 in_pos; in vec3 in_nrm; in vec2 in_uv;
out vec3 v_nrm; out vec2 v_uv; out vec3 v_pos;
void main() { v_nrm = in_nrm; v_uv = in_uv; v_pos = in_pos; gl_Position = u_vp * vec4(in_pos, 1.0); }
"""
FS = """
#version 330
uniform sampler2D u_tex;
uniform int u_has_tex;
uniform vec4 u_color;
uniform vec3 u_light;
uniform vec3 u_eye;
uniform float u_ambient, u_key, u_rim, u_alpha, u_flash, u_unlit;
uniform vec3 u_tint; uniform float u_tint_k;
in vec3 v_nrm; in vec2 v_uv; in vec3 v_pos;
out vec4 f_color;
void main() {
    vec4 c = u_color;
    if (u_has_tex == 1) c *= texture(u_tex, v_uv);
    if (c.a < 0.04) discard;
    vec3 n = normalize(v_nrm);
    vec3 v = normalize(u_eye - v_pos);
    if (dot(n, v) < 0.0) n = -n;
    float nl = dot(n, normalize(u_light));
    float key = smoothstep(-0.15, 0.35, nl);
    float rim = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 3.0);
    float sky = 0.5 + 0.5 * n.z;
    vec3 lit = c.rgb * (u_ambient + u_key * key + 0.12 * sky) + u_rim * rim * vec3(1.0, 0.98, 0.9);
    lit = mix(lit, c.rgb, u_unlit);
    lit = mix(lit, u_tint, u_tint_k);
    lit = mix(lit, vec3(1.0), u_flash);
    float a = c.a * u_alpha;
    f_color = vec4(lit * a, a);
}
"""


class GLRenderer:
    def __init__(self, size=(1448, 664), ssaa=2):
        if moderngl is None:
            raise RuntimeError('moderngl not installed')
        self.size = size
        self.ssaa = ssaa
        self.ctx = moderngl.create_standalone_context()
        W, H = size[0] * ssaa, size[1] * ssaa
        self.fbo = self.ctx.framebuffer(color_attachments=[self.ctx.texture((W, H), 4, dtype='f1')],
                                        depth_attachment=self.ctx.depth_texture((W, H)))
        self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
        self._tex = {}
        self.light = np.array([-0.45, 0.55, 0.75])
        self.ambient, self.key, self.rim = 0.62, 0.48, 0.22

    def texture(self, img):
        k = id(img)
        if k not in self._tex:
            a = np.ascontiguousarray(img)  # glTF uv (0,0) = first image row = GL t=0: no flip
            if a.shape[2] == 3:
                a = np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], 2)
            t = self.ctx.texture((a.shape[1], a.shape[0]), 4, a.astype(np.uint8).tobytes())
            t.build_mipmaps()
            t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = True
            self._tex[k] = (t, img)  # keep img alive so id() stays unique
            if len(self._tex) > 256:
                old = next(iter(self._tex))
                self._tex.pop(old)[0].release()
        return self._tex[k][0]

    def render(self, cam, items, anchor=(0.0, 0.0), clear=(0, 0, 0, 0)):
        """items: dicts with pos (n,3) world, nrm (n,3), uv (n,2) or None, idx (m,), tex (HxWx4 uint8) or None,
        color (4,), alpha, tint (rgb 0..1), tint_k, flash, unlit, blend (bool: draw after opaque, no depth write).
        -> RGBA uint8 premultiplied (H, W, 4) at the output size."""
        V, P = cam.gl_matrices(anchor=anchor)
        vp = (P @ V).astype('f4')
        eye = cam.C + [anchor[0], anchor[1], 0.0]
        ctx = self.ctx
        self.fbo.use()
        ctx.viewport = (0, 0, self.size[0] * self.ssaa, self.size[1] * self.ssaa)
        ctx.clear(*clear, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        ctx.disable(moderngl.CULL_FACE)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA, moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        pr = self.prog
        pr['u_vp'].write(vp.T.tobytes())
        pr['u_light'].value = tuple(self.light / np.linalg.norm(self.light))
        pr['u_eye'].value = tuple(float(x) for x in eye)
        opaque = [it for it in items if not it.get('blend')]
        blended = [it for it in items if it.get('blend')]
        # blended items back to front (far = larger camera depth)
        if blended:
            def depth(it):
                c = it['pos'].mean(0)
                return -float(((c - eye) @ cam.R[2]))
            blended.sort(key=depth)
        for it in opaque + blended:
            self._draw(it, it.get('blend', False))
        ctx.depth_mask = True
        raw = self.fbo.color_attachments[0].read()
        img = np.frombuffer(raw, np.uint8).reshape(self.size[1] * self.ssaa, self.size[0] * self.ssaa, 4)[::-1]
        if self.ssaa > 1:
            import cv2
            img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        return img

    def _draw(self, it, blend):
        ctx, pr = self.ctx, self.prog
        pos = np.asarray(it['pos'], 'f4')
        n = len(pos)
        if n == 0:
            return
        nrm = np.asarray(it['nrm'], 'f4') if it.get('nrm') is not None else np.tile(np.array([0, 0, 1], 'f4'), (n, 1))
        uv = np.asarray(it['uv'], 'f4') if it.get('uv') is not None else np.zeros((n, 2), 'f4')
        data = np.concatenate([pos, nrm, uv], 1).astype('f4')
        vbo = ctx.buffer(data.tobytes())
        ibo = ctx.buffer(np.asarray(it['idx'], 'u4').tobytes())
        vao = ctx.vertex_array(pr, [(vbo, '3f 3f 2f', 'in_pos', 'in_nrm', 'in_uv')], ibo)
        tex = it.get('tex')
        if tex is not None:
            self.texture(tex).use(0)
            pr['u_tex'].value = 0
        pr['u_has_tex'].value = 1 if tex is not None else 0
        pr['u_color'].value = tuple(float(x) for x in it.get('color', (1, 1, 1, 1)))
        pr['u_ambient'].value = float(it.get('ambient', self.ambient))
        pr['u_key'].value = float(it.get('key', self.key))
        pr['u_rim'].value = float(it.get('rim', self.rim))
        pr['u_alpha'].value = float(it.get('alpha', 1.0))
        pr['u_flash'].value = float(it.get('flash', 0.0))
        pr['u_unlit'].value = float(it.get('unlit', 0.0))
        pr['u_tint'].value = tuple(float(x) for x in it.get('tint', (1, 1, 1)))
        pr['u_tint_k'].value = float(it.get('tint_k', 0.0))
        ctx.depth_mask = not blend
        vao.render(moderngl.TRIANGLES)
        vao.release(); vbo.release(); ibo.release()


# ---------------------------------------------------------------------------------------------- helpers
def model_to_world(pos, nrm, xy, heading=0.0, scale=1.0, z=0.0):
    """Model space (Y up, faces +Z) -> world (X right, Y down-screen, Z up) at ground point xy.
    heading: radians, 0 = facing the bottom of the screen (+Y), pi/2 = facing right (+X)."""
    P = np.stack([pos[:, 0], pos[:, 2], pos[:, 1]], 1) * scale
    c, s = np.cos(heading), np.sin(heading)
    # rotate so that model forward (+Y after swap) points to (sin h, cos h)
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
    P = P @ R.T + [xy[0], xy[1], z]
    N = None
    if nrm is not None:
        N = np.stack([nrm[:, 0], nrm[:, 2], nrm[:, 1]], 1) @ R.T
    return P.astype('f4'), None if N is None else N.astype('f4')


def composite(bg, layer):
    """bg: uint8 BGR/RGB (H,W,3); layer: premultiplied RGBA uint8 in the same channel order -> new image."""
    a = layer[..., 3:4].astype(np.float32) / 255.0
    out = bg.astype(np.float32) * (1 - a) + layer[..., :3].astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)

"""Learned vision model (YOLO26, CoreML) on the Neural Engine, called from the app's Python 3.14 via PyObjC (no coremltools needed).

  det = Detector()                         # loads models/brawl_det.mlpackage (+ brawl_det.json), compiles once, all compute units (ANE/GPU/CPU)
  boxes = det(img_bgr)                     # -> list of (cls_name, conf, x0, y0, x1, y1) in fractions of the frame
  figs = det.figures(img_bgr)              # -> dict(me, mates, enemies, spawns, balls) in the tracker's figure format

Box convention (tools/make_yolo.py): figure box spans x +- 0.03 and from 0.012 above the health bar centre down to the bottom of the feet
oval -> feet centre y = y1 - ry, health bar centre = y0 + 0.012, oval rx = 0.62 * 0.042 (normal bar), ry from tracker.RY. Ball box = centre +- 1.15 r."""
import ctypes
import json
import time
from pathlib import Path

import cv2
import numpy as np
import objc
import CoreML
import Foundation
import Quartz

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / 'models' / 'brawl_det.mlpackage'
META = ROOT / 'models' / 'brawl_det.json'
CONF = {'me': .35, 'mate': .35, 'enemy': .35, 'ball': .30, 'mate_spawn': .4, 'enemy_spawn': .4}
BOX_TOP = .012
RX, RY = .0291, .043                       # oval half-axes like the classic tracker (fractions of width / height)


class Detector:
    def __init__(self, model=MODEL, meta=META, compute='all'):
        info = json.loads(Path(meta).read_text())
        self.classes = info['classes']
        h, w = info['imgsz'] if isinstance(info['imgsz'], list) else (info['imgsz'], info['imgsz'])
        self.in_w, self.in_h = int(w), int(h)
        url = Foundation.NSURL.fileURLWithPath_(str(model))
        compiled, err = CoreML.MLModel.compileModelAtURL_error_(url, None)
        if compiled is None:
            raise RuntimeError(f'CoreML compile failed: {err}')
        cfg = CoreML.MLModelConfiguration.alloc().init()
        cfg.setComputeUnits_({'all': CoreML.MLComputeUnitsAll, 'ane': CoreML.MLComputeUnitsCPUAndNeuralEngine,
                              'gpu': CoreML.MLComputeUnitsCPUAndGPU, 'cpu': CoreML.MLComputeUnitsCPUOnly}[compute])
        self.model, err = CoreML.MLModel.modelWithContentsOfURL_configuration_error_(compiled, cfg, None)
        if self.model is None:
            raise RuntimeError(f'CoreML load failed: {err}')
        desc = self.model.modelDescription()
        self.in_name = list(desc.inputDescriptionsByName().keys())[0]
        self.out_name = list(desc.outputDescriptionsByName().keys())[0]
        self.ms = 0.0

    def _letterbox(self, img):
        """Like Ultralytics: keep the aspect ratio, pad with grey (114) – stretching instead cost confidence (ball 0.39 -> 0.16)."""
        h, w = img.shape[:2]
        k = min(self.in_w / w, self.in_h / h)
        nw, nh = int(round(w * k)), int(round(h * k))
        px, py = (self.in_w - nw) / 2, (self.in_h - nh) / 2
        canvas = np.full((self.in_h, self.in_w, 3), 114, np.uint8)
        x0, y0 = int(round(px - .1)), int(round(py - .1))
        canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        self._lb = (k, x0, y0, w, h)
        return canvas

    def _pixel_buffer(self, img):
        small = self._letterbox(img)
        bgra = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2BGRA))
        err, pb = Quartz.CVPixelBufferCreate(None, self.in_w, self.in_h, Quartz.kCVPixelFormatType_32BGRA, None, None)
        Quartz.CVPixelBufferLockBaseAddress(pb, 0)
        try:
            base = Quartz.CVPixelBufferGetBaseAddress(pb)
            bpr = Quartz.CVPixelBufferGetBytesPerRow(pb)
            buf = base.as_buffer(bpr * self.in_h)
            dst = np.frombuffer(buf, np.uint8).reshape(self.in_h, bpr)
            dst[:, :self.in_w * 4] = bgra.reshape(self.in_h, self.in_w * 4)
        finally:
            Quartz.CVPixelBufferUnlockBaseAddress(pb, 0)
        return pb

    def raw(self, img):
        """-> np.ndarray (N, 6): x0, y0, x1, y1 (model input pixels), conf, cls."""
        t = time.perf_counter()
        pb = self._pixel_buffer(img)
        feat = CoreML.MLDictionaryFeatureProvider.alloc().initWithDictionary_error_(
            {self.in_name: CoreML.MLFeatureValue.featureValueWithPixelBuffer_(pb)}, None)[0]
        out, err = self.model.predictionFromFeatures_error_(feat, None)
        if out is None:
            raise RuntimeError(f'CoreML predict failed: {err}')
        arr = out.featureValueForName_(self.out_name).multiArrayValue()
        n = int(arr.count())
        dtype = np.float16 if arr.dataType() == CoreML.MLMultiArrayDataTypeFloat16 else np.float32
        ptr = arr.dataPointer()
        data = np.frombuffer(ptr.as_buffer(n * np.dtype(dtype).itemsize), dtype).astype(np.float32).copy()
        shape = [int(s) for s in arr.shape()]
        self.ms = (time.perf_counter() - t) * 1000
        return data.reshape(shape[-2], shape[-1])

    def __call__(self, img, conf=None):
        out = []
        raw = self.raw(img)
        k, ox, oy, w, h = self._lb
        for x0, y0, x1, y1, c, cls in raw:
            name = self.classes[int(cls)] if 0 <= int(cls) < len(self.classes) else str(int(cls))
            if c < (conf if conf is not None else CONF.get(name, .35)):
                continue
            out.append((name, float(c), float((x0 - ox) / k / w), float((y0 - oy) / k / h), float((x1 - ox) / k / w), float((y1 - oy) / k / h)))
        return out

    def figures(self, img, conf=None):
        """Model boxes -> the tracker's figure dicts (x, y = feet centre; rx, ry; bar_x, bar_y; conf) and ball dicts (x, y, r)."""
        h, w = img.shape[:2]
        res = dict(me=None, mates=[], enemies=[], spawns=[], balls=[])
        best_me = None
        for name, c, x0, y0, x1, y1 in self(img, conf):
            if name == 'ball':
                r = (x1 - x0) / 2 / 1.15
                res['balls'].append(dict(x=(x0 + x1) / 2, y=(y0 + y1) / 2, r=r, score=1.0 + c, kind='model', arcs=None, conf=c))
                continue
            cx = (x0 + x1) / 2
            f = dict(x=cx, y=y1 - RY, rx=RX, ry=RY, bar_x=cx, bar_y=y0 + BOX_TOP, conf=c, q=c, num=True, name=True)
            if name == 'me':
                if best_me is None or c > best_me['conf']:
                    best_me = f
            elif name == 'mate':
                res['mates'].append(f)
            elif name == 'enemy':
                res['enemies'].append(f)
            elif name in ('mate_spawn', 'enemy_spawn'):
                f['spawn'] = True
                (res['mates'] if name == 'mate_spawn' else res['enemies']).append(f) if name == 'enemy_spawn' else res['spawns'].append(f)
        res['me'] = best_me
        return res

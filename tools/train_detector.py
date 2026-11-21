"""Train the vision model (YOLO) on the auto-labelled dataset and export it to CoreML for the Neural Engine. Runs in .venv-ml.

  .venv-ml/bin/python tools/train_detector.py                       # train yolo26n, 1024 px, MPS GPU
  .venv-ml/bin/python tools/train_detector.py --model yolo26s.pt --epochs 120
  .venv-ml/bin/python tools/train_detector.py --export runs/detect/brawl/weights/best.pt   # only export

Augmentation note: hue shifts are OFF (hsv_h=0): team identity is a colour (red enemy bars vs blue team bars).
Output: runs/detect/<name>/weights/best.pt and models/brawl_det.mlpackage (+ models/brawl_det.json with classes/size/box convention)."""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'datasets' / 'brawl' / 'data.yaml'
MODELS = ROOT / 'models'


def export(weights, imgsz):
    from ultralytics import YOLO
    m = YOLO(str(weights))
    # research (Nov 2026): YOLO26 is end-to-end (no NMS needed), INT8 weights run well on the Neural Engine; rectangular input matches the
    # 1448x664 landscape frames (-> 1024x480 after scaling, multiple of 32) so no compute is wasted on letterbox padding
    out = m.export(format='coreml', imgsz=[480, imgsz], half=True, nms=False)      # FP16: INT8 cut small-object confidence (ball 0.39 -> 0.16) at no speed gain
    MODELS.mkdir(exist_ok=True)
    dst = MODELS / 'brawl_det.mlpackage'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(out, dst)
    (MODELS / 'brawl_det.json').write_text(json.dumps(dict(classes=list(m.names.values()), imgsz=[480, imgsz], weights=str(weights),
                                                            box='figure: bar_y-0.012 .. feet bottom, x +- 0.03; ball: centre +- 1.15 r'), indent=1))
    print('CoreML model:', dst)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='yolo26n.pt')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--imgsz', type=int, default=1024)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--name', default='brawl')
    ap.add_argument('--export')
    a = ap.parse_args()
    if a.export:
        return export(a.export, a.imgsz)
    from ultralytics import YOLO
    model = YOLO(a.model)
    model.train(data=str(DATA), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device='mps', project=str(ROOT / 'runs' / 'detect'),
                name=a.name, exist_ok=True, hsv_h=0.0, hsv_s=.3, hsv_v=.3, degrees=0.0, fliplr=.5, mosaic=1.0, close_mosaic=10,
                patience=30, workers=4, plots=True, cache='ram')
    best = ROOT / 'runs' / 'detect' / a.name / 'weights' / 'best.pt'
    export(best, a.imgsz)


if __name__ == '__main__':
    main()

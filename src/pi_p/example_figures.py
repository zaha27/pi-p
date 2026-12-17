# Figuri pentru prezentare: CLAHE (original | CLAHE) și fals pozitiv (adevăr | adevăr + fals pozitiv)
# uv run python -m pi_p.example_figures clahe IMG [IMG ...]
# uv run python -m pi_p.example_figures fp WEIGHTS IMG [IMG ...] --slice 640 --rank 0
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from pi_p.enhance import clahe
from pi_p.evaluate import ground_truth
from pi_p.metrics import THRESHOLDS, box_iou, match
from pi_p.predict import sliced_predict

COLOR_GT = (0, 200, 0)  # BGR: verde
COLOR_FP = (0, 0, 255)  # BGR: roșu
LINE_WIDTH = 2
IOU_MIN = 0.5
IOU_INDEX = int(np.argmin(np.abs(THRESHOLDS - IOU_MIN)))  # coloana pragului IoU 0.5


def side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    # Pune două imagini de aceeași mărime una lângă alta.
    return np.hstack([left, right])


def clahe_pair(img: np.ndarray, clip: float, grid: int) -> np.ndarray:
    # Originalul și varianta cu CLAHE (aceeași funcție ca la antrenare), una lângă alta.
    return side_by_side(img, clahe(img, clip, grid))


def false_positives(det: np.ndarray, gt: np.ndarray) -> np.ndarray:
    # Detecțiile (x1 y1 x2 y2 conf cls) fără pereche în adevăr la IoU 0.5, ordonate după scor.
    det = det[det[:, 4].argsort()[::-1]]
    return det[~match(det, gt)[:, IOU_INDEX]]


def false_negatives(det: np.ndarray, gt: np.ndarray) -> np.ndarray:
    # etichetele (cls x1 y1 x2 y2) fără nicio detecție de aceeași clasă la IoU >= 0.5
    if len(det) == 0 or len(gt) == 0:
        return gt
    iou = box_iou(gt[:, 1:], det[:, :4])
    iou[gt[:, 0][:, None] != det[:, 5][None, :]] = 0
    return gt[iou.max(1) < IOU_MIN]


def draw_boxes(img: np.ndarray, boxes: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    # Desenează casetele xyxy (primele 4 coloane) pe o copie a imaginii.
    out = img.copy()
    for x1, y1, x2, y2 in boxes[:, :4].astype(int):
        cv2.rectangle(out, (x1, y1), (x2, y2), color, LINE_WIDTH)
    return out


def false_positive_figure(img: np.ndarray, det: np.ndarray, gt: np.ndarray, rank: int) -> np.ndarray:
    # Adevărul (verde) pe stânga; pe dreapta, același adevăr plus falsul pozitiv numărul `rank` (roșu).
    fps = false_positives(det, gt)
    if rank >= len(fps):
        raise SystemExit(f"Doar {len(fps)} falsuri pozitive în imaginea asta; alege --rank mai mic")
    truth = draw_boxes(img, gt[:, 1:], COLOR_GT)
    return side_by_side(truth, draw_boxes(truth, fps[rank : rank + 1], COLOR_FP))


def false_negative_figure(img: np.ndarray, det: np.ndarray, gt: np.ndarray) -> np.ndarray:
    # stânga: tot adevărul (verde); dreapta: același adevăr, cu obiectele ratate de model în roșu
    truth = draw_boxes(img, gt[:, 1:], COLOR_GT)
    return side_by_side(truth, draw_boxes(truth, false_negatives(det, gt)[:, 1:], COLOR_FP))


def detect(model: YOLO, img: np.ndarray, conf: float, slice_size: int, overlap: float, iou: float) -> np.ndarray:
    # Detecții pe imaginea întreagă sau, dacă slice_size > 0, cu grila fixă.
    if slice_size:
        return sliced_predict(model, img, slice_size, overlap, conf, iou, None).numpy()
    return model.predict(img, conf=conf, verbose=False)[0].boxes.data.cpu().numpy()


def read(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"Imagine ilizibilă: {path}")
    return img


def detection_parser() -> argparse.ArgumentParser:
    # argumentele comune comenzilor care rulează modelul (fp, fn)
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("weights")
    p.add_argument("images", type=Path, nargs="+", help="trebuie să stea în datasets/VisDrone/images/<split>/ ca să se găsească etichetele")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--slice", type=int, default=0, help="0 = imagine întreagă, 640 = grila fixă")
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--iou", type=float, default=0.5)
    return p


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clahe", help="original | CLAHE")
    c.add_argument("images", type=Path, nargs="+")
    c.add_argument("--clip", type=float, default=2.0)
    c.add_argument("--grid", type=int, default=8)
    f = sub.add_parser("fp", parents=[detection_parser()], help="adevăr | adevăr + un fals pozitiv")
    f.add_argument("--rank", type=int, default=0, help="al câtelea fals pozitiv (după scor); încearcă 0, 1, 2...")
    n = sub.add_parser("fn", parents=[detection_parser()], help="adevăr | adevăr cu obiectele ratate în roșu")
    for p in (c, f, n):
        p.add_argument("--out", type=Path, default=None, help="folder de ieșire (implicit runs/figures)")
    args = ap.parse_args()
    model = YOLO(args.weights) if args.cmd in ("fp", "fn") else None
    for path in args.images:
        make(args, path, model)


def make(args, path: Path, model: YOLO | None) -> None:
    # o figură pentru o imagine
    img = read(path)
    if args.cmd == "clahe":
        fig = clahe_pair(img, args.clip, args.grid)
    else:
        det = detect(model, img, args.conf, args.slice, args.overlap, args.iou)
        h, w = img.shape[:2]
        gt = ground_truth(path, w, h)
        if args.cmd == "fp":
            fig = false_positive_figure(img, det, gt, args.rank)
        else:
            fig = false_negative_figure(img, det, gt)
            print(f"{path.name}: {len(false_negatives(det, gt))} ratate din {len(gt)} obiecte")
    out = (args.out or Path("runs/figures")) / f"{args.cmd}_{path.stem}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), fig)
    print(f"Salvat: {out}")


if __name__ == "__main__":
    main()

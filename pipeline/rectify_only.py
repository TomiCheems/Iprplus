"""Detect plates and rectify supported layouts to their physical aspect ratio."""
import argparse
import json
from math import gcd
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from models.experimental import attempt_load
from plate_recognition.plate_rec import get_plate_result, init_model
from utils.datasets import letterbox
from utils.general import non_max_suppression_face


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f"Cannot encode {path}")
    encoded.tofile(str(path))


PLATE_DIMENSIONS_MM = {"蓝色": (440, 140), "绿色": (480, 140)}


def rectify(image, points, dimensions_mm=None):
    # Model order: top-left, top-right, bottom-right, bottom-left.
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    if not np.isfinite(points).all() or not cv2.isContourConvex(points):
        raise ValueError("Invalid plate quadrilateral")
    tl, tr, br, bl = points
    width = int(round(max(np.linalg.norm(tr-tl), np.linalg.norm(br-bl))))
    height = int(round(max(np.linalg.norm(bl-tl), np.linalg.norm(br-tr))))
    if min(width, height) < 2 or abs(cv2.contourArea(points)) < 4:
        raise ValueError("Degenerate plate quadrilateral")
    if dimensions_mm is not None:
        physical_width, physical_height = dimensions_mm
        divisor = gcd(physical_width, physical_height)
        unit_width, unit_height = physical_width // divisor, physical_height // divisor
        scale = max(1, round(height / unit_height))
        width, height = unit_width * scale, unit_height * scale
    target = np.float32([[0, 0], [width-1, 0],
                         [width-1, height-1], [0, height-1]])
    matrix = cv2.getPerspectiveTransform(points, target)
    return cv2.warpPerspective(image, matrix, (width, height)), matrix


def refine_plate_corners(image, points, matrix, shape):
    """Fit four visible plate edges in a wider view around the initial warp."""
    height, width = shape[:2]
    top, bottom = points[1]-points[0], points[2]-points[3]
    steepest = max(abs(np.arctan2(edge[1], abs(edge[0]))) for edge in (top, bottom))
    if height < 40 or steepest < np.deg2rad(12):
        return points
    margin = round(height * .20)
    shifted = np.array([[1, 0, margin], [0, 1, margin], [0, 0, 1]]) @ matrix
    region = cv2.warpPerspective(image, shifted, (width+2*margin, height+2*margin))
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    lines = []
    for view, edge, span, reverse in (
        (blurred, margin, width, False),
        (blurred.T, margin+width-1, height, True),
        (blurred, margin+height-1, width, True),
        (blurred.T, margin, height, False),
    ):
        # Follow a continuous edge rather than the strongest pixel in each column.
        x = np.linspace(margin+span*.12, margin+span*.88, 41)
        gradient = cv2.Sobel(view, cv2.CV_32F, 0, 1, ksize=3)
        shifts = np.arange(-margin+2, margin-1)
        slopes = np.linspace(-.7*margin, .7*margin, 17)
        yy = np.rint(edge+shifts[:, None, None]+slopes[None, :, None]*
                     np.linspace(-1, 1, len(x))).astype(int)
        in_view = (yy >= 0) & (yy < view.shape[0])
        strength = np.where(in_view, np.abs(gradient[yy.clip(0, view.shape[0]-1), x.astype(int)]), 0)
        support = np.minimum(strength, 260).mean(axis=2)
        outward = shifts if reverse else -shifts
        score = support - 15*np.abs(shifts[:, None])/margin + 12*outward[:, None]/margin
        shift, slope = np.unravel_index(score.argmax(), score.shape)
        if (strength[shift, slope] > 40).mean() < .6:
            return points
        m = slopes[slope] / ((x[-1]-x[0])/2)
        # The strongest edge can be the inner rim. Keep a small safety margin.
        safety = max(2, round(height * .025))
        b = edge+shifts[shift]-m*x.mean() + (safety if reverse else -safety)
        lines.append(np.array([1,-m,-b]) if view is not blurred else np.array([-m,1,-b]))
    corners = []
    for i in range(4):
        cross = np.cross(lines[i-1], lines[i])
        if abs(cross[2]) < .01:
            return points
        corners.append(cross[:2]/cross[2])
    refined = cv2.perspectiveTransform(np.float32([corners]), np.linalg.inv(shifted))[0]
    if (not cv2.isContourConvex(refined) or
            not .70 <= cv2.contourArea(refined)/cv2.contourArea(points) <= 1.35 or
            np.any(refined < 0) or np.any(refined >= [image.shape[1], image.shape[0]])):
        return points
    return refined


def rectify_by_layout(image, points, plate_type, recognizer, *, return_corners=False):
    crop, matrix = rectify(image, points)
    dimensions = None
    if plate_type == 0:
        text, _, color, _ = get_plate_result(crop, torch.device("cpu"), recognizer, True)
        expected = {"蓝色": 7, "绿色": 8}.get(color)
        if len(text) == expected:
            dimensions = PLATE_DIMENSIONS_MM[color]
            points = refine_plate_corners(image, points, matrix, crop.shape)
            crop, matrix = rectify(image, points, dimensions)
    if return_corners:
        return crop, matrix, dimensions, points
    return crop, matrix, dimensions


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=root/'imgs')
    parser.add_argument('--output', type=Path, default=root.parent/'outputs'/'plate_rectification')
    parser.add_argument('--weights', type=Path, default=root/'weights'/'plate_detect.pt')
    parser.add_argument('--ocr-weights', type=Path, default=root/'weights'/'plate_rec_color.pth')
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.3)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = attempt_load(str(args.weights), map_location='cpu')
    recognizer = init_model(torch.device("cpu"), str(args.ocr_weights), True)
    files = sorted(p for p in args.source.rglob('*')
                   if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}) if args.source.is_dir() else [args.source]
    (args.output / 'rectified').mkdir(parents=True, exist_ok=True)
    records = []
    with torch.inference_mode():
        for index, path in enumerate(files):
            record = {'source': str(path.resolve()), 'plates': []}
            try:
                encoded = np.fromfile(str(path), dtype=np.uint8)
                image = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
            except (OSError, cv2.error):
                image = None
            if image is None:
                record['error'] = 'unreadable image'
                records.append(record)
                print(f'Skipped unreadable image: {path}')
                continue
            start = time.perf_counter()
            padded, ratio, pad = letterbox(image, new_shape=args.img_size)
            tensor = torch.from_numpy(np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))).float()[None]/255
            detections = non_max_suppression_face(model(tensor)[0], args.conf, 0.5)[0].cpu().numpy()
            annotated = image.copy()
            prefix = f'{index:03d}_{path.stem}'
            for number, detection in enumerate(detections):
                points = detection[5:13].reshape(4, 2).copy()
                points[:, 0] = (points[:, 0]-pad[0])/ratio[0]
                points[:, 1] = (points[:, 1]-pad[1])/ratio[1]
                try:
                    detected_points = points
                    crop, matrix, dimensions, points = rectify_by_layout(
                        image, points, int(detection[13]), recognizer, return_corners=True
                    )
                except ValueError as error:
                    record.setdefault('rejected', []).append(str(error))
                    continue
                name = f'{prefix}_plate_{number:02d}.png'
                save_image(args.output/'rectified'/name, crop)
                box = detection[:4].copy()
                box[[0, 2]] = (box[[0, 2]]-pad[0])/ratio[0]
                box[[1, 3]] = (box[[1, 3]]-pad[1])/ratio[1]
                x1, y1, x2, y2 = np.rint(box).astype(int)
                raw = image[max(0,y1):min(image.shape[0],y2), max(0,x1):min(image.shape[1],x2)]
                if raw.size:
                    save_image(args.output/'raw_crops'/name, raw)
                cv2.polylines(annotated, [np.rint(points).astype(np.int32)], True, (0,255,0), 2)
                for corner, point in enumerate(points):
                    xy = tuple(np.rint(point).astype(int))
                    cv2.circle(annotated, xy, 3, (0,0,255), -1)
                    cv2.putText(annotated, str(corner), xy, cv2.FONT_HERSHEY_SIMPLEX, .5, (0,0,255), 1)
                record['plates'].append({'file': name, 'confidence': float(detection[4]),
                    'corners_tl_tr_br_bl': points.tolist(),
                    'detected_corners_tl_tr_br_bl': detected_points.tolist(),
                    'size': [crop.shape[1],crop.shape[0]],
                    'type': int(detection[13]), 'homography': matrix.tolist(),
                    'target_dimensions_mm': dimensions})
            record['seconds'] = time.perf_counter()-start
            save_image(args.output/'annotated'/f'{prefix}.jpg', annotated)
            records.append(record)
            print(f'{path.name}: {len(record["plates"])} plates, {record["seconds"]:.3f}s')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'results.json').write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Saved to {args.output.resolve()}')


if __name__ == '__main__':
    main()

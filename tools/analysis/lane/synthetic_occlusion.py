import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np


IMAGE_HEIGHT = 368
IMAGE_WIDTH = 480
SEED = 2026
FILL_BGR = np.array([103.53, 116.28, 123.675], dtype=np.float32)


def stable_seed(name, seed=SEED):
    digest = hashlib.sha256(f'{seed}:{name}'.encode()).digest()
    return int.from_bytes(digest[:8], 'little', signed=False)


def lane_union(lane_mask):
    if lane_mask.ndim == 3:
        if lane_mask.shape[:2] == (IMAGE_HEIGHT, IMAGE_WIDTH):
            lane_mask = lane_mask.any(axis=2)
        elif lane_mask.shape[-2:] == (IMAGE_HEIGHT, IMAGE_WIDTH):
            lane_mask = lane_mask.any(axis=0)
        else:
            raise ValueError(
                f'Expected lane masks at {IMAGE_HEIGHT}x{IMAGE_WIDTH}, got {lane_mask.shape}.')
    lane_mask = lane_mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.dilate(lane_mask, kernel).astype(bool)


def sample_rectangle(rng, lane_pixels):
    y, x = lane_pixels[rng.integers(0, len(lane_pixels))]
    width = int(rng.integers(48, 97))
    height = int(rng.integers(32, 65))
    x += int(round(rng.uniform(-0.1, 0.1) * width))
    y += int(round(rng.uniform(-0.1, 0.1) * height))
    x0 = int(np.clip(x - width // 2, 0, IMAGE_WIDTH))
    x1 = int(np.clip(x0 + width, 0, IMAGE_WIDTH))
    y0 = int(np.clip(y - height // 2, 0, IMAGE_HEIGHT))
    y1 = int(np.clip(y0 + height, 0, IMAGE_HEIGHT))
    return x0, y0, x1, y1


def build_nested_masks(
        lane_mask, ratios=(0.1, 0.2, 0.3, 0.4, 0.5),
        tolerance=0.005, name='frame'):
    union = lane_union(lane_mask)
    lane_pixels = np.argwhere(union)
    if len(lane_pixels) == 0:
        raise ValueError('The lane mask contains no visible lane pixels.')
    rng = np.random.default_rng(stable_seed(name))
    occlusion = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=bool)
    outputs = {}
    lane_count = max(int(union.sum()), 1)
    for ratio in ratios:
        best = occlusion.copy()
        best_error = abs((best & union).sum() / lane_count - ratio)
        for _ in range(512):
            candidate = occlusion.copy()
            x0, y0, x1, y1 = sample_rectangle(rng, lane_pixels)
            candidate[y0:y1, x0:x1] = True
            error = abs((candidate & union).sum() / lane_count - ratio)
            if error < best_error:
                best, best_error = candidate, error
            occlusion = candidate
            if (occlusion & union).sum() / lane_count >= ratio - tolerance:
                break
        occlusion = best
        outputs[float(ratio)] = occlusion.copy()
    return outputs


def apply_occlusion(image, mask):
    output = image.astype(np.float32).copy()
    output[mask] = FILL_BGR
    return np.clip(output, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True)
    parser.add_argument('--lane-mask', required=True, help='NumPy lane mask at 368x480.')
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()

    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(args.image)
    image = cv2.resize(image, (IMAGE_WIDTH, IMAGE_HEIGHT))
    masks = build_nested_masks(
        np.load(args.lane_mask), name=Path(args.image).as_posix())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for ratio, mask in masks.items():
        output = apply_occlusion(image, mask)
        cv2.imwrite(str(output_dir / f'occlusion_{int(ratio * 100):02d}.png'), output)


if __name__ == '__main__':
    main()

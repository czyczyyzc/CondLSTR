import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SEED = 2026


def stable_rng(identifier, seed=SEED):
    digest = hashlib.sha256(f'{seed}:{identifier}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


def rotation_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rotation_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def perturb(intrinsics, extrinsics, identifier, focal=0.0, principal=0.0,
            rotation=0.0, translation=0.0, seed=SEED):
    rng = stable_rng(identifier, seed=seed)
    intrinsics = np.asarray(intrinsics, dtype=np.float64).copy()
    extrinsics = np.asarray(extrinsics, dtype=np.float64).copy()

    focal_scale = 1.0 + rng.uniform(-focal, focal)
    intrinsics[0, 0] *= focal_scale
    intrinsics[1, 1] *= focal_scale
    intrinsics[0, 2] += rng.uniform(-principal, principal)
    intrinsics[1, 2] += rng.uniform(-principal, principal)

    angles = np.deg2rad(rng.uniform(-rotation, rotation, size=3))
    delta_rotation = (
        rotation_z(angles[2]) @ rotation_x(angles[0]) @ rotation_y(angles[1]))
    delta_translation = rng.uniform(-translation, translation, size=3)
    extrinsics[:3, :3] = delta_rotation @ extrinsics[:3, :3]
    extrinsics[:3, 3] += delta_translation
    return intrinsics, extrinsics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-jsonl', required=True)
    parser.add_argument('--output-jsonl', required=True)
    parser.add_argument('--focal', type=float, default=0.0,
                        help='Shared relative fx/fy bound, e.g. 0.05.')
    parser.add_argument('--principal', type=float, default=0.0,
                        help='Independent cx/cy bound in 368x480 input pixels.')
    parser.add_argument('--rotation', type=float, default=0.0,
                        help='Independent pitch/roll/yaw bound in degrees.')
    parser.add_argument('--translation', type=float, default=0.0,
                        help='Independent x/y/z translation bound in metres.')
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()

    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.input_jsonl) as source, open(output_path, 'w') as destination:
        for line in source:
            record = json.loads(line)
            identifier = record.get('image_name', record.get('frame_id'))
            intrinsics, extrinsics = perturb(
                record['intrinsics'], record['extrinsics'], identifier,
                focal=args.focal, principal=args.principal,
                rotation=args.rotation, translation=args.translation,
                seed=args.seed)
            record['intrinsics'] = intrinsics.tolist()
            record['extrinsics'] = extrinsics.tolist()
            destination.write(json.dumps(record) + '\n')


if __name__ == '__main__':
    main()

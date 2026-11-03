import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_jsonl(path):
    with open(path) as source:
        return [json.loads(line) for line in source if line.strip()]


def mean(values):
    return float(np.mean(values)) if values else None


def alignment_statistics(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[(record['variant'], int(record['seed']))].append(record)

    per_seed = {}
    for (variant, seed), lanes in grouped.items():
        eligible = [lane for lane in lanes if lane.get('eligible', True)]
        matched = [lane for lane in eligible if lane.get('matched', False)]
        assigned = [lane for lane in matched if lane.get('z_assigned', False)]
        per_seed[(variant, seed)] = {
            'bev_error': mean([
                float(lane['bev_error']) for lane in matched
                if lane.get('bev_error') is not None
            ]),
            'image_error': mean([
                float(lane['image_error']) for lane in assigned
                if lane.get('image_error') is not None
            ]),
            'eligible': len(eligible),
            'matched': len(matched),
            'z_assigned': len(assigned),
            'match_coverage': len(matched) / max(len(eligible), 1),
            'z_coverage': len(assigned) / max(len(matched), 1),
            'reprojection_coverage': len(assigned) / max(len(eligible), 1),
        }

    variants = sorted({variant for variant, _ in per_seed})
    summary = {}
    for variant in variants:
        rows = [
            per_seed[(variant, seed)]
            for seed in sorted(seed for name, seed in per_seed if name == variant)
        ]
        summary[variant] = {
            key: mean([row[key] for row in rows if row[key] is not None])
            for key in (
                'bev_error', 'image_error', 'eligible', 'matched',
                'z_assigned', 'match_coverage', 'z_coverage',
                'reprojection_coverage')
        }
    return {'summary': summary, 'per_seed': {
        f'{variant}:seed{seed}': values
        for (variant, seed), values in sorted(per_seed.items())
    }}


DISTANCE_BINS = ((0, 15), (15, 30), (30, 40), (40, 50.0000001))
DISTANCE_LABELS = ('[0,15)', '[15,30)', '[30,40)', '[40,50]')


def distance_bin(value):
    for index, (lower, upper) in enumerate(DISTANCE_BINS):
        if lower <= value < upper:
            return index
    return None


def once_distance_statistics(records):
    counts = [dict(tp=0, fp=0, fn=0, cd=[]) for _ in DISTANCE_BINS]
    for record in records:
        if not record.get('valid_clipped_support', True):
            continue
        index = distance_bin(float(record['median_y']))
        if index is None:
            continue
        status = record['status'].lower()
        if status not in ('tp', 'fp', 'fn'):
            raise ValueError(f'Unknown matching status: {status!r}.')
        counts[index][status] += 1
        if status == 'tp' and record.get('cd') is not None:
            counts[index]['cd'].append(float(record['cd']))

    result = {}
    for label, count in zip(DISTANCE_LABELS, counts):
        tp, fp, fn = count['tp'], count['fp'], count['fn']
        denominator = 2 * tp + fp + fn
        result[label] = {
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'precision': tp / max(tp + fp, 1),
            'recall': tp / max(tp + fn, 1),
            'f1': 2 * tp / max(denominator, 1),
            'mean_cd': mean(count['cd']),
        }
    return result


def failure_statistics(records):
    totals = defaultdict(lambda: defaultdict(int))
    for record in records:
        subset = record['subset']
        for key in (
                'tp', 'fp', 'fn', 'focal', 'focal_missed',
                'focal_duplicated'):
            totals[subset][key] += int(record.get(key, 0))
        totals[subset]['clips'] += 1
        totals[subset]['clips_with_relevant_fp'] += int(
            bool(record.get('relevant_fp', False)))

    result = {}
    for subset, count in sorted(totals.items()):
        tp, fp, fn = count['tp'], count['fp'], count['fn']
        result[subset] = {
            'frames': count['clips'],
            'conditional_f1': (
                2 * tp / max(2 * tp + fp + fn, 1)),
            'miss_rate': (
                count['focal_missed'] / max(count['focal'], 1)),
            'duplicate_rate': (
                count['focal_duplicated'] / max(count['focal'], 1)),
            'relevant_fp_rate': (
                count['clips_with_relevant_fp'] / max(count['clips'], 1)),
            **dict(count),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'mode', choices=('alignment', 'once-distance', 'failure'))
    parser.add_argument('--input-jsonl', required=True)
    parser.add_argument('--output-json', required=True)
    args = parser.parse_args()

    records = read_jsonl(args.input_jsonl)
    if args.mode == 'alignment':
        result = alignment_statistics(records)
    elif args.mode == 'once-distance':
        result = once_distance_statistics(records)
    else:
        result = failure_statistics(records)
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()

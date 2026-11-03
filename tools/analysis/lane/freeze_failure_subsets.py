import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def choose_middle_frame(records):
    records = sorted(records, key=lambda item: (item['frame_index'], item['frame_id']))
    midpoint = records[0].get('clip_midpoint')
    if midpoint is None:
        midpoint = (records[0]['frame_index'] + records[-1]['frame_index']) / 2
    return min(
        records,
        key=lambda item: (
            abs(item['frame_index'] - midpoint),
            item['frame_index'],
            item['frame_id'],
        ),
    )


def clip_order(case, clip_id, seed=2026):
    return hashlib.sha256(f'{seed}:{case}:{clip_id}'.encode()).hexdigest()


def freeze(records, cases, clips_per_case=100):
    selected = {}
    for case in cases:
        clips = defaultdict(list)
        for record in records:
            if case in record.get('cases', []):
                clips[str(record['clip_id'])].append(record)
        clip_ids = sorted(
            clips, key=lambda clip_id: clip_order(case, clip_id))[:clips_per_case]
        selected[case] = [choose_middle_frame(clips[clip_id]) for clip_id in clip_ids]
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-jsonl', required=True)
    parser.add_argument('--output-json', required=True)
    parser.add_argument(
        '--cases', nargs='+', default=[
            'very_short', 'faded', 'fork', 'shared_start',
            'crest_valley', 'distant', 'guardrail', 'intersection',
        ])
    parser.add_argument('--clips-per-case', type=int, default=100)
    args = parser.parse_args()

    with open(args.input_jsonl) as source:
        records = [json.loads(line) for line in source if line.strip()]
    subsets = freeze(records, args.cases, args.clips_per_case)
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(subsets, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()

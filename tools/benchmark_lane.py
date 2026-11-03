import argparse
import json
import os
import sys
from contextlib import nullcontext

sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

import torch
import torch.nn as nn

from data import dataloaders, datasets, transforms
from modeling import models
from utils import to_device
from utils.serialization import load_checkpoint


def argument_parser():
    parser = argparse.ArgumentParser(
        description='Measure lane-model latency with CUDA events.')
    parser.add_argument('-a', '--arch', required=True, choices=models.names())
    parser.add_argument('-d', '--dataset', required=True, choices=datasets.names())
    parser.add_argument('-v', '--version', required=True)
    parser.add_argument('-c', '--num-classes', type=int, required=True)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', default='val')
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--prefetch-factor', type=int, default=2)
    parser.add_argument('--precision', choices=('fp16', 'fp32'), default='fp16')
    parser.add_argument('--warmup', type=int, default=30)
    parser.add_argument('--repeats', type=int, default=200)
    parser.add_argument('--output', default=None)
    parser.add_argument('--num-queries', type=int, default=None)
    parser.add_argument('--num-image-encoder-layers', type=int, default=None)
    parser.add_argument('--num-lane-decoder-layers', type=int, default=None)
    parser.add_argument('--num-bev-decoder-layers', type=int, default=None)
    parser.add_argument('--num-depth-bins', type=int, default=None)
    parser.add_argument('--num-height-bins', type=int, default=None)
    parser.add_argument('--object-loss-weight', type=float, default=None)
    parser.add_argument('--score-thresh', type=float, default=None)
    parser.add_argument('--representation-checkpoint', type=str, default=None)
    parser.add_argument('--independent-position-projection', action='store_true')
    return parser


def model_options(args):
    values = {
        'num_queries': args.num_queries,
        'num_image_encoder_layers': args.num_image_encoder_layers,
        'num_lane_decoder_layers': args.num_lane_decoder_layers,
        'num_bev_decoder_layers': args.num_bev_decoder_layers,
        'num_depth_bins': args.num_depth_bins,
        'num_height_bins': args.num_height_bins,
        'object_loss_weight': args.object_loss_weight,
        'score_thresh': args.score_thresh,
        'representation_checkpoint': args.representation_checkpoint,
        'share_position_projection': (
            False if args.independent_position_projection else None),
    }
    return {name: value for name, value in values.items() if value is not None}


def create_input(args):
    data_root = os.path.join(
        args.data_dir, args.dataset.replace('_pipe', ''))
    test_transforms, collate_fn = transforms.create(
        args.dataset, train=False, root=data_root, version=args.version)
    dataset = datasets.create(
        args.dataset, data_root, split=args.split,
        transform=test_transforms, version=args.version)
    loader = dataloaders.create(
        args.dataset, dataset, 1, train=False, distributed=False,
        num_workers=args.num_workers, prefetch_factor=args.prefetch_factor,
        collate_fn=collate_fn)
    data_dict = to_device(next(iter(loader)), 'cuda', non_blocking=False)
    return dataset, loader, data_dict


def load_model(args):
    model = models.create(
        args.arch,
        norm_layer=nn.BatchNorm2d,
        num_classes=args.num_classes,
        **model_options(args),
    )
    checkpoint = load_checkpoint(args.checkpoint)
    state_dict = checkpoint.get('state_dict', checkpoint)
    result = model.load_state_dict(state_dict, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            'Checkpoint does not match the selected graph. '
            f'Missing keys: {result.missing_keys}; '
            f'unexpected keys: {result.unexpected_keys}.')
    return model.eval().cuda()


def measure(model, data_dict, precision, warmup, repeats):
    if warmup < 0 or repeats <= 0:
        raise ValueError('warmup must be non-negative and repeats must be positive.')
    def autocast_context():
        if precision == 'fp16':
            return torch.cuda.amp.autocast(dtype=torch.float16)
        return nullcontext()

    with torch.inference_mode():
        for _ in range(warmup):
            with autocast_context():
                model(data_dict)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        elapsed_ms = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with autocast_context():
                model(data_dict)
            end.record()
            end.synchronize()
            elapsed_ms.append(start.elapsed_time(end))

    mean_ms = sum(elapsed_ms) / len(elapsed_ms)
    return {
        'latency_ms_mean': mean_ms,
        'fps': 1000.0 / mean_ms,
        'latency_ms_min': min(elapsed_ms),
        'latency_ms_max': max(elapsed_ms),
        'peak_allocated_gib': (
            torch.cuda.max_memory_allocated() / (1024 ** 3)),
    }


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA device is required for CUDA-event timing.')
    torch.cuda.set_device(args.gpu_id)
    dataset, loader, data_dict = create_input(args)
    model = load_model(args)
    measurements = measure(
        model, data_dict, args.precision, args.warmup, args.repeats)
    report = {
        'architecture': args.arch,
        'dataset': args.dataset,
        'version': args.version,
        'split': args.split,
        'batch_size': 1,
        'precision': args.precision,
        'warmup': args.warmup,
        'repeats': args.repeats,
        'device': torch.cuda.get_device_name(args.gpu_id),
        'parameter_count': sum(p.numel() for p in model.parameters()),
        **measurements,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.output:
        output_dir = os.path.dirname(os.path.abspath(args.output))
        os.makedirs(output_dir, exist_ok=True)
        with open(args.output, 'w') as destination:
            json.dump(report, destination, indent=2, sort_keys=True)
            destination.write('\n')
    if hasattr(loader, 'shutdown'):
        loader.shutdown()
    if hasattr(dataset, 'close'):
        dataset.close()


if __name__ == '__main__':
    main(argument_parser().parse_args())

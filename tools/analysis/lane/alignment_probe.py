import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class ProbeDataset(Dataset):
    def __init__(self, manifest):
        with open(manifest) as source:
            self.records = [json.loads(line) for line in source if line.strip()]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        feature = torch.load(record['feature'], map_location='cpu').float()
        target = torch.load(record['target'], map_location='cpu').float()
        if feature.shape != (256, 50, 32):
            raise ValueError(f'Expected a 256x50x32 BEV feature, got {feature.shape}.')
        if target.shape != (400, 256):
            raise ValueError(f'Expected a 400x256 occupancy target, got {target.shape}.')
        return feature, target[None]


class AlignmentProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.probe = nn.Conv2d(256, 1, kernel_size=1, bias=True)

    def forward(self, feature):
        logits = self.probe(feature)
        return F.interpolate(
            logits, size=(400, 256), mode='bilinear', align_corners=False)


def dice_loss(logits, target):
    probability = logits.sigmoid()
    numerator = 2 * (probability * target).sum(dim=(1, 2, 3)) + 1
    denominator = (
        probability.square().sum(dim=(1, 2, 3)) +
        target.square().sum(dim=(1, 2, 3)) + 1)
    return (1 - numerator / denominator).mean()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_seed(train_manifest, output_dir, seed, epochs=20, batch_size=16):
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = ProbeDataset(train_manifest)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=4,
        generator=generator, drop_last=False)
    model = AlignmentProbe().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5)
    for _ in range(epochs):
        model.train()
        for feature, target in loader:
            feature, target = feature.to(device), target.to(device)
            logits = model(feature)
            loss = F.binary_cross_entropy_with_logits(logits, target) + dice_loss(
                logits, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {'state_dict': model.state_dict(), 'seed': seed},
        output_dir / f'probe_seed{seed}.pth')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-manifest', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    for seed in args.seeds:
        train_seed(
            args.train_manifest, args.output_dir, seed,
            epochs=args.epochs, batch_size=args.batch_size)


if __name__ == '__main__':
    main()

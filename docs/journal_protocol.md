# Journal experiment protocol

## Model geometry

The 3D ResNet-34 model uses a 368 x 480 image, 80 lane queries, a 50 x 32
BEV feature, 50 LID depth bins on [0, 100] m, and 50 uniform height bins on
[-5, 5] m. Its transformer contains a two-layer image encoder, a four-layer
lane decoder, and a four-layer BEV decoder. Every layer has 256 channels,
eight attention heads, a 1024-dimensional feed-forward block, dropout 0.1,
and post-normalization.

The 2D models use a 320 x 800 image, 80 lane queries, a two-layer image
encoder, and a four-layer lane decoder. Their voting maps are evaluated at
80 x 200 resolution. Both image-view and BEV voting heads use focal plus Dice
heat-map supervision and x/y offset regression. Hungarian matching and
training use object, category, heat-map, and offset weights (5, 1, 1, 1).

## Registered models

| Protocol | Architecture name |
|---|---|
| 2D ResNet-18 | `CondLSTR2DRes18` |
| 2D ResNet-34 | `CondLSTR2DRes34` |
| 2D ResNet-101 | `CondLSTR2DRes101` |
| Complete 3D ResNet-34 | `CondLSTR3DRes34` |
| 3D-only supervision | `CondLSTR3DRes34Only` |
| Same-O direct 3D | `CondLSTR3DRes34SameODirect` |
| Generic tokens | `CondLSTR3DRes34GenericTokens` |
| Dense-image transformation | `CondLSTR3DRes34DenseImage` |

The generic-token model disables image-view detection supervision and detaches
the lane representations at the dynamic-kernel generator. The lane
representations remain the BEV decoder memory and continue to receive the 3D
detection gradient through the BEV path.

The Same-O direct model loads the representation path from the corresponding
complete-model seed, freezes the image backbone, image encoder, lane decoder,
lane queries, and positional projection, and trains only its four-layer direct
decoder and coordinate head. It predicts 50 x/z samples at fixed y anchors
from 3 m to 103 m and does not instantiate a BEV decoder.

## Training

The commands below use global batch size 16 on four GPUs, FP16 automatic mixed
precision, 50 epochs, and seed 0. Change `--seed` to 1 or 2 for the remaining
runs.

```bash
python -m torch.distributed.launch --nproc_per_node=4 tools/train.py \
  -a CondLSTR3DRes34 -d openlane -v 3d -c 21 -t lane_det_3d \
  --data-dir /path/to/datasets --logs-dir output/openlane/full/seed0 \
  --gpu-ids 0,1,2,3 -b 4 -j 4 -e 50 -p amp --seed 0 \
  --lr 1e-4 --milestones 40 --max-grad 35
```

Use the same command with one of the registered ablation architecture names
and a distinct output directory. The Same-O direct command is:

```bash
python -m torch.distributed.launch --nproc_per_node=4 tools/train.py \
  -a CondLSTR3DRes34SameODirect -d openlane -v 3d -c 21 \
  -t lane_det_3d --data-dir /path/to/datasets \
  --representation-checkpoint output/openlane/full/seed0/model_best.pth.tar \
  --logs-dir output/openlane/same_o_direct/seed0 \
  --gpu-ids 0,1,2,3 -b 4 -j 4 -e 50 -p amp --seed 0 \
  --lr 1e-4 --milestones 40 --max-grad 35
```

For run seed `s`, the direct model uses the complete-model seed-`s`
checkpoint and the same seed for direct-head initialization and training. The
resulting direct checkpoint contains both the frozen representation generator
and the trained readout, so evaluation uses its ordinary `--logs-dir` without
needing the producer checkpoint again.

The 2D ResNet-34 command is:

```bash
python -m torch.distributed.launch --nproc_per_node=4 tools/train.py \
  -a CondLSTR2DRes34 -d culane -v v1.0 -c 1 -t lane_det_2d \
  --data-dir /path/to/datasets --logs-dir output/culane/res34/seed0 \
  --gpu-ids 0,1,2,3 -b 4 -j 4 -e 50 -p amp --seed 0 \
  --lr 1e-4 --milestones 40 --max-grad 35
```

## Architecture and discretization sweeps

The primary ResNet-34 model accepts the following options from both
`tools/train.py` and `tools/test.py`:

```text
--num-queries {40,80,160}
--num-image-encoder-layers {1,2,4}
--num-lane-decoder-layers {1,2,4,6}
--num-bev-decoder-layers {1,2,4,6}
--num-depth-bins {25,50,100}
--num-height-bins {25,50,100}
--object-loss-weight {1,2.5,5,10}
--score-thresh FLOAT
--independent-position-projection
```

Each sweep changes one option while retaining the default values for all other
options. Model selection is performed on the validation split; the test split
is evaluated after the configuration has been selected.

## Checkpoint layout

Every run uses the standard trainer files inside its `--logs-dir`:

```text
checkpoint.pth.tar  current model, optimizer, scheduler, scaler, and epoch
model_best.pth.tar  validation-selected model
log.txt             training and validation log
tensorboard/        event files
```

Checkpoint directories encode the dataset, protocol, and seed, for example
`output/openlane/full/seed0/model_best.pth.tar`. Published checkpoint links
will use the same names so that the training and evaluation commands remain
unchanged.

## V100 latency measurement

`tools/benchmark_lane.py` measures one fixed batch after 30 warm-up passes and
then records 200 forward passes with CUDA events. Each event is synchronized
before its elapsed time is read. The default protocol is batch size 1 and FP16;
the model forward includes its GPU post-processing, while data loading, file
writing, and benchmark evaluation are outside the timed region.

```bash
python tools/benchmark_lane.py \
  -a CondLSTR3DRes34 -d openlane -v 3d -c 21 \
  --data-dir /path/to/datasets \
  --checkpoint output/openlane/full/seed0/model_best.pth.tar \
  --precision fp16 --warmup 30 --repeats 200 \
  --output output/openlane/full/seed0/v100_latency.json
```

The same command is used for each registered graph by changing `--arch` and
the corresponding checkpoint. The JSON report records the selected graph,
device, parameter count, mean/minimum/maximum latency, FPS, and peak allocated
memory.

## Diagnostic protocols

The scripts in `tools/analysis/lane` implement the analysis inputs used by the
appendix:

- `alignment_probe.py` trains the 1 x 1 probe for seeds 0, 1, and 2 from
  frozen 256 x 50 x 32 BEV features and 400 x 256 centerline targets.
- `synthetic_occlusion.py` constructs deterministic, nested 10%, 20%, 30%,
  40%, and 50% occlusions over the union of visible lane pixels at 368 x 480
  resolution using seed 2026. Each 48--96 by 32--64 pixel block is anchored at
  its bottom center to a sampled lane location, clipped at the image boundary,
  and filled with the dataset-mean color. The top edge of the final block is
  cropped to meet the requested lane-pixel ratio within 0.5 percentage point.
- `calibration_perturbation.py` applies deterministic bounded-uniform
  perturbations using seed 2026. A shared scale perturbs `fx` and `fy`, while
  `cx` and `cy` are independently perturbed in 368 x 480 input pixels. The
  orientation perturbation is composed as `Rz @ Rx @ Ry` and applied to the
  camera rotation; x/y/z translations are independently added in metres and
  are not rotated by the orientation perturbation.
- `freeze_failure_subsets.py` selects the condition-satisfying frame nearest
  each clip midpoint (with earlier-frame tie breaking) and serializes the exact
  frame manifest used by the failure analysis. Candidate records may supply an
  explicit `clip_midpoint`; otherwise the midpoint of their frame-index span is
  used.
- `appendix_statistics.py` performs the seed-balanced alignment/coverage
  aggregation, the ONCE `[0,15)`, `[15,30)`, `[30,40)`, and `[40,50]`-m
  micro-averaged distance breakdown, and the pooled conditional-F1,
  focal-lane miss/duplicate, and clip-level relevant-FP aggregation for the
  frozen failure subsets. Its JSONL inputs are the lane/frame records emitted
  after applying the standard benchmark matcher.

Generated features, checkpoints, perturbed inputs, and manifests are runtime
artifacts and should be written under `output/` or another experiment root.

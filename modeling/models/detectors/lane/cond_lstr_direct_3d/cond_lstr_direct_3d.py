import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def interpolate_lane(lane, y_anchors):
    lane = torch.as_tensor(
        lane, device=y_anchors.device, dtype=torch.float32)
    coordinates = torch.zeros(
        (len(y_anchors), 2), device=y_anchors.device)
    visible = torch.zeros(
        len(y_anchors), device=y_anchors.device, dtype=torch.bool)
    if lane.ndim != 2 or lane.shape[-1] < 3:
        return coordinates, visible
    lane = lane[:, :3]
    lane = lane[torch.isfinite(lane).all(-1)]
    if len(lane) < 2:
        return coordinates, visible

    lane = lane[lane[:, 1].argsort(stable=True)]
    unique_y, inverse, counts = torch.unique_consecutive(
        lane[:, 1], return_inverse=True, return_counts=True)
    sums = lane.new_zeros((len(unique_y), 2))
    sums.index_add_(0, inverse, lane[:, (0, 2)])
    xz = sums / counts[:, None]
    if len(unique_y) < 2:
        return coordinates, visible

    visible = (y_anchors >= unique_y[0]) & (y_anchors <= unique_y[-1])
    right = torch.searchsorted(unique_y, y_anchors).clamp(
        1, len(unique_y) - 1)
    left = right - 1
    scale = (
        (y_anchors - unique_y[left]) /
        (unique_y[right] - unique_y[left]).clamp_min(1e-6))
    coordinates = xz[left] + scale[:, None] * (xz[right] - xz[left])
    coordinates = torch.where(
        visible[:, None], coordinates, torch.zeros_like(coordinates))
    return coordinates, visible


class Direct3DMatcher(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weights = weights

    @torch.no_grad()
    def cost_matrix(self, object_logits, category_logits, coordinates,
                    visibility, target):
        labels = target['labels'].long()
        if not len(labels):
            return object_logits.new_zeros(
                (len(object_logits), 0), dtype=torch.float32)
        ignored = labels == 255
        safe_labels = labels.masked_fill(ignored, 0)
        cost = self.weights['object'] * -object_logits.float().log_softmax(
            -1)[:, 0, None]
        cost = cost + self.weights['category'] * (
            -category_logits.float().log_softmax(-1)[:, safe_labels] *
            (~ignored)[None])

        queries, targets, points = (
            len(object_logits), len(labels), coordinates.shape[-2])
        predicted_visibility = visibility.float()[:, None].expand(
            queries, targets, points)
        target_visibility = target['visible'].float()[None].expand(
            queries, targets, points)
        visibility_cost = F.binary_cross_entropy_with_logits(
            predicted_visibility, target_visibility,
            reduction='none').mean(-1)
        valid = target['visible'].float()[None, :, :, None]
        regression = (
            coordinates.float()[:, None] -
            target['coordinates'].float()[None]).abs()
        regression = (
            (regression * valid).sum((-1, -2)) /
            (2 * valid.sum((-1, -2)).clamp_min(1)))
        return (
            cost + self.weights['visibility'] * visibility_cost +
            self.weights['coordinates'] * regression)

    @torch.no_grad()
    def forward(self, outputs, targets):
        matches = []
        for index, target in enumerate(targets):
            cost = self.cost_matrix(
                outputs['object'][index], outputs['category'][index],
                outputs['coordinates'][index], outputs['visibility'][index],
                target)
            if not torch.isfinite(cost).all():
                raise FloatingPointError(
                    'Non-finite direct-3D Hungarian matching cost.')
            rows, columns = linear_sum_assignment(cost.cpu().numpy())
            matches.append((
                torch.as_tensor(rows, device=cost.device),
                torch.as_tensor(columns, device=cost.device),
            ))
        return matches


class Direct3DLoss(nn.Module):
    def __init__(self, points=50, y_min=3.0, y_max=103.0, eos_coef=0.4):
        super().__init__()
        self.register_buffer(
            'y_anchors', torch.linspace(y_min, y_max, points),
            persistent=False)
        self.weights = {
            'object': 5.0,
            'category': 1.0,
            'visibility': 1.0,
            'coordinates': 1.0,
        }
        self.matcher = Direct3DMatcher(self.weights)
        self.eos_coef = eos_coef

    def targets(self, lane_points, lane_attributes):
        result = []
        for lanes, labels in zip(lane_points, lane_attributes):
            sampled = [interpolate_lane(lane, self.y_anchors) for lane in lanes]
            keep = [
                index for index, (_, visible) in enumerate(sampled)
                if visible.sum() >= 2
            ]
            if keep:
                coordinates = torch.stack([sampled[index][0] for index in keep])
                visible = torch.stack([sampled[index][1] for index in keep])
                labels = torch.as_tensor(
                    labels, device=self.y_anchors.device,
                    dtype=torch.long)[keep]
            else:
                coordinates = self.y_anchors.new_zeros(
                    (0, len(self.y_anchors), 2))
                visible = torch.zeros(
                    (0, len(self.y_anchors)), device=self.y_anchors.device,
                    dtype=torch.bool)
                labels = torch.empty(
                    0, device=self.y_anchors.device, dtype=torch.long)
            result.append({
                'coordinates': coordinates,
                'visible': visible,
                'labels': labels,
            })
        return result

    def forward(self, outputs, lane_points, lane_attributes, img_metas=None):
        targets = self.targets(lane_points, lane_attributes)
        indices = self.matcher(outputs, targets)
        batch_size, num_queries = outputs['object'].shape[:2]
        object_target = torch.ones(
            (batch_size, num_queries), device=outputs['object'].device,
            dtype=torch.long)
        for index, (source, _) in enumerate(indices):
            object_target[index, source] = 0
        object_weight = outputs['object'].new_tensor([1.0, self.eos_coef])
        losses = {
            'obj': self.weights['object'] * F.cross_entropy(
                outputs['object'].float().transpose(1, 2),
                object_target, weight=object_weight)
        }

        normalizer = outputs['object'].new_tensor(
            float(sum(len(target['labels']) for target in targets)))
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(normalizer)
            normalizer = normalizer / dist.get_world_size()
        normalizer = normalizer.clamp_min(1)
        class_weight = None if not img_metas else img_metas[0].get(
            'class_weight')
        if class_weight is not None:
            class_weight = class_weight.to(
                device=outputs['object'].device, dtype=torch.float32)

        category_loss = outputs['category'].sum() * 0
        visibility_loss = outputs['visibility'].sum() * 0
        coordinate_loss = outputs['coordinates'].sum() * 0
        for index, ((source, target_ids), target) in enumerate(
                zip(indices, targets)):
            if not len(source):
                continue
            labels = target['labels'][target_ids]
            valid_labels = labels != 255
            if valid_labels.any():
                category_loss = category_loss + F.cross_entropy(
                    outputs['category'][index, source[valid_labels]].float(),
                    labels[valid_labels], weight=class_weight,
                    reduction='sum')
            target_visibility = target['visible'][target_ids]
            visibility_loss = visibility_loss + (
                F.binary_cross_entropy_with_logits(
                    outputs['visibility'][index, source].float(),
                    target_visibility.float(), reduction='sum') /
                len(self.y_anchors))
            valid = target_visibility[..., None].float()
            error = (
                outputs['coordinates'][index, source].float() -
                target['coordinates'][target_ids]).abs() * valid
            coordinate_loss = coordinate_loss + (
                error.sum((-1, -2)) /
                (2 * valid.sum((-1, -2)).clamp_min(1))).sum()

        losses['cls'] = (
            self.weights['category'] * category_loss / normalizer)
        losses['vis'] = (
            self.weights['visibility'] * visibility_loss / normalizer)
        losses['reg'] = (
            self.weights['coordinates'] * coordinate_loss / normalizer)
        return losses


class Direct3DHead(nn.Module):
    def __init__(self, channels, points, x_scale, z_scale, num_classes):
        super().__init__()
        self.points = points
        self.x_scale = x_scale
        self.z_scale = z_scale
        self.object = nn.Linear(channels, 2)
        self.category = nn.Linear(channels, num_classes)
        self.coordinates = nn.Linear(channels, points * 2)
        self.visibility = nn.Linear(channels, points)

    def forward(self, tokens):
        coordinates = self.coordinates(tokens).reshape(
            tokens.shape[0], tokens.shape[1], self.points, 2)
        scale = coordinates.new_tensor([self.x_scale, self.z_scale])
        return {
            'object': self.object(tokens),
            'category': self.category(tokens),
            'coordinates': coordinates.tanh() * scale,
            'visibility': self.visibility(tokens),
        }


class CondLSTRDirect3D(nn.Module):
    def __init__(self, channels=256, num_classes=21, points=50,
                 y_min=3.0, y_max=103.0, x_scale=10.0, z_scale=5.0,
                 score_thresh=0.7, visibility_thresh=0.5, eos_coef=0.4):
        super().__init__()
        self.score_thresh = score_thresh
        self.visibility_thresh = visibility_thresh
        self.head = Direct3DHead(
            channels, points, x_scale, z_scale, num_classes)
        self.loss = Direct3DLoss(points, y_min, y_max, eos_coef)

    def forward(self, lane_representations, lane_points=None,
                lane_attributes=None, img_metas=None):
        outputs = self.head(lane_representations)
        if self.training:
            return self.loss(
                outputs, lane_points, lane_attributes, img_metas)
        return self.postprocess(outputs)

    def postprocess(self, outputs):
        object_score = outputs['object'].float().softmax(-1)[..., 0]
        class_score, category = outputs['category'].float().softmax(-1).max(-1)
        score = (object_score * class_score).sqrt()
        anchors = self.loss.y_anchors.detach().cpu().numpy()
        result_points, result_attributes, result_scores = [], [], []
        for sample in range(len(object_score)):
            points, attributes, scores = [], [], []
            kept_queries = torch.where(
                object_score[sample] >= self.score_thresh)[0]
            for query in kept_queries:
                visible = (
                    outputs['visibility'][sample, query].float().sigmoid() >=
                    self.visibility_thresh)
                if visible.sum() < 2:
                    continue
                visible_numpy = visible.detach().cpu().numpy()
                xz = outputs['coordinates'][sample, query, visible].float(
                    ).detach().cpu().numpy()
                points.append(np.column_stack((
                    xz[:, 0], anchors[visible_numpy], xz[:, 1])))
                attributes.append(int(category[sample, query]))
                scores.append(float(score[sample, query]))
            result_points.append(points)
            result_attributes.append(attributes)
            result_scores.append(scores)
        return {
            'lane_points': result_points,
            'lane_attris': result_attributes,
            'lane_scores': result_scores,
            'lane_points_frame': 'ego',
        }

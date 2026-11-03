import torch
import torch.nn as nn
import torch.nn.functional as F

from ..cond_lstr_vote_3d.cond_lstr_vote_3d import CtnetHead, DynamicMaskHead
from ..cond_lstr_vote_3d.loss import CondLSTRVote3DLoss
from ..cond_lstr_vote_3d.postprocess import CondLSTRVote3DPost
from ..cond_lstr_vote_3d.utils import cal_num_params


class CondLSTRVote2D(nn.Module):
    """Image-view voting head with per-lane heat maps and x/y offsets."""

    def __init__(
        self,
        in_channels,
        num_classes,
        head_layers=1,
        disable_coords=False,
        branch_channels=64,
        min_points=5,
        line_width=16,
        score_thresh=0.7,
        eos_coef=0.4,
        mask_downscale=4,
        with_smooth=False,
    ):
        super().__init__()
        self.min_points = min_points
        self.line_width = line_width
        self.mask_downscale = mask_downscale

        mask_weight_nums, mask_bias_nums = cal_num_params(
            head_layers,
            disable_coords,
            in_channels[0],
            branch_channels,
            out_channels=1,
        )
        reg_weight_nums, reg_bias_nums = cal_num_params(
            head_layers,
            disable_coords,
            in_channels[0],
            branch_channels,
            out_channels=2,
        )
        self.num_mask_params = sum(mask_weight_nums) + sum(mask_bias_nums)
        self.num_reg_params = sum(reg_weight_nums) + sum(reg_bias_nums)

        self.mask_head = DynamicMaskHead(
            head_layers,
            in_channels[0],
            branch_channels,
            1,
            mask_weight_nums,
            mask_bias_nums,
            disable_coords=disable_coords,
            out_channels=1,
        )
        self.reg_head = DynamicMaskHead(
            head_layers,
            in_channels[0],
            branch_channels,
            1,
            reg_weight_nums,
            reg_bias_nums,
            disable_coords=disable_coords,
            out_channels=2,
        )
        self.parameter_head = CtnetHead(
            {
                'logits_obj': 2,
                'logits_cls': num_classes,
                'pa_msk_img': self.num_mask_params,
                'pa_reg_img': self.num_reg_params,
            },
            in_channels=in_channels[1],
            head_channels=branch_channels,
        )
        weights = {
            'obj_weight': 5.0,
            'cls_weight': 1.0,
            'msk_weight': 1.0,
            'reg_weight': 1.0,
        }
        self.loss = CondLSTRVote3DLoss(
            min_points=min_points,
            line_width=line_width,
            weight_dict=weights,
            eos_coef=eos_coef,
            with_2d=False,
        )
        self.postprocess = CondLSTRVote3DPost(
            min_points=min_points,
            line_width=line_width,
            score_thresh=score_thresh,
            mask_downscale=mask_downscale,
            with_smooth=with_smooth,
            with_2d=False,
        )

    @staticmethod
    def _image_targets(gt_masks):
        targets = []
        for mask in gt_masks:
            if mask.ndim != 3:
                raise ValueError(
                    f'Expected image masks with shape (M,H,W), got {tuple(mask.shape)}.')
            mask = mask.float()
            targets.append(torch.stack((mask, torch.zeros_like(mask)), dim=1))
        return targets

    @staticmethod
    def _image_metas(img_metas):
        metas = []
        for meta in img_metas:
            meta = dict(meta)
            meta['bev_shape'] = tuple(meta['input_shape'][:2])
            metas.append(meta)
        return metas

    @staticmethod
    def _pad_height(regressions):
        zeros = torch.zeros_like(regressions[:, :, :1])
        return torch.cat((regressions, zeros), dim=2)

    def _forward(self, image_feature, lane_representations, image_shape):
        batch_size, num_queries = lane_representations.shape[:2]
        parameters = self.parameter_head(lane_representations)
        masks = self.mask_head(
            image_feature, parameters['pa_msk_img'], is_mask=True)
        regressions = self.reg_head(
            image_feature, parameters['pa_reg_img'], is_mask=False)
        output_shape = (
            int(image_shape[0] // self.mask_downscale),
            int(image_shape[1] // self.mask_downscale),
        )
        masks = F.interpolate(
            masks, size=output_shape, mode='bilinear', align_corners=True)
        regressions = F.interpolate(
            regressions, size=output_shape, mode='bilinear', align_corners=True)
        regressions = regressions.view(
            batch_size, num_queries, 2, *output_shape)
        return (
            parameters['logits_obj'],
            parameters['logits_cls'],
            masks,
            self._pad_height(regressions),
        )

    def forward_raw(self, image_features, lane_representations, image_shape):
        if isinstance(lane_representations, (list, tuple)):
            if self.training:
                return tuple(zip(*[
                    self._forward(feature, lanes, image_shape)
                    for feature, lanes in zip(image_features, lane_representations)
                ]))
            return self._forward(
                image_features[-1], lane_representations[-1], image_shape)
        return self._forward(image_features, lane_representations, image_shape)

    def forward(
        self,
        image_features,
        lane_representations,
        img_metas,
        gt_masks=None,
        gt_labels=None,
    ):
        image_shape = img_metas[0]['input_shape']
        logits_obj, logits_cls, masks, regressions = self.forward_raw(
            image_features, lane_representations, image_shape)
        metas = self._image_metas(img_metas)
        if self.training:
            targets = self._image_targets(gt_masks)
            empty_image_outputs = (
                [None] * len(logits_obj)
                if isinstance(logits_obj, (list, tuple)) else None
            )
            loss_obj, loss_cls, loss_msk, loss_reg = self.loss(
                logits_obj,
                logits_cls,
                masks,
                regressions,
                empty_image_outputs,
                empty_image_outputs,
                targets,
                None,
                gt_labels,
                metas,
            )
            return {
                'obj': loss_obj,
                'cls': loss_cls,
                'msk': loss_msk,
                'reg': loss_reg,
            }

        lane_points, lane_attris, lane_scores = self.postprocess(
            logits_obj,
            logits_cls,
            masks,
            regressions,
            None,
            None,
            metas,
        )
        image_points = []
        for points_per_image in lane_points:
            image_points.append([points[0][:, :2] for points in points_per_image])
        return {
            'lane_points': image_points,
            'lane_attris': lane_attris,
            'lane_scores': lane_scores,
        }

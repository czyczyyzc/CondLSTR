import torch
import torch.nn as nn
import torch.nn.functional as F

from modeling.models import backbones, detectors


class CondLSTR2DRes101(nn.Module):
    def __init__(self, num_classes=21, norm_layer=nn.BatchNorm2d, **kwargs):
        super().__init__()
        num_queries = kwargs.get('num_queries', 80)
        self.img_backbone = backbones.create(
            name='STDCNet',
            backbone='ResNet101',
            pretrained=False,
            norm_layer=norm_layer,
            use_checkpoint=False,
        )
        self.det_backbone = backbones.create(
            name='Transformer',
            in_channels=256,
            src_shape=(40, 100),
            tgt_shape=(num_queries, 1),
            d_model=256,
            n_heads=8,
            num_encoder_layers=2,
            num_decoder_layers=4,
            dim_feedforward=1024,
            dropout=0.1,
            activation='relu',
            normalize_before=False,
            return_intermediate_dec=True,
            src_pos_encode='sine',
            tgt_pos_encode='learned',
            use_fix_encode=False,
            use_checkpoint=True,
            src_down_scale=None,
            mem_down_scale=None,
        )
        self.detector = detectors.create(
            name='CondLSTRVote2D',
            in_channels=(256, 256),
            num_classes=num_classes,
            head_layers=1,
            disable_coords=True,
            branch_channels=256,
            min_points=2,
            line_width=16,
            score_thresh=0.7,
            eos_coef=0.4,
            mask_downscale=4,
            with_smooth=False,
        )
        self.num_classes = num_classes

    def get_param_groups(self, lr, weight_decay=None):
        exclude = lambda n, p: (
            p.ndim < 2 or 'bn' in n or 'ln' in n or 'norm' in n or
            'bias' in n or 'embed' in n)
        parameters = [
            (name, parameter)
            for name, parameter in self.named_parameters()
            if 'img_backbone' not in name and parameter.requires_grad
        ]
        groups = [
            {
                'params': [p for n, p in parameters if exclude(n, p)],
                'lr': lr,
                'weight_decay': 0.0,
            },
            {
                'params': [p for n, p in parameters if not exclude(n, p)],
                'lr': lr,
                'weight_decay': weight_decay,
            },
        ]
        groups.extend(self.img_backbone.get_param_groups(lr, weight_decay))
        return groups

    def forward(self, data_dict):
        image = data_dict['img']
        img_metas = data_dict['img_metas']
        img_masks = data_dict['img_mask'] if self.training else None
        lane_attris = data_dict.get('lane_attris', None) if self.training else None

        batch_size, _, height, width = image.shape
        padding_mask = torch.ones(
            (batch_size, height, width), dtype=torch.bool, device=image.device)
        for index, img_meta in enumerate(img_metas):
            image_height, image_width = img_meta['img_shape'][:2]
            padding_mask[index, :image_height, :image_width] = False
            img_meta.update(input_shape=image.shape[-2:])

        image_feature = self.img_backbone(image)
        source_mask = F.interpolate(
            padding_mask[:, None].float(),
            size=image_feature.shape[-2:],
            mode='nearest')[:, 0].bool()
        encoder_output = self.det_backbone.forward_encoder(
            image_feature, source_mask)
        decoder_output = self.det_backbone.forward_decoder(encoder_output)[0]
        encoded_feature = encoder_output[0].view(
            *image_feature[-1].shape[-2:], batch_size, -1
        ).permute(2, 3, 0, 1).contiguous()
        lane_representations = [
            feature.squeeze(-1).transpose(1, 2) for feature in decoder_output
        ]
        image_features = [encoded_feature] * len(lane_representations)
        return self.detector(
            image_features,
            lane_representations,
            img_metas,
            img_masks,
            lane_attris,
        )

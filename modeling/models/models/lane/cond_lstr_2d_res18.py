import torch
import torch.nn as nn
import torch.nn.functional as F
from modeling.models import backbones, detectors


class CondLSTR2DRes18(nn.Module):

    def __init__(self, num_classes=21, norm_layer=nn.BatchNorm2d, **kwargs):
        super(CondLSTR2DRes18, self).__init__()
        num_queries = kwargs.get('num_queries', 80)
        norm_cfg = dict(type='SyncBN', requires_grad=True) if norm_layer == nn.SyncBatchNorm \
            else dict(type='BN', requires_grad=True)

        img_backbone = dict(
            name='STDCNet',
            backbone='ResNet18',
            pretrained=False,
            norm_layer=norm_layer,
            use_checkpoint=False,
        )
        det_backbone = dict(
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
        detector = dict(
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
            with_smooth=False
        )
        self.img_backbone = backbones.create(**img_backbone)
        self.det_backbone = backbones.create(**det_backbone)
        self.detector = detectors.create(**detector)
        self.num_classes = num_classes
        self.init_weights()

    def init_weights(self):
        return

    def get_param_groups(self, lr, weight_decay=None):
        exclude = lambda n, p: p.ndim < 2 or 'bn' in n or 'ln' in n or 'norm' in n or 'bias' in n
        include = lambda n, p: not exclude(n, p)

        named_parameters = [(n, p) for n, p in self.named_parameters() if 'img_backbone' not in n and p.requires_grad]
        gain_or_bias_params = [p for n, p in named_parameters if exclude(n, p) and p.requires_grad]
        rest_params = [p for n, p in named_parameters if include(n, p) and p.requires_grad]

        param_groups = [
            {'params': gain_or_bias_params, 'lr': lr, 'weight_decay': 0.},
            {'params': rest_params, 'lr': lr, 'weight_decay': weight_decay},
        ]
        param_groups.extend(self.img_backbone.get_param_groups(lr, weight_decay))
        return param_groups

    def forward(self, data_dict):
        img, img_metas = data_dict['img'], data_dict['img_metas']
        img_mask = data_dict['img_mask'] if self.training else None
        lane_attris = data_dict.get('lane_attris', None) if self.training else None

        B, C, H, W = img.size()
        pad_mask = torch.ones((B, H, W), dtype=torch.bool, device=img.device)
        for i, img_meta in enumerate(img_metas):
            h, w = img_meta['img_shape'][:2]
            pad_mask[i, :h, :w] = False

        input_shape = img.shape[-2:]
        # update real input shape of each single img
        for img_meta in img_metas:
            img_meta.update(input_shape=input_shape)

        img_feat = self.img_backbone(img)
        src_mask = F.interpolate(pad_mask[:, None].float(), size=img_feat.shape[-2:], mode='nearest')[:, 0].bool()

        enc_outs = self.det_backbone.forward_encoder(img_feat, src_mask)
        det_feat = self.det_backbone.forward_decoder(enc_outs)[0]

        enc_feat = enc_outs[0].view(*img_feat[-1].shape[-2:], B, -1).permute(2, 3, 0, 1).contiguous()
        det_feat = [x.squeeze(-1).transpose(1, 2) for x in det_feat]

        f_mask = [enc_feat] * len(det_feat)
        ret_dict = self.detector(f_mask, det_feat, img_metas, img_mask, lane_attris)
        return ret_dict

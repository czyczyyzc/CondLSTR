import torch
import torch.nn as nn
import torch.nn.functional as F

from modeling.models import backbones, detectors
from modeling.models.backbones.transformer.transformer import (
    TransformerEncoder,
    TransformerEncoderLayer,
)
from utils.serialization import load_checkpoint

from .utils import PositionEmbeddingProj


class CondLSTR3DRes34Direct(nn.Module):
    representation_prefixes = (
        'img_backbone.',
        'det_backbone.image_encoder.',
        'det_backbone.lane_decoder.',
        'det_backbone.lane_query_embed.',
        'det_backbone.src_input_proj.',
        'pos_embedding.',
        'bev_feature',
    )

    def __init__(self, num_classes=21, use_checkpoint=False,
                 distributed=False, **kwargs):
        super().__init__()
        norm_layer = nn.SyncBatchNorm if distributed else nn.BatchNorm2d
        num_queries = kwargs.get('num_queries', 80)
        score_thresh = kwargs.get('score_thresh', 0.7)

        self.img_backbone = backbones.create(
            name='STDCNet',
            backbone='ResNet34',
            pretrained=False,
            norm_layer=norm_layer,
            use_checkpoint=False,
        )
        self.det_backbone = backbones.create(
            name='SwapTransformer',
            in_channels=256,
            src_shape=None,
            tgt_shape=None,
            d_model=256,
            n_heads=8,
            num_memory_embeds=num_queries,
            num_encoder_layers=2,
            num_lane_decoder_layers=4,
            num_bev_decoder_layers=4,
            dim_feedforward=1024,
            dropout=0.1,
            activation='relu',
            normalize_before=False,
            return_intermediate_dec=True,
            src_pos_encode='none',
            tgt_pos_encode='none',
            use_fix_encode=False,
            use_input_proj=False,
            use_checkpoint=use_checkpoint,
        )
        self.det_backbone.bev_decoder = None

        direct_layer = TransformerEncoderLayer(
            256, 8, 1024, 0.1, 'relu', False, use_checkpoint,
            src_down_scale=None)
        self.direct_decoder = TransformerEncoder(
            direct_layer, 4, norm=None)
        self.detector = detectors.create(
            name='CondLSTRDirect3D',
            channels=256,
            num_classes=num_classes,
            points=50,
            y_min=3.0,
            y_max=103.0,
            x_scale=10.0,
            z_scale=5.0,
            score_thresh=score_thresh,
            visibility_thresh=0.5,
            eos_coef=0.4,
        )
        self.pos_embedding = PositionEmbeddingProj(
            embed_dim=256,
            x_bound=[-10, 10, 0.625],
            y_bound=[3, 103, 2.0],
            z_bound=[-5, 5, 0.2],
            d_bound=[0, 100, 2.0],
            LID=True,
        )
        self.bev_feature = nn.Parameter(torch.randn((1, 256, 50, 32)))
        nn.init.normal_(self.bev_feature)
        self.num_queries = num_queries
        self._representation_loaded = False

        representation_checkpoint = kwargs.get(
            'representation_checkpoint', None)
        if representation_checkpoint:
            self.load_representation(representation_checkpoint)
        self.freeze_representation()

    def load_representation(self, checkpoint_path):
        checkpoint = load_checkpoint(checkpoint_path)
        state_dict = checkpoint.get('state_dict', checkpoint)
        state_dict = {
            key.removeprefix('module.'): value
            for key, value in state_dict.items()
        }
        own_state = self.state_dict()
        expected = {
            key for key in own_state
            if key.startswith(self.representation_prefixes)
        }
        selected = {
            key: value for key, value in state_dict.items()
            if key in expected
        }
        missing = sorted(expected - selected.keys())
        shape_errors = sorted(
            key for key, value in selected.items()
            if value.shape != own_state[key].shape)
        if missing or shape_errors:
            raise ValueError(
                'The representation checkpoint is incompatible with the '
                f'direct model: missing={missing}, shape={shape_errors}.')
        self.load_state_dict(selected, strict=False)
        self._representation_loaded = True

    def freeze_representation(self):
        for name, parameter in self.named_parameters():
            if name.startswith(self.representation_prefixes):
                parameter.requires_grad_(False)
        self._set_representation_eval()

    def _set_representation_eval(self):
        self.img_backbone.eval()
        self.det_backbone.image_encoder.eval()
        self.det_backbone.lane_decoder.eval()
        self.pos_embedding.eval()

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self._set_representation_eval()
        return self

    def get_param_groups(self, lr, weight_decay=None):
        parameters = [
            parameter for parameter in self.parameters()
            if parameter.requires_grad
        ]
        return [{
            'params': parameters,
            'lr': lr,
            'weight_decay': weight_decay,
        }]

    def forward(self, data_dict):
        image = data_dict['img']
        img_metas = data_dict['img_metas']
        depth_prior = data_dict['depth_prior']
        batch_size, _, height, width = image.shape
        padding_mask = torch.ones(
            (batch_size, height, width), dtype=torch.bool,
            device=image.device)
        for index, img_meta in enumerate(img_metas):
            img_meta.update({'input_shape': image.shape[-2:]})
            image_height, image_width = img_meta['img_shape'][:2]
            padding_mask[index, :image_height, :image_width] = False

        with torch.no_grad():
            image_feature = self.img_backbone(image)
            bev_feature = self.bev_feature.repeat(batch_size, 1, 1, 1)
            _, image_position = self.pos_embedding(
                bev_feature, image_feature, depth_prior, img_metas)
            padding_mask = F.interpolate(
                padding_mask[:, None].float(),
                size=image_feature.shape[-2:],
                mode='nearest')[:, 0].bool()
            _, lane_representations = self.det_backbone.forward_lane(
                image_feature, src_mask=padding_mask,
                src_pos_embed=image_position)

        lane_position = self.det_backbone.lane_query_embed.weight[
            :self.num_queries].unsqueeze(1).repeat(1, batch_size, 1)
        direct_representation = self.direct_decoder(
            lane_representations[-1],
            src_pos_embed=lane_position,
            src_shape=(None, self.num_queries, 1),
        ).transpose(0, 1).contiguous()
        return self.detector(
            direct_representation,
            data_dict.get('lane_points'),
            data_dict.get('lane_attris'),
            img_metas,
        )

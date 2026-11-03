import torch
from torch import nn

from .position_encoding import PositionEmbeddingSine
from .position_encoding import PositionEmbeddingLearnedV2 as PositionEmbeddingLearned
from ..transformer.transformer import (
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoder,
    TransformerEncoderLayer,
)


class SwapTransformer(nn.Module):
    """Lane-level image-to-BEV transformer with 2/4/4 stages by default."""

    def __init__(
        self,
        in_channels,
        src_shape=None,
        tgt_shape=(32, 32),
        d_model=512,
        n_heads=8,
        num_memory_embeds=80,
        num_encoder_layers=2,
        num_lane_decoder_layers=4,
        num_bev_decoder_layers=4,
        dim_feedforward=2048,
        dropout=0.1,
        activation='relu',
        normalize_before=False,
        return_intermediate_dec=True,
        src_pos_encode='sine',
        tgt_pos_encode='learned',
        src_cam_encode=False,
        tgt_cam_encode=False,
        use_fix_encode=False,
        use_input_proj=True,
        use_checkpoint=False,
    ):
        super().__init__()
        if isinstance(in_channels, int):
            in_channels = [in_channels]
        if use_input_proj:
            self.src_input_proj = nn.Conv2d(in_channels[0], d_model, kernel_size=1)
            self.tgt_input_proj = (
                nn.Conv2d(in_channels[1], d_model, kernel_size=1)
                if len(in_channels) >= 2 else nn.Identity()
            )
        else:
            self.src_input_proj = nn.Identity()
            self.tgt_input_proj = nn.Identity()

        image_encoder_layer = TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward, dropout, activation,
            normalize_before, use_checkpoint, src_down_scale=None)
        image_encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.image_encoder = TransformerEncoder(
            image_encoder_layer, num_encoder_layers, image_encoder_norm)

        lane_decoder_layer = TransformerDecoderLayer(
            d_model, n_heads, dim_feedforward, dropout, activation,
            normalize_before, use_checkpoint, tgt_down_scale=None)
        self.lane_decoder = TransformerDecoder(
            lane_decoder_layer, num_lane_decoder_layers, nn.LayerNorm(d_model),
            return_intermediate=True)

        bev_decoder_layer = TransformerDecoderLayer(
            d_model, n_heads, dim_feedforward, dropout, activation,
            normalize_before, use_checkpoint, tgt_down_scale=None)
        self.bev_decoder = TransformerDecoder(
            bev_decoder_layer, num_bev_decoder_layers, nn.LayerNorm(d_model),
            return_intermediate=True)

        self.src_pos_embed = self._make_position_embedding(
            src_pos_encode, src_shape, d_model)
        self.tgt_pos_embed = self._make_position_embedding(
            tgt_pos_encode, tgt_shape, d_model)
        self.src_cam_embed = (
            nn.Embedding(src_shape[0], d_model) if src_cam_encode else None)
        self.tgt_cam_embed = (
            nn.Embedding(tgt_shape[0], d_model) if tgt_cam_encode else None)
        self.lane_query_embed = nn.Embedding(num_memory_embeds, d_model)

        self.src_shape = src_shape
        self.tgt_shape = tgt_shape
        self.src_pos_encode = src_pos_encode
        self.tgt_pos_encode = tgt_pos_encode
        self.use_fix_encode = use_fix_encode
        self.return_intermediate_dec = return_intermediate_dec
        self.num_encoder_layers = num_encoder_layers
        self.num_lane_decoder_layers = num_lane_decoder_layers
        self.num_bev_decoder_layers = num_bev_decoder_layers
        self.reset_parameters()

    @staticmethod
    def _make_position_embedding(kind, shape, d_model):
        if kind == 'sine':
            return PositionEmbeddingSine(d_model, normalize=True)
        if kind == 'learned':
            if shape is None:
                raise ValueError('A spatial shape is required for learned position embeddings.')
            return PositionEmbeddingLearned(shape[-2:], d_model)
        return None

    def reset_parameters(self):
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    @staticmethod
    def _flatten_spatial(feature):
        return feature.flatten(2).permute(2, 0, 1)

    @staticmethod
    def _restore_spatial(sequence, height, width):
        batch_size = sequence.size(1)
        return sequence.view(height, width, batch_size, -1).permute(
            2, 3, 0, 1).contiguous()

    def _position(self, module, kind, mask, feature):
        if module is None:
            return torch.zeros_like(feature)
        if kind == 'learned':
            height, width = feature.shape[-2:]
            position = module.pos_embed.weight
            return position.view(1, height, width, -1).permute(
                0, 3, 1, 2).repeat(feature.size(0), 1, 1, 1)
        return module(mask)

    def _encode_lanes(self, src, src_mask=None, src_pos_embed=None):
        if isinstance(src, (list, tuple)):
            src = src[-1]
        if isinstance(src_mask, (list, tuple)):
            src_mask = src_mask[-1]
        if src.ndim != 4:
            raise ValueError(
                f'SwapTransformer expects a 4D image feature, got {tuple(src.shape)}.')

        batch_size, _, image_height, image_width = src.shape
        src = self.src_input_proj(src)
        if src_mask is None:
            src_mask = torch.zeros(
                (batch_size, image_height, image_width),
                dtype=torch.bool, device=src.device)
        if src_pos_embed is None:
            src_pos_embed = self._position(
                self.src_pos_embed, self.src_pos_encode, src_mask, src)
        if self.src_cam_embed is not None:
            src_pos_embed = src_pos_embed + self.src_cam_embed.weight[:, :, None, None]

        image_sequence = self._flatten_spatial(src)
        image_position = self._flatten_spatial(src_pos_embed)
        image_padding_mask = src_mask.flatten(1)
        image_memory = self.image_encoder(
            image_sequence,
            src_key_padding_mask=image_padding_mask,
            src_pos_embed=image_position,
            src_shape=(None, image_height, image_width))

        lane_position = self.lane_query_embed.weight.unsqueeze(1).repeat(
            1, batch_size, 1)
        lane_queries = torch.zeros_like(lane_position)
        lane_representations = self.lane_decoder(
            lane_queries,
            image_memory,
            memory_key_padding_mask=image_padding_mask,
            tgt_pos_embed=lane_position,
            memory_pos_embed=image_position,
            tgt_shape=(None, self.lane_query_embed.num_embeddings, 1))
        return (
            src,
            batch_size,
            image_height,
            image_width,
            image_memory,
            image_position,
            image_padding_mask,
            lane_position,
            lane_representations,
        )

    def forward_lane(self, src, src_mask=None, src_pos_embed=None):
        encoded = self._encode_lanes(src, src_mask, src_pos_embed)
        _, _, image_height, image_width, image_memory, _, _, _, lanes = encoded
        image_feature = self._restore_spatial(
            image_memory, image_height, image_width)
        return image_feature, lanes

    def forward(
        self,
        src,
        tgt=None,
        src_mask=None,
        tgt_mask=None,
        src_pos_embed=None,
        tgt_pos_embed=None,
    ):
        (
            src,
            batch_size,
            image_height,
            image_width,
            image_memory,
            image_position,
            image_padding_mask,
            lane_position,
            lane_representations,
        ) = self._encode_lanes(src, src_mask, src_pos_embed)

        if tgt is not None:
            tgt = self.tgt_input_proj(tgt)
            bev_height, bev_width = tgt.shape[-2:]
        elif tgt_pos_embed is not None:
            bev_height, bev_width = tgt_pos_embed.shape[-2:]
        elif self.tgt_shape is not None:
            bev_height, bev_width = self.tgt_shape[-2:]
        else:
            raise ValueError('A BEV feature, position embedding, or target shape is required.')

        if tgt_mask is None:
            tgt_mask = torch.zeros(
                (batch_size, bev_height, bev_width),
                dtype=torch.bool, device=src.device)
        if tgt_pos_embed is None:
            reference = tgt
            if reference is None:
                reference = torch.zeros(
                    (batch_size, src.size(1), bev_height, bev_width),
                    dtype=src.dtype, device=src.device)
            tgt_pos_embed = self._position(
                self.tgt_pos_embed, self.tgt_pos_encode, tgt_mask, reference)
        if self.tgt_cam_embed is not None:
            tgt_pos_embed = tgt_pos_embed + self.tgt_cam_embed.weight[:, :, None, None]
        if tgt is None:
            tgt = torch.zeros_like(tgt_pos_embed)

        bev_representations = self.bev_decoder(
            self._flatten_spatial(tgt),
            lane_representations[-1],
            tgt_key_padding_mask=tgt_mask.flatten(1),
            tgt_pos_embed=self._flatten_spatial(tgt_pos_embed),
            memory_pos_embed=lane_position,
            tgt_shape=(None, bev_height, bev_width))

        image_feature = self._restore_spatial(
            image_memory, image_height, image_width)
        bev_features_all = [
            self._restore_spatial(feature, bev_height, bev_width)
            for feature in bev_representations
        ]
        num_stages = max(len(lane_representations), len(bev_features_all))
        image_features = [image_feature for _ in range(num_stages)]
        lane_features = [
            lane_representations[min(index, len(lane_representations) - 1)]
            for index in range(num_stages)
        ]
        bev_features = [
            bev_features_all[min(index, len(bev_features_all) - 1)]
            for index in range(num_stages)
        ]
        return image_features, bev_features, lane_features

# MoGe-2 (MIT, Copyright (c) Microsoft Corporation; notice in LICENSE beside this file), from
# moge/model/v2.py + moge/model/modules/{conv_stack,dinov2_encoder}.py at microsoft/MoGe 74fbce0.
# Changed for ComfyUi-MpiNodes (Mad Pony Interactive, 2026, Cubric Studio MPI-1793): only the
# surface-normal path is kept (encoder, neck, normal head and the mask head that marks where there is
# no surface; the point and scale heads are dropped and the shipped file carries none of their
# weights); masked pixels are painted facing the camera, not zeroed; the Hugging Face download, the hub
# loaders, ONNX mode and the training-only gradient-checkpointing wrappers are removed; weights load
# from a local state dict whose config rides in the file's metadata; the DINOv2 backbone is the one
# vendored for MoGe v1 (same network, same defaults).
import contextlib
import functools
import itertools
from typing import List, Literal, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dinov2.hub.backbones import dinov2_vitl14
from .geometry import normalized_view_plane_uv

BACKBONES = {"dinov2_vitl14": dinov2_vitl14}  # the encoder of the shipped moge-2-vitl-normal
CONVENTIONS = ["OpenGL (Y up)", "DirectX (Y down)"]
FACING = (0.0, 0.0, -1.0)  # OpenCV normal of a surface facing the camera: (0.5, 0.5, 1) in both colour codes


def normal_rgb(normal, convention=CONVENTIONS[0]):
    """[N, H, W, 3] unit normals, OpenCV camera space (x right, y down, z forward) -> [N, 3, H, W]
    colours in 0..1, the usual normal-map coding: red = right, blue = facing the camera, green =
    up (OpenGL: Blender, After Effects, Unity) or down (DirectX: Unreal)."""
    x, y, z = normal.unbind(-1)
    y = y if convention == CONVENTIONS[1] else -y
    return (torch.stack([x, y, -z], dim=1) * 0.5 + 0.5).clamp(0, 1)


def paint_unmasked(normal, surface):
    """[N, H, W, 3] normals, [N, H, W] bool (True = a real surface) -> the normals with every
    other pixel set to FACING, the one flat colour that stays still from frame to frame."""
    return torch.where(surface[..., None], normal, normal.new_tensor(FACING))


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = None, hidden_channels: int = None, kernel_size: int = 3,
                 padding_mode: str = "replicate", activation: Literal["relu", "leaky_relu", "silu", "elu"] = "relu",
                 in_norm: Literal["group_norm", "layer_norm", "instance_norm", "none"] = "layer_norm",
                 hidden_norm: Literal["group_norm", "layer_norm", "instance_norm"] = "group_norm"):
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels
        activation_cls = {"relu": nn.ReLU, "leaky_relu": functools.partial(nn.LeakyReLU, negative_slope=0.2),
                          "silu": nn.SiLU, "elu": nn.ELU}[activation]

        def norm(kind, ch):
            return (nn.GroupNorm(ch // 32, ch) if kind == "group_norm" else
                    nn.GroupNorm(1, ch) if kind == "layer_norm" else
                    nn.InstanceNorm2d(ch) if kind == "instance_norm" else nn.Identity())

        self.layers = nn.Sequential(
            norm(in_norm, in_channels),
            activation_cls(),
            nn.Conv2d(in_channels, hidden_channels, kernel_size=kernel_size, padding=kernel_size // 2, padding_mode=padding_mode),
            norm(hidden_norm, hidden_channels),
            activation_cls(),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2, padding_mode=padding_mode),
        )
        self.skip_connection = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        return self.layers(x) + self.skip_connection(x)


class Resampler(nn.Sequential):
    """The two upsamplers the shipped checkpoint uses (upstream has more types)."""

    def __init__(self, in_channels: int, out_channels: int, type_: Literal["bilinear", "conv_transpose"], scale_factor: int = 2):
        if type_ == "bilinear":
            nn.Sequential.__init__(self,
                nn.Upsample(scale_factor=scale_factor, mode="bilinear", align_corners=False),
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, padding_mode="replicate"))
        elif type_ == "conv_transpose":
            nn.Sequential.__init__(self,
                nn.ConvTranspose2d(in_channels, out_channels, kernel_size=scale_factor, stride=scale_factor),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, padding_mode="replicate"))
        else:
            raise ValueError(f"Unsupported resampler type: {type_}")


class ConvStack(nn.Module):
    def __init__(self, dim_in: List[Optional[int]], dim_res_blocks: List[int], dim_out: List[Optional[int]],
                 resamplers: Union[str, List], dim_times_res_block_hidden: int = 1, num_res_blocks: Union[int, List[int]] = 1,
                 res_block_in_norm: str = "layer_norm", res_block_hidden_norm: str = "group_norm",
                 activation: str = "relu", fp32_output_projection: bool = False):
        super().__init__()
        self.input_blocks = nn.ModuleList([
            nn.Conv2d(d_in, d_res, kernel_size=1) if d_in is not None else nn.Identity()
            for d_in, d_res in zip(dim_in if isinstance(dim_in, Sequence) else itertools.repeat(dim_in), dim_res_blocks)])
        self.resamplers = nn.ModuleList([
            Resampler(d_prev, d_next, scale_factor=2, type_=r)
            for d_prev, d_next, r in zip(dim_res_blocks[:-1], dim_res_blocks[1:],
                                         itertools.repeat(resamplers) if isinstance(resamplers, str) else resamplers)])
        self.res_blocks = nn.ModuleList([
            nn.Sequential(*(ResidualConvBlock(d, d, dim_times_res_block_hidden * d, activation=activation,
                                              in_norm=res_block_in_norm, hidden_norm=res_block_hidden_norm)
                            for _ in range(num_res_blocks[i] if isinstance(num_res_blocks, list) else num_res_blocks)))
            for i, d in enumerate(dim_res_blocks)])
        self.output_blocks = nn.ModuleList([
            nn.Conv2d(d_res, d_out, kernel_size=1) if d_out is not None else nn.Identity()
            for d_out, d_res in zip(dim_out if isinstance(dim_out, Sequence) else itertools.repeat(dim_out), dim_res_blocks)])
        self.fp32_output_projection = fp32_output_projection

    def forward(self, in_features: List[torch.Tensor]):
        out_features = []
        for i in range(len(self.res_blocks)):
            feature = self.input_blocks[i](in_features[i])
            x = feature if i == 0 else x + feature
            x = self.res_blocks[i](x)
            with (torch.autocast(device_type=x.device.type, dtype=torch.float32) if self.fp32_output_projection
                  else contextlib.nullcontext()):  # never enabled=False: that turns the caller's fp16 autocast off
                out_features.append(self.output_blocks[i](x))
            if i < len(self.res_blocks) - 1:
                x = self.resamplers[i](x)
        return out_features


class DINOv2Encoder(nn.Module):
    """DINOv2 features projected and summed over the chosen layers. Input is RGB in 0..1."""

    def __init__(self, backbone: str, intermediate_layers: Union[int, List[int]], dim_out: int):
        super().__init__()
        self.intermediate_layers = intermediate_layers
        self.backbone = BACKBONES[backbone]()
        self.dim_features = self.backbone.blocks[0].attn.qkv.in_features
        n = intermediate_layers if isinstance(intermediate_layers, int) else len(intermediate_layers)
        self.output_projections = nn.ModuleList([nn.Conv2d(self.dim_features, dim_out, kernel_size=1) for _ in range(n)])
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image, token_rows: int, token_cols: int):
        image_14 = F.interpolate(image, (token_rows * 14, token_cols * 14), mode="bilinear", align_corners=False, antialias=True)
        image_14 = (image_14 - self.image_mean) / self.image_std
        features = self.backbone.get_intermediate_layers(image_14, n=self.intermediate_layers, return_class_token=True)
        return torch.stack([proj(feat.permute(0, 2, 1).unflatten(2, (token_rows, token_cols)).contiguous())
                            for proj, (feat, _cls) in zip(self.output_projections, features)], dim=1).sum(dim=1)


class MoGe2Normal(nn.Module):
    """MoGe-2's encoder, neck, normal head and mask head: an image in, unit surface normals out, in
    OpenCV camera space (x right, y down, z forward, so a surface facing the camera has z < 0). Where
    the mask head finds no surface (sky, far haze) the normal is FACING: upstream zeroes those pixels,
    but its per-frame guess there wobbles on video and a zero is not a valid normal for compositing.
    A file saved without the mask head (moge2_vitl_normal.safetensors, before 2026-12-08) still loads
    and paints nothing."""

    KEEP = ("encoder.", "neck.", "normal_head.", "mask_head.")  # the state-dict prefixes the shipped file holds

    def __init__(self, encoder: dict, neck: dict, normal_head: dict, num_tokens_range: List[int] = (1200, 3600),
                 mask_head: Optional[dict] = None, **_unused_heads):
        super().__init__()
        self.num_tokens_range = list(num_tokens_range)
        self.encoder = DINOv2Encoder(**encoder)
        self.neck = ConvStack(**neck)
        self.normal_head = ConvStack(**normal_head)
        self.normal_head.fp32_output_projection = True
        self.mask_head = ConvStack(**mask_head) if mask_head else None

    @classmethod
    def from_state_dict(cls, sd, config):
        model = cls(**config)
        model.load_state_dict({k: v for k, v in sd.items() if k.startswith(cls.KEEP)}, strict=True)
        return model.train(False)

    def num_tokens(self, resolution_level: int = 9):
        lo, hi = self.num_tokens_range
        return int(lo + (resolution_level / 9) * (hi - lo))

    def forward(self, image, num_tokens: int):
        """image [B, 3, H, W] in 0..1 -> (normals [B, H, W, 3] unit length, unpainted; the chance each
        pixel is a real surface [B, H, W], or None for a file without the mask head)."""
        b, _, h, w = image.shape
        aspect = w / h
        base_h, base_w = round((num_tokens / aspect) ** 0.5), round((num_tokens * aspect) ** 0.5)
        features = [self.encoder(image, base_h, base_w), None, None, None, None]
        for level in range(5):
            uv = normalized_view_plane_uv(width=base_w * 2 ** level, height=base_h * 2 ** level, aspect_ratio=aspect,
                                          dtype=image.dtype, device=image.device)
            uv = uv.permute(2, 0, 1).unsqueeze(0).expand(b, -1, -1, -1)
            features[level] = uv if features[level] is None else torch.cat([features[level], uv], dim=1)
        features = self.neck(features)
        normal = F.interpolate(self.normal_head(features)[-1], (h, w), mode="bilinear", align_corners=False)
        normal = F.normalize(normal.permute(0, 2, 3, 1), dim=-1)
        if self.mask_head is None:
            return normal, None
        mask = F.interpolate(self.mask_head(features)[-1], (h, w), mode="bilinear", align_corners=False)
        return normal, mask.squeeze(1).sigmoid()

    @torch.inference_mode()
    def infer(self, image, resolution_level: int = 9, use_fp16: bool = True, prev_surface=None, follow: float = 1.0):
        """Upstream's `infer` for the normal alone: fp16 autocast, result in fp32, no-surface pixels
        painted FACING. -> (normals [B, H, W, 3], surface chance [B, H, W] or None). On video pass the
        previous frame's surface chance and follow < 1: the chance is blended over frames
        (follow * this frame + (1 - follow) * the last) so the painted sky's outline holds still where
        the mask head is unsure, at the cost of a few frames' lag after a cut."""
        with torch.autocast(device_type=image.device.type, dtype=torch.float16, enabled=use_fp16 and image.device.type == "cuda"):
            normal, surface = self.forward(image, self.num_tokens(resolution_level))
        normal = normal.float()
        if surface is None:
            return normal, None
        surface = surface.float()
        if prev_surface is not None:
            surface = follow * surface + (1 - follow) * prev_surface
        return paint_unmasked(normal, surface > 0.5), surface

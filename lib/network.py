from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn
from torch.cuda.amp import autocast

from core.extractor import UnetExtractor
from core.mc_stereo_human import MCStereoHuman
from core.utils.utils import bilinear_sampler
from lib.losses import sequence_loss
from lib.utils import depth2pc, flow2depth
from lib.voxel_gaussian import VoxelGaussianRegressor


class RASplatModel(nn.Module):


    def __init__(self, cfg, with_gaussian=False):
        super().__init__()
        self.cfg = cfg
        self.with_gaussian = with_gaussian
        self.train_iters = int(cfg.raft.train_iters)
        self.val_iters = int(cfg.raft.val_iters)

        self.img_encoder = UnetExtractor(
            in_channel=3,
            encoder_dim=cfg.raft.encoder_dims,
        )


        self.raft_stereo = MCStereoHuman(cfg.raft)

        self.freeze_stereo_frontend = (
            with_gaussian and bool(cfg.voxel_gs.freeze_stereo_frontend)
        )
        if with_gaussian:
            self.gs_parm_regresser = VoxelGaussianRegressor(
                cfg,
                rgb_dim=3,
                depth_dim=1,
            )

        if self.freeze_stereo_frontend:
            self._freeze_stereo()

    def _freeze_stereo(self):
        for module in (self.img_encoder, self.raft_stereo):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def _stereo_feature(self, pyramid):
        downsample = int(self.cfg.raft.feature_downsample)
        if downsample == 4:
            return pyramid[1]
        if downsample == 8:
            return pyramid[2]
        raise ValueError(f"Unsupported feature_downsample={downsample}; expected 4 or 8")

    def _stereo_context(self):
        return torch.no_grad() if self.freeze_stereo_frontend else nullcontext()

    @staticmethod
    def _flow_to_disparity(flow, view_data):
        principal_offset = view_data["ref_intr"][:, 0, 2] - view_data["intr"][:, 0, 2]
        return principal_offset[:, None, None, None] - flow

    @staticmethod
    def _sample_disparity(disparity, sample_x):
        batch, _, height, width = disparity.shape
        y, _ = torch.meshgrid(
            torch.arange(height, device=disparity.device, dtype=disparity.dtype),
            torch.arange(width, device=disparity.device, dtype=disparity.dtype),
            indexing="ij",
        )
        y = y.unsqueeze(0).expand(batch, -1, -1)
        coordinates = torch.stack([sample_x[:, 0], y], dim=-1)
        sampled = bilinear_sampler(disparity, coordinates)


        valid = torch.isfinite(sample_x) & (sample_x >= 0) & (sample_x <= width - 1)
        return sampled, valid

    def _left_right_consistency(self, left_flow, right_flow, data):


        left_disparity = self._flow_to_disparity(left_flow, data["lmain"])
        right_disparity = self._flow_to_disparity(right_flow, data["rmain"])

        x_left = torch.arange(
            left_disparity.shape[-1],
            device=left_disparity.device,
            dtype=left_disparity.dtype,
        )
        x_left = x_left.view(1, 1, 1, -1).expand_as(left_disparity)
        right_warped, left_valid = self._sample_disparity(
            right_disparity,
            x_left + left_flow,
        )
        left_error = (left_disparity + right_warped).abs()

        x_right = torch.arange(
            right_disparity.shape[-1],
            device=right_disparity.device,
            dtype=right_disparity.dtype,
        )
        x_right = x_right.view(1, 1, 1, -1).expand_as(right_disparity)
        left_warped, right_valid = self._sample_disparity(
            left_disparity,
            x_right + right_flow,
        )
        right_error = (right_disparity + left_warped).abs()

        invalid_error = float(self.cfg.raft.max_disp)


        left_error = torch.where(
            left_valid > 0.5,
            left_error,
            torch.full_like(left_error, invalid_error),
        )
        right_error = torch.where(
            right_valid > 0.5,
            right_error,
            torch.full_like(right_error, invalid_error),
        )
        return torch.cat(
            [
                left_error / (invalid_error + 1e-8),
                right_error / (invalid_error + 1e-8),
            ],
            dim=0,
        )

    @staticmethod
    def _resize_reliability(stereo_stats, size):
        return {
            name: F.interpolate(value, size=size, mode="bilinear", align_corners=False)
            for name, value in stereo_stats.items()
        }

    def _reliability_map(self, stereo_stats, left_flow, right_flow, data):

        stereo_stats = self._resize_reliability(stereo_stats, left_flow.shape[-2:])
        lr_error = self._left_right_consistency(left_flow, right_flow, data)
        return torch.cat(
            [
                stereo_stats["conf_main"],
                stereo_stats["margin_12"],
                stereo_stats["entropy"],
                stereo_stats["peak_count_eff"],
                lr_error,
            ],
            dim=1,
        )

    def forward(self, data, is_train=True):
        batch_size = data["lmain"]["img"].shape[0]
        if self.freeze_stereo_frontend:
            self._freeze_stereo()

        images = torch.cat([data["lmain"]["img"], data["rmain"]["img"]], dim=0)
        flow_gt = (
            torch.cat([data["lmain"]["flow"], data["rmain"]["flow"]], dim=0)
            if is_train
            else None
        )
        valid_gt = (
            torch.cat([data["lmain"]["valid"], data["rmain"]["valid"]], dim=0)
            if is_train
            else None
        )

        with self._stereo_context():
            with autocast(enabled=self.cfg.raft.mixed_precision):
                image_features = self.img_encoder(images)
                stereo_features = self._stereo_feature(image_features)

            if is_train:
                flow_predictions, stereo_stats = self.raft_stereo(
                    stereo_features,
                    iters=self.train_iters,
                    return_ambiguity=True,
                )
                flow_loss, metrics = sequence_loss(flow_predictions, flow_gt, valid_gt)
                final_flow = flow_predictions[-1]
            else:
                final_flow, stereo_stats = self.raft_stereo(
                    stereo_features,
                    iters=self.val_iters,
                    test_mode=True,
                    return_ambiguity=True,
                )
                flow_loss, metrics = None, None

        left_flow, right_flow = torch.split(final_flow, [batch_size, batch_size])
        if not self.with_gaussian:
            data["lmain"]["flow_pred"] = left_flow.detach()
            data["rmain"]["flow_pred"] = right_flow.detach()
            return data, flow_loss, metrics

        data["lmain"]["flow_pred"] = left_flow
        data["rmain"]["flow_pred"] = right_flow
        reliability = self._reliability_map(
            stereo_stats,
            left_flow,
            right_flow,
            data,
        )
        self._build_gaussians(images, image_features, data, batch_size, reliability)
        return data, flow_loss, metrics

    def _build_gaussians(self, images, image_features, data, batch_size, reliability):
        for view in ("lmain", "rmain"):
            inverse_depth = flow2depth(data[view])
            xyz = depth2pc(
                inverse_depth,
                data[view]["extr"],
                data[view]["intr"],
            )
            height, width = inverse_depth.shape[-2:]
            valid = torch.isfinite(inverse_depth) & (inverse_depth > 0.0)
            valid = valid & torch.isfinite(xyz).all(dim=-1).reshape(batch_size, 1, height, width)

            data[view]["depth"] = inverse_depth
            data[view]["xyz"] = xyz.view(batch_size, -1, 3)
            data[view]["xyz_map"] = (
                xyz.view(batch_size, height, width, 3)
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            data[view]["pts_valid"] = valid.view(batch_size, -1)
            data[view]["pts_valid_map"] = valid

        inverse_depth = torch.cat(
            [data["lmain"]["depth"], data["rmain"]["depth"]],
            dim=0,
        )
        xyz_map = torch.cat(
            [data["lmain"]["xyz_map"], data["rmain"]["xyz_map"]],
            dim=0,
        )
        valid_map = torch.cat(
            [data["lmain"]["pts_valid_map"], data["rmain"]["pts_valid_map"]],
            dim=0,
        )
        rotation, scale, opacity = self.gs_parm_regresser(
            images,
            inverse_depth,
            image_features,
            xyz_map,
            valid_map,
            reliability,
        )

        data["lmain"]["rot_maps"], data["rmain"]["rot_maps"] = torch.split(
            rotation,
            [batch_size, batch_size],
        )
        data["lmain"]["scale_maps"], data["rmain"]["scale_maps"] = torch.split(
            scale,
            [batch_size, batch_size],
        )
        data["lmain"]["opacity_maps"], data["rmain"]["opacity_maps"] = torch.split(
            opacity,
            [batch_size, batch_size],
        )


RtStereoHumanModel = RASplatModel

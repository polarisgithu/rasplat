import torch
from torch import nn
import torch.nn.functional as F
from core.extractor import UnetExtractor, ResidualBlock


class VoxelGaussianRegressor(nn.Module):


    def __init__(self, cfg, rgb_dim=3, depth_dim=1, norm_fn='group'):
        super().__init__()
        self.rgb_dims = cfg.raft.encoder_dims
        self.depth_dims = cfg.gsnet.encoder_dims
        self.decoder_dims = cfg.gsnet.decoder_dims
        self.head_dim = cfg.gsnet.parm_head_dim

        voxel_cfg = getattr(cfg, "voxel_gs", None)
        self.voxel_size = float(getattr(voxel_cfg, "voxel_size", 0.02))
        self.voxel_dim = int(getattr(voxel_cfg, "feature_dim", self.decoder_dims[1]))
        self.ambiguity_dim = int(getattr(voxel_cfg, "ambiguity_dim", 5))
        self.depth_encoder = UnetExtractor(in_channel=depth_dim, encoder_dim=self.depth_dims)

        self.decoder3 = nn.Sequential(
            ResidualBlock(self.rgb_dims[2] + self.depth_dims[2], self.decoder_dims[2], norm_fn=norm_fn),
            ResidualBlock(self.decoder_dims[2], self.decoder_dims[2], norm_fn=norm_fn)
        )

        self.decoder2 = nn.Sequential(
            ResidualBlock(self.rgb_dims[1] + self.depth_dims[1] + self.decoder_dims[2], self.decoder_dims[1], norm_fn=norm_fn),
            ResidualBlock(self.decoder_dims[1], self.decoder_dims[1], norm_fn=norm_fn)
        )

        self.decoder1 = nn.Sequential(
            ResidualBlock(self.rgb_dims[0] + self.depth_dims[0] + self.decoder_dims[1], self.decoder_dims[0], norm_fn=norm_fn),
            ResidualBlock(self.decoder_dims[0], self.decoder_dims[0], norm_fn=norm_fn)
        )

        voxel_in_dim = self.rgb_dims[1]
        self.voxel_in_proj = nn.Sequential(
            nn.Conv2d(voxel_in_dim, self.voxel_dim, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=max(1, self.voxel_dim // 8), num_channels=self.voxel_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.voxel_dim, self.voxel_dim, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.voxel_feat_mlp = nn.Sequential(
            nn.Linear(self.voxel_dim + 7 + self.ambiguity_dim, self.voxel_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.voxel_dim, self.voxel_dim),
            nn.ReLU(inplace=True),
        )
        self.voxel_refine_mlp = nn.Sequential(
            nn.Linear(self.voxel_dim * 2, self.voxel_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.voxel_dim, self.voxel_dim),
            nn.ReLU(inplace=True),
        )
        self.voxel_fuse2 = nn.Sequential(
            ResidualBlock(self.decoder_dims[1] + self.voxel_dim, self.decoder_dims[1], norm_fn=norm_fn),
            ResidualBlock(self.decoder_dims[1], self.decoder_dims[1], norm_fn=norm_fn),
        )

        self.up = nn.Upsample(scale_factor=2, mode="bilinear")
        self.out_conv = nn.Conv2d(self.decoder_dims[0] + rgb_dim + depth_dim, self.head_dim, kernel_size=3, padding=1)
        self.out_relu = nn.ReLU(inplace=True)

        self.rot_head = nn.Sequential(
            nn.Conv2d(self.head_dim, self.head_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.head_dim, 4, kernel_size=1),
        )
        self.scale_head = nn.Sequential(
            nn.Conv2d(self.head_dim, self.head_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.head_dim, 3, kernel_size=1),
            nn.Softplus(beta=100)
        )
        self.opacity_head = nn.Sequential(
            nn.Conv2d(self.head_dim, self.head_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.head_dim, 1, kernel_size=1),
            nn.Sigmoid()
        )

    @staticmethod
    def _scatter_mean(index, value, num_bins):
        out = value.new_zeros((num_bins, value.shape[-1]))
        out.index_add_(0, index, value)
        count = value.new_zeros((num_bins, 1))
        count.index_add_(0, index, torch.ones((value.shape[0], 1), device=value.device, dtype=value.dtype))
        return out / count.clamp_min(1.0), count

    def _build_voxel_map(self, pixel_feat, xyz_map, depth_map, valid_map, reliability_map=None):
        packed, _, height, width = pixel_feat.shape
        if packed % 2:
            raise ValueError("Expected [left batch, right batch] with 2B elements")
        batch = packed // 2
        voxel_map = pixel_feat.new_zeros((packed, self.voxel_dim, height, width))
        for scene in range(batch):
            ids = [scene, scene + batch]
            xyz = xyz_map[ids].permute(0, 2, 3, 1).reshape(-1, 3)
            depth = depth_map[ids].reshape(-1, 1)
            valid = (valid_map[ids].reshape(-1) > 0.5)
            valid = valid & torch.isfinite(xyz).all(-1) & torch.isfinite(depth[:, 0]) & (depth[:, 0] > 0)
            count = int(valid.sum())
            if not count:
                continue
            xyz = xyz[valid]
            depth = depth[valid]
            feat = pixel_feat[ids].permute(0, 2, 3, 1).reshape(-1, self.voxel_dim)[valid]
            reliability = (reliability_map[ids].permute(0, 2, 3, 1)
                           .reshape(-1, self.ambiguity_dim)[valid]
                           if reliability_map is not None else feat.new_zeros((count, self.ambiguity_dim)))

            origin = xyz.detach().amin(dim=0)
            coords = torch.floor((xyz.detach() - origin) / self.voxel_size).long()
            unique, inverse = torch.unique(coords, dim=0, return_inverse=True)
            n = unique.shape[0]
            feat_mean, counts = self._scatter_mean(inverse, feat, n)
            depth_mean, _ = self._scatter_mean(inverse, depth, n)
            depth_var, _ = self._scatter_mean(inverse, (depth - depth_mean[inverse]).square(), n)
            depth_std = (depth_var + 1e-8).sqrt()
            xyz_mean, _ = self._scatter_mean(inverse, xyz, n)
            xyz_var, _ = self._scatter_mean(inverse, (xyz - xyz_mean[inverse]).square().sum(-1, keepdim=True), n)
            xyz_std = (xyz_var + 1e-8).sqrt()
            rel_mean, _ = self._scatter_mean(inverse, reliability, n)
            geometry = torch.cat([depth_mean, depth_std, xyz_mean, xyz_std, counts.log1p()], dim=1)
            fine = self.voxel_feat_mlp(torch.cat([feat_mean, geometry, rel_mean], dim=1))
            _, coarse_index = torch.unique(unique // 2, dim=0, return_inverse=True)
            coarse, _ = self._scatter_mean(coarse_index, fine, int(coarse_index.max()) + 1)
            refined = self.voxel_refine_mlp(torch.cat([fine, coarse[coarse_index]], dim=1))
            points = feat.new_zeros((2 * height * width, self.voxel_dim))
            points[valid] = refined[inverse]
            paired = points.reshape(2, height, width, self.voxel_dim).permute(0, 3, 1, 2)
            voxel_map[scene] = paired[0]
            voxel_map[scene + batch] = paired[1]
        return voxel_map

    def forward(self, img, inverse_depth, img_feat, xyz, pts_valid, reliability=None):
        img_feat1, img_feat2, img_feat3 = img_feat
        depth_feat1, depth_feat2, depth_feat3 = self.depth_encoder(inverse_depth)

        feat3 = torch.concat([img_feat3, depth_feat3], dim=1)
        feat2 = torch.concat([img_feat2, depth_feat2], dim=1)
        feat1 = torch.concat([img_feat1, depth_feat1], dim=1)


        voxel_pixel_feat = F.interpolate(self.voxel_in_proj(img_feat2), size=xyz.shape[-2:],
                                         mode="bilinear", align_corners=False)
        valid = pts_valid & torch.isfinite(inverse_depth) & (inverse_depth > 0)
        metric_depth = torch.where(valid, inverse_depth.clamp_min(1e-8).reciprocal(),
                                   torch.zeros_like(inverse_depth))
        voxel_map = self._build_voxel_map(
            voxel_pixel_feat, xyz, metric_depth, valid, reliability
        )
        voxel_map = F.interpolate(voxel_map, size=feat2.shape[-2:], mode="bilinear", align_corners=False)

        up3 = self.decoder3(feat3)
        up3 = self.up(up3)
        up2 = self.decoder2(torch.cat([up3, feat2], dim=1))
        up2 = self.voxel_fuse2(torch.cat([up2, voxel_map], dim=1))
        up2 = self.up(up2)
        up1 = self.decoder1(torch.cat([up2, feat1], dim=1))

        up1 = self.up(up1)
        out = torch.cat([up1, img, inverse_depth], dim=1)
        out = self.out_conv(out)
        out = self.out_relu(out)

        rot_out = self.rot_head(out)
        rot_out = torch.nn.functional.normalize(rot_out, dim=1)

        scale_out = torch.clamp_max(self.scale_head(out), 0.01)
        opacity_out = self.opacity_head(out)

        return rot_out, scale_out, opacity_out

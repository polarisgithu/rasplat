import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast as autocast

from core.extractor import MultiBasicEncoder
from core.mc_corr import CorrBlock1D_Cost_Volume
from core.mc_submodule import UniformSampler, build_correlation_volume
from core.mc_update import BasicMultiUpdateBlock


class MCStereoHuman(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args

        self.max_disp = getattr(args, "max_disp", 512)
        self.K_value = getattr(args, "K_value", 3)
        self.feature_downsample = getattr(args, "feature_downsample", 2 ** args.n_downsample)
        feature_level = {2: 0, 4: 1, 8: 2}.get(int(self.feature_downsample))
        if feature_level is None:
            raise ValueError(f"Unsupported feature_downsample: {self.feature_downsample}")
        stereo_in_dim = args.encoder_dims[feature_level]
        stereo_work_dim = args.encoder_dims[2]

        context_dims = args.hidden_dims

        self.input_proj = nn.Identity() if stereo_in_dim == stereo_work_dim else nn.Conv2d(stereo_in_dim, stereo_work_dim, 1)
        self.cnet = MultiBasicEncoder(output_dim=[args.hidden_dims, context_dims], encoder_dim=args.encoder_dims)
        self.context_zqr_convs = nn.ModuleList([
            nn.Conv2d(context_dims[i], args.hidden_dims[i] * 3, 3, padding=3 // 2)
            for i in range(self.args.n_gru_layers)
        ])

        self.update_block_0 = BasicMultiUpdateBlock(
            self.args, hidden_dims=args.hidden_dims, cor_dim=12,
            disp_dim=self.K_value, K_value=self.K_value)
        self.update_block_1 = BasicMultiUpdateBlock(
            self.args, hidden_dims=args.hidden_dims, cor_dim=4,
            disp_dim=self.K_value, K_value=self.K_value)
        self.update_block_2 = BasicMultiUpdateBlock(
            self.args, hidden_dims=args.hidden_dims, cor_dim=2, disp_dim=1,
            K_value=1)
        self.uniform_sampler = UniformSampler()

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def upsample_disp(self, disp, mask):
        N, D, H, W = disp.shape
        factor = int(self.feature_downsample)
        mask = mask.view(N, 1, 9, factor, factor, H, W)
        mask = torch.softmax(mask, dim=2)

        up_disp = F.unfold(factor * disp, [3, 3], padding=1)
        up_disp = up_disp.view(N, D, 9, 1, 1, H, W)
        up_disp = torch.sum(mask * up_disp, dim=2)
        up_disp = up_disp.permute(0, 1, 4, 2, 5, 3)
        return up_disp.reshape(N, D, factor * H, factor * W)

    @staticmethod
    def _flip_x(x):
        return torch.flip(x, dims=[-1])


    def _disp_to_bidirectional_flow(self, disp):
        batch_size = disp.shape[0] // 2
        disp_l_flip, disp_r = torch.split(disp, [batch_size, batch_size], dim=0)
        flow_l = self._flip_x(disp_l_flip)
        flow_r = -disp_r
        return torch.cat((flow_l, flow_r), dim=0)

    def _map_to_bidirectional_order(self, value):
        batch_size = value.shape[0] // 2
        value_l_flip, value_r = torch.split(value, [batch_size, batch_size], dim=0)
        value_l = self._flip_x(value_l_flip)
        return torch.cat((value_l, value_r), dim=0)

    @staticmethod
    def _primary_disparity(prob, samples):


        index = prob.argmax(dim=1, keepdim=True)
        hard = torch.gather(samples, 1, index)
        soft = (prob * samples).sum(dim=1, keepdim=True)
        return hard.detach() + (soft - soft.detach())

    def _build_ambiguity_stats(self, prob, tau_prob=0.05, eps=1e-8):
        topk_prob, _ = torch.topk(prob, k=min(2, prob.shape[1]), dim=1)
        conf_main = topk_prob[:, 0:1]
        if prob.shape[1] > 1:
            margin_12 = conf_main - topk_prob[:, 1:2]
        else:
            margin_12 = torch.zeros_like(conf_main)

        entropy = -(prob * prob.clamp_min(eps).log()).sum(dim=1, keepdim=True)
        if prob.shape[1] > 1:
            entropy = entropy / math.log(float(prob.shape[1]))
        else:
            entropy = torch.zeros_like(conf_main)

        peak_count_eff = (prob > tau_prob).float().sum(dim=1, keepdim=True) / float(prob.shape[1])

        stats = {
            "conf_main": conf_main,
            "margin_12": margin_12,
            "entropy": entropy,
            "peak_count_eff": peak_count_eff,
        }
        return {key: self._map_to_bidirectional_order(value) for key, value in stats.items()}

    def forward(self, image_pair_feat, iters=12, test_mode=False, return_ambiguity=False):

        with autocast(enabled=self.args.mixed_precision):
            image_pair_feat = self.input_proj(image_pair_feat)
            *cnet_list, fmap1, fmap2 = self.cnet(image_pair_feat)
            batch_size = fmap1.shape[0]
            ref_fmap = torch.cat((self._flip_x(fmap1), fmap2), dim=0)
            tgt_fmap = torch.cat((self._flip_x(fmap2), fmap1), dim=0)

            net_list = [torch.tanh(x[0]) for x in cnet_list]
            inp_list = [torch.relu(x[1]) for x in cnet_list]
            net_list = [
                torch.cat((self._flip_x(item[:batch_size]), item[batch_size:]), dim=0)
                for item in net_list
            ]
            inp_list = [
                list(conv(i).split(split_size=conv.out_channels // 3, dim=1))
                for i, conv in zip(inp_list, self.context_zqr_convs)
            ]
            inp_list = [
                [
                    torch.cat((self._flip_x(item[:batch_size]), item[batch_size:]), dim=0)
                    for item in inp
                ]
                for inp in inp_list
            ]

        ref_fmap, tgt_fmap = ref_fmap.float(), tgt_fmap.float()
        max_disp_feat = max(1, int(self.max_disp) // int(self.feature_downsample))

        init_corr_volume = build_correlation_volume(ref_fmap, tgt_fmap, max_disp_feat)
        corr_fn = CorrBlock1D_Cost_Volume(init_corr_volume, num_levels=2)
        prob = F.softmax(init_corr_volume.squeeze(1), dim=1)
        _, disp_topk = torch.topk(prob, dim=1, k=self.K_value)

        disp_predictions = []
        context = net_list[0]
        final_ambiguity = None
        for itr in range(iters):
            disp_topk = disp_topk.detach().float()
            local_cost_list = []
            corr_list = []


            if itr < 6:
                rt = 12
            elif itr < 16:
                rt = 4
            else:
                rt = 2

            for k in range(disp_topk.shape[1]):
                disp = disp_topk[:, k, :, :].unsqueeze(dim=1)
                corr_pyramid = corr_fn(disp, rt)
                local_cost_list.append(corr_pyramid[0])
                corr_list.append(torch.cat(corr_pyramid, dim=1))

            local_cost = torch.cat(local_cost_list, dim=1)
            corr = torch.cat(corr_list, dim=1)
            with autocast(enabled=self.args.mixed_precision):
                if itr < 6:
                    net_list, up_mask, delta_local_cost = self.update_block_0(
                        net_list, inp_list, corr, disp_topk, context,
                        iter32=self.args.n_gru_layers == 3,
                        iter16=self.args.n_gru_layers >= 2)
                elif itr < 16:
                    net_list, up_mask, delta_local_cost = self.update_block_1(
                        net_list, inp_list, corr, disp_topk, context,
                        iter32=self.args.n_gru_layers == 3,
                        iter16=self.args.n_gru_layers >= 2)
                else:
                    net_list, up_mask, delta_local_cost = self.update_block_2(
                        net_list, inp_list, corr, disp_topk, context,
                        iter32=self.args.n_gru_layers == 3,
                        iter16=self.args.n_gru_layers >= 2)
                k_value = 1 if itr >= 15 else self.K_value

            local_cost = local_cost + delta_local_cost
            prob = F.softmax(local_cost, dim=1)
            disparity_samples_list = []
            for dk in range(disp_topk.shape[1]):
                disp_t = disp_topk[:, dk, :, :].unsqueeze(dim=1)
                d_samples = self.uniform_sampler(disp_t - rt, disp_t + rt, 2 * rt + 1)
                disparity_samples_list.append(d_samples)

            disparity_samples = torch.cat(disparity_samples_list, dim=1)
            disp = self._primary_disparity(prob, disparity_samples)
            _, disp_topk_index = torch.topk(prob, dim=1, k=k_value)
            disp_topk = torch.gather(disparity_samples, 1, disp_topk_index)
            if return_ambiguity and itr == iters - 1:
                final_ambiguity = self._build_ambiguity_stats(prob)

            if test_mode and itr < iters - 1:
                continue

            if up_mask is None:
                factor = int(self.feature_downsample)
                disp_up = factor * F.interpolate(disp, scale_factor=factor, mode="bilinear", align_corners=True)
            else:
                disp_up = self.upsample_disp(disp, up_mask)
            disp_predictions.append(self._disp_to_bidirectional_flow(disp_up))

        if test_mode:
            return (disp_predictions[-1], final_ambiguity) if return_ambiguity else disp_predictions[-1]
        return (disp_predictions, final_ambiguity) if return_ambiguity else disp_predictions

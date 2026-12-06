import torch
import torch.nn as nn


def correlation(fea1, fea2):
    cost = torch.mean(fea1 * fea2, dim=1, keepdim=True)
    return cost


def build_correlation_volume(refimg_fea, targetimg_fea, maxdisp):
    B, C, H, W = refimg_fea.shape
    volume = refimg_fea.new_zeros([B, 1, maxdisp, H, W])
    for i in range(maxdisp):
        if i > 0:
            volume[:, :, i, :, i:] = correlation(refimg_fea[:, :, :, i:], targetimg_fea[:, :, :, :-i])
        else:
            volume[:, :, i, :, :] = correlation(refimg_fea, targetimg_fea)
    volume = volume.contiguous()
    return volume


class UniformSampler(nn.Module):
    def __init__(self):
        super(UniformSampler, self).__init__()

    def forward(self, min_disparity, max_disparity, number_of_samples=10):


        device = min_disparity.device
        multiplier = (max_disparity - min_disparity) / (number_of_samples - 1)
        range_multiplier = torch.arange(0, number_of_samples, 1, device=device).view(number_of_samples, 1, 1)
        sampled_disparities = min_disparity + multiplier * range_multiplier
        return sampled_disparities

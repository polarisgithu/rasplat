import torch

from gaussian_renderer import render


SOURCE_VIEWS = ("lmain", "rmain")


def render_novel_view(data, background):

    batch_size = data["lmain"]["img"].shape[0]
    rendered = []

    for batch_index in range(batch_size):
        means, colors, rotations, scales, opacities = [], [], [], [], []
        for view in SOURCE_VIEWS:
            valid = data[view]["pts_valid"][batch_index]
            means.append(data[view]["xyz"][batch_index][valid].view(-1, 3))
            colors.append(
                data[view]["img"][batch_index]
                .permute(1, 2, 0)
                .reshape(-1, 3)[valid]
            )
            rotations.append(
                data[view]["rot_maps"][batch_index]
                .permute(1, 2, 0)
                .reshape(-1, 4)[valid]
            )
            scales.append(
                data[view]["scale_maps"][batch_index]
                .permute(1, 2, 0)
                .reshape(-1, 3)[valid]
            )
            opacities.append(
                data[view]["opacity_maps"][batch_index]
                .permute(1, 2, 0)
                .reshape(-1, 1)[valid]
            )

        rendered_image = render(
            data=data,
            idx=batch_index,
            pts_xyz=torch.cat(means, dim=0),
            pts_rgb=torch.cat(colors, dim=0) * 0.5 + 0.5,
            rotations=torch.cat(rotations, dim=0),
            scales=torch.cat(scales, dim=0),
            opacity=torch.cat(opacities, dim=0),
            bg_color=background,
        )
        rendered.append(rendered_image.unsqueeze(0))

    data["novel_view"]["img_pred"] = torch.cat(rendered, dim=0)
    return data


pts2render = render_novel_view

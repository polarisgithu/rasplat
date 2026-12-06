import argparse
import logging
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import RASplatConfig
from lib.experiment import (
    ScalarLogger,
    load_checkpoint,
    move_to_device,
    prepare_run,
    save_checkpoint,
)
from lib.human_loader import StereoHumanDataset
from lib.losses import l1_loss, psnr, ssim
from lib.network import RASplatModel
from lib.rendering import render_novel_view


VOXEL_PARAMETER_PREFIXES = (
    "gs_parm_regresser.voxel_in_proj",
    "gs_parm_regresser.voxel_feat_mlp",
    "gs_parm_regresser.voxel_refine_mlp",
    "gs_parm_regresser.voxel_fuse2",
)


def validate_config(cfg):
    data_root = Path(cfg.dataset.data_root)
    if not cfg.dataset.data_root or str(data_root).startswith("/path/to/"):
        raise ValueError(
            "Set dataset.data_root in config/stage2.yaml before training."
        )
    missing = [
        str(data_root / split)
        for split in ("train", "val")
        if not (data_root / split / "img").is_dir()
    ]
    if missing:
        raise FileNotFoundError(
            "Dataset is missing required split directories: " + ", ".join(missing)
        )
    if not cfg.restore_ckpt and not cfg.stage1_ckpt:
        raise ValueError(
            "Set stage1_ckpt in config/stage2.yaml, or restore_ckpt when resuming."
        )


class Stage2Trainer:


    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device("cuda")
        self.model = RASplatModel(cfg, with_gaussian=True).to(self.device)

        self.train_set = StereoHumanDataset(cfg.dataset, phase="train")
        self.val_set = StereoHumanDataset(cfg.dataset, phase="val")
        self.train_loader = DataLoader(
            self.train_set,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )
        self.val_loader = DataLoader(
            self.val_set,
            batch_size=1,
            shuffle=False,
            num_workers=max(1, cfg.num_workers // 2),
            pin_memory=True,
        )
        self.train_iterator = iter(self.train_loader)

        self.optimizer, max_lrs = self._build_optimizer()
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=max_lrs,
            total_steps=cfg.num_steps + 100,
            pct_start=0.01,
            cycle_momentum=False,
            anneal_strategy="linear",
        )
        self.scaler = GradScaler(enabled=cfg.raft.mixed_precision)
        self.logger = ScalarLogger(self.scheduler, cfg.record)
        self.start_step = 0

        if cfg.restore_ckpt:
            self.start_step = load_checkpoint(
                cfg.restore_ckpt,
                self.model,
                self.device,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
            )
            self.logger.total_steps = self.start_step
        elif cfg.stage1_ckpt:
            load_checkpoint(
                cfg.stage1_ckpt,
                self.model,
                self.device,
                strict=False,
                frontend_only=True,
            )
        else:
            raise ValueError(
                "Stage 2 requires stage1_ckpt, or restore_ckpt when resuming."
            )

    def _build_optimizer(self):
        trainable = [
            (name, parameter)
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        ]
        if not self.cfg.voxel_gs.grouped_lr:
            optimizer = optim.AdamW(
                [parameter for _, parameter in trainable],
                lr=self.cfg.lr,
                weight_decay=self.cfg.wdecay,
                eps=1e-8,
            )
            return optimizer, self.cfg.lr

        voxel_parameters, other_parameters = [], []
        for name, parameter in trainable:
            target = (
                voxel_parameters
                if name.startswith(VOXEL_PARAMETER_PREFIXES)
                else other_parameters
            )
            target.append(parameter)

        groups, max_lrs = [], []
        if other_parameters:
            lr = self.cfg.lr * self.cfg.voxel_gs.pretrained_lr_scale
            groups.append(
                {
                    "params": other_parameters,
                    "lr": lr,
                    "group_name": "pretrained",
                }
            )
            max_lrs.append(lr)
        if voxel_parameters:
            lr = self.cfg.lr * self.cfg.voxel_gs.voxel_lr_scale
            groups.append(
                {
                    "params": voxel_parameters,
                    "lr": lr,
                    "group_name": "voxel",
                }
            )
            max_lrs.append(lr)
        return (
            optim.AdamW(groups, weight_decay=self.cfg.wdecay, eps=1e-8),
            max_lrs,
        )

    def _next_train_batch(self):
        try:
            batch = next(self.train_iterator)
        except StopIteration:
            self.train_iterator = iter(self.train_loader)
            batch = next(self.train_iterator)
        return move_to_device(batch, self.device)

    def _loss(self, data, flow_loss):
        prediction = data["novel_view"]["img_pred"]
        target = data["novel_view"]["img"]
        reconstruction = l1_loss(prediction, target)
        structural_loss = 1.0 - ssim(prediction, target)
        total = (self.cfg.loss.flow_weight * flow_loss
                 + self.cfg.loss.rgb_weight * reconstruction
                 + self.cfg.loss.ssim_weight * structural_loss)
        metrics = {
            "loss_total": total.detach().item(),
            "loss_flow": flow_loss.detach().item(),
            "loss_rgb_l1": reconstruction.detach().item(),
            "loss_ssim": structural_loss.detach().item(),
        }
        return total, metrics

    def train(self):
        self.model.train()
        self.model.raft_stereo.freeze_bn()
        checkpoint_dir = Path(self.cfg.record.ckpt_path)

        for step in tqdm(range(self.start_step, self.cfg.num_steps), desc="Stage 2"):
            self.optimizer.zero_grad(set_to_none=True)
            data = self._next_train_batch()
            data, flow_loss, stereo_metrics = self.model(data, is_train=True)
            render_novel_view(data, self.cfg.dataset.bg_color)
            loss, loss_metrics = self._loss(data, flow_loss)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            previous_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.scaler.get_scale() >= previous_scale:
                self.scheduler.step()

            metrics = {**stereo_metrics, **loss_metrics}
            self.logger.push(metrics)

            current_step = step + 1
            if current_step % self.cfg.record.loss_freq == 0:
                for group in self.optimizer.param_groups:
                    group_name = group.get("group_name", "all")
                    self.logger.writer.add_scalar(
                        f"lr/{group_name}",
                        group["lr"],
                        current_step,
                    )
                save_checkpoint(
                    checkpoint_dir / "latest.pth",
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    current_step,
                )
            if current_step % self.cfg.record.eval_freq == 0:
                self.evaluate(current_step)
                self.model.train()
                self.model.raft_stereo.freeze_bn()

        self.logger.close()
        save_checkpoint(
            checkpoint_dir / "final.pth",
            self.model,
            self.optimizer,
            self.scheduler,
            self.cfg.num_steps,
        )

    @torch.inference_mode()
    def evaluate(self, step):
        self.model.eval()
        epe_values, one_pixel_values, psnr_values = [], [], []
        validation_items = max(1, int(len(self.val_loader) / self.val_set.val_boost))

        for index, batch in enumerate(self.val_loader):
            if index >= validation_items:
                break
            data = move_to_device(batch, self.device)
            data, _, _ = self.model(data, is_train=False)
            render_novel_view(data, self.cfg.dataset.bg_color)

            prediction = data["novel_view"]["img_pred"]
            target = data["novel_view"]["img"]
            psnr_values.append(psnr(prediction, target).mean().item())

            if index == 0:
                image = (
                    prediction[0]
                    .detach()
                    .permute(1, 2, 0)
                    .clamp(0, 1)
                    .cpu()
                    .numpy()
                )
                cv2.imwrite(
                    str(Path(self.cfg.record.show_path) / f"{step}.jpg"),
                    (image[:, :, ::-1] * 255).astype(np.uint8),
                )

            for view in ("lmain", "rmain"):
                valid = data[view]["valid"] >= 0.5
                epe = (data[view]["flow"] - data[view]["flow_pred"]).square()
                epe = epe.sum(dim=1).sqrt().reshape(-1)[valid.reshape(-1)]
                epe_values.append(epe.mean().item())
                one_pixel_values.append((epe < 1).float().mean().item())

        metrics = {
            "val_epe": np.mean(epe_values),
            "val_1px": np.mean(one_pixel_values),
            "val_psnr": np.mean(psnr_values),
        }
        logging.info("Stage-2 validation at %d: %s", step, metrics)
        self.logger.write(metrics, step)


def parse_args():
    parser = argparse.ArgumentParser(description="Single-GPU rasplat Stage-2 training")
    parser.add_argument("--config", default="config/stage2.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s",
    )
    cfg = RASplatConfig().load(args.config).get_cfg()
    validate_config(cfg)
    prepare_run(cfg, args.config)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    Stage2Trainer(cfg).train()


if __name__ == "__main__":
    main()

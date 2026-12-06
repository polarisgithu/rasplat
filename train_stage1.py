import argparse
import logging
import random
from pathlib import Path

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
from lib.network import RASplatModel


def validate_config(cfg):
    data_root = Path(cfg.dataset.data_root)
    if not cfg.dataset.data_root or str(data_root).startswith("/path/to/"):
        raise ValueError(
            "Set dataset.data_root in config/stage1.yaml before training."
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


class Stage1Trainer:


    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device("cuda")
        self.model = RASplatModel(cfg, with_gaussian=False).to(self.device)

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

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.wdecay,
            eps=1e-8,
        )
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=cfg.lr,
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

    def _next_train_batch(self):
        try:
            batch = next(self.train_iterator)
        except StopIteration:
            self.train_iterator = iter(self.train_loader)
            batch = next(self.train_iterator)
        return move_to_device(batch, self.device)

    def train(self):
        self.model.train()
        self.model.raft_stereo.freeze_bn()
        checkpoint_dir = Path(self.cfg.record.ckpt_path)

        for step in tqdm(range(self.start_step, self.cfg.num_steps), desc="Stage 1"):
            self.optimizer.zero_grad(set_to_none=True)
            data = self._next_train_batch()
            _, flow_loss, metrics = self.model(data, is_train=True)

            self.scaler.scale(flow_loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            previous_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.scaler.get_scale() >= previous_scale:
                self.scheduler.step()

            metrics["flow_loss"] = flow_loss.detach().item()
            self.logger.push(metrics)

            current_step = step + 1
            if current_step % self.cfg.record.loss_freq == 0:
                self.logger.writer.add_scalar(
                    "lr",
                    self.optimizer.param_groups[0]["lr"],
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
        epe_values, one_pixel_values = [], []

        validation_items = max(1, int(len(self.val_loader) / self.val_set.val_boost))

        for index, batch in enumerate(self.val_loader):
            if index >= validation_items:
                break
            data = move_to_device(batch, self.device)
            data, _, _ = self.model(data, is_train=False)
            for view in ("lmain", "rmain"):
                valid = data[view]["valid"] >= 0.5
                epe = (data[view]["flow"] - data[view]["flow_pred"]).square()
                epe = epe.sum(dim=1).sqrt().reshape(-1)[valid.reshape(-1)]
                epe_values.append(epe.mean().item())
                one_pixel_values.append((epe < 1).float().mean().item())

        metrics = {
            "val_epe": np.mean(epe_values),
            "val_1px": np.mean(one_pixel_values),
        }
        logging.info("Stage-1 validation at %d: %s", step, metrics)
        self.logger.write(metrics, step)


def parse_args():
    parser = argparse.ArgumentParser(description="Single-GPU rasplat Stage-1 training")
    parser.add_argument("--config", default="config/stage1.yaml")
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

    Stage1Trainer(cfg).train()


if __name__ == "__main__":
    main()

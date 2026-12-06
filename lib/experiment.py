import json
import logging
import shutil
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter


def prepare_run(cfg, config_path):

    cfg.defrost()
    run_name = f"{cfg.name}_{datetime.now():%m%d_%H%M%S}"
    run_root = Path(cfg.output_root) / run_name
    cfg.record.ckpt_path = str(run_root / "checkpoints")
    cfg.record.show_path = str(run_root / "visuals")
    cfg.record.logs_path = str(run_root / "logs")
    cfg.freeze()

    for directory in (
        cfg.record.ckpt_path,
        cfg.record.show_path,
        cfg.record.logs_path,
    ):
        Path(directory).mkdir(parents=True, exist_ok=True)

    shutil.copy2(config_path, run_root / "source_config.yaml")
    (run_root / "resolved_config.yaml").write_text(cfg.dump())
    return run_root


class ScalarLogger:
    def __init__(self, scheduler, record_cfg):
        self.scheduler = scheduler
        self.frequency = int(record_cfg.loss_freq)
        self.total_steps = 0
        self.running = {}
        self.writer = SummaryWriter(log_dir=record_cfg.logs_path)

    def push(self, metrics):
        for name, value in metrics.items():
            self.running[name] = self.running.get(name, 0.0) + float(value)

        self.total_steps += 1
        if self.total_steps % self.frequency:
            return

        averages = {
            name: value / self.frequency
            for name, value in sorted(self.running.items())
        }
        logging.info(
            "Step %d | lr %.7g | %s",
            self.total_steps,
            self.scheduler.get_last_lr()[0],
            ", ".join(f"{name}: {value:.5f}" for name, value in averages.items()),
        )
        for name, value in averages.items():
            self.writer.add_scalar(name, value, self.total_steps)
        self.running.clear()

    def write(self, metrics, step):
        for name, value in metrics.items():
            self.writer.add_scalar(name, float(value), step)

    def close(self):
        self.writer.close()


def move_to_device(value, device):

    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {
            name: move_to_device(item, device)
            for name, item in value.items()
        }
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    return value


def save_checkpoint(path, model, optimizer, scheduler, step):
    torch.save(
        {
            "total_steps": int(step),
            "implementation": "rasplat_paper_v2",
            "network": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        path,
    )


def load_checkpoint(
    path,
    model,
    device,
    optimizer=None,
    scheduler=None,
    strict=True,
    frontend_only=False,
):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint["network"]
    if state_dict and all(name.startswith("module.") for name in state_dict):
        state_dict = {
            name.removeprefix("module."): value
            for name, value in state_dict.items()
        }
    if frontend_only:
        if optimizer is not None or scheduler is not None:
            raise ValueError("Frontend initialization cannot restore optimizer state")
        prefixes = ("img_encoder.", "raft_stereo.")
        expected = {k: v for k, v in model.state_dict().items() if k.startswith(prefixes)}
        selected = {k: v for k, v in state_dict.items() if k.startswith(prefixes)}
        missing = sorted(set(expected) - set(selected))
        unexpected = sorted(set(selected) - set(expected))
        mismatched = [k for k in expected.keys() & selected.keys()
                      if expected[k].shape != selected[k].shape]
        if missing or unexpected or mismatched:
            raise ValueError(f"Incompatible stereo initialization: missing={missing}, "
                             f"unexpected={unexpected}, shapes={mismatched}")
        model.load_state_dict(selected, strict=False)
        logging.info("Initialized %d frontend tensors; Gaussian decoder starts fresh", len(selected))
        return 0
    voxel_key = "gs_parm_regresser.voxel_feat_mlp.0.weight"
    if voxel_key in state_dict and voxel_key in model.state_dict():
        if state_dict[voxel_key].shape != model.state_dict()[voxel_key].shape:
            raise ValueError(
                "Legacy Stage-2 voxel checkpoint has incompatible feature dimensions. "
                "Initialize from a Stage-1 checkpoint and retrain Stage 2; "
                "do not use strict=False to bypass this change."
            )
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    if not strict:
        logging.info("Checkpoint missing=%d unexpected=%d", len(missing), len(unexpected))

    if optimizer is not None and scheduler is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
    return int(checkpoint.get("total_steps", 0))


def save_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2))

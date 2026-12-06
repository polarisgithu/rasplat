import copy
from pathlib import Path

import yaml


class ConfigNode:


    def __init__(self, values=None):
        object.__setattr__(self, "_values", {})
        object.__setattr__(self, "_frozen", False)
        for name, value in (values or {}).items():
            self._values[name] = self._wrap(value)

    @classmethod
    def _wrap(cls, value):
        if isinstance(value, dict):
            return cls(value)
        if isinstance(value, list):
            return [cls._wrap(item) for item in value]
        return value

    def __getattr__(self, name):
        try:
            return self._values[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        if self._frozen:
            raise AttributeError(f"Configuration is frozen; cannot set {name}")
        self._values[name] = self._wrap(value)

    def merge(self, values):
        if self._frozen:
            raise AttributeError("Defrost configuration before merging")
        for name, value in values.items():
            current = self._values.get(name)
            if isinstance(current, ConfigNode) and isinstance(value, dict):
                current.merge(value)
            else:
                self._values[name] = self._wrap(value)

    def freeze(self):
        for value in self._values.values():
            if isinstance(value, ConfigNode):
                value.freeze()
        object.__setattr__(self, "_frozen", True)

    def defrost(self):
        object.__setattr__(self, "_frozen", False)
        for value in self._values.values():
            if isinstance(value, ConfigNode):
                value.defrost()

    def to_dict(self):
        result = {}
        for name, value in self._values.items():
            if isinstance(value, ConfigNode):
                value = value.to_dict()
            elif isinstance(value, list):
                value = [
                    item.to_dict() if isinstance(item, ConfigNode) else item
                    for item in value
                ]
            result[name] = value
        return result

    def dump(self):
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def clone(self):
        clone = ConfigNode(copy.deepcopy(self.to_dict()))
        if self._frozen:
            clone.freeze()
        return clone


DEFAULTS = {
    "name": "rasplat",
    "stage1_ckpt": None,
    "restore_ckpt": None,
    "lr": 2e-4,
    "wdecay": 1e-5,
    "batch_size": 1,
    "num_workers": 4,
    "num_steps": 40000,
    "seed": 1314,
    "output_root": "runs",
    "dataset": {
        "source_id": [0, 1],
        "train_novel_id": [2, 3, 4],
        "val_novel_id": [3],
        "src_res": 1024,
        "use_hr_img": False,
        "use_processed_data": True,
        "data_root": "",
        "test_data_root": "",
        "bg_color": [0, 0, 0],
        "zfar": 100.0,
        "znear": 0.01,
        "trans": [0.0, 0.0, 0.0],
        "scale": 1.0,
    },
    "raft": {
        "mixed_precision": True,
        "train_iters": 18,
        "val_iters": 6,
        "n_downsample": 3,
        "n_gru_layers": 1,
        "encoder_dims": [32, 48, 96],
        "hidden_dims": [96, 96, 96],
        "max_disp": 512,
        "K_value": 3,
        "feature_downsample": 8,
    },
    "gsnet": {
        "encoder_dims": [32, 48, 96],
        "decoder_dims": [48, 64, 96],
        "parm_head_dim": 32,
    },
    "voxel_gs": {
        "voxel_size": 0.02,
        "feature_dim": 64,
        "ambiguity_dim": 5,
        "freeze_stereo_frontend": False,
        "grouped_lr": False,
        "pretrained_lr_scale": 0.5,
        "voxel_lr_scale": 4.0,
    },
    "loss": {
        "flow_weight": 1.0,
        "rgb_weight": 0.8,
        "ssim_weight": 0.2,
    },
    "record": {
        "loss_freq": 250,
        "eval_freq": 1000,
        "ckpt_path": "",
        "show_path": "",
        "logs_path": "",
    },
}


class RASplatConfig:
    def __init__(self):
        self.cfg = ConfigNode(DEFAULTS)

    def load(self, path):
        values = yaml.safe_load(Path(path).read_text()) or {}
        self.cfg.defrost()
        self.cfg.merge(values)
        self.cfg.freeze()
        return self

    def get_cfg(self):
        return self.cfg.clone()


ConfigStereoHuman = RASplatConfig

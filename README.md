# rasplat

Reliability-aware Gaussian Splatting for generalizable human novel-view synthesis.

<img src="images/pipeline.png" alt="Pipeline" width="600">


## Installation

Use Python 3.10, PyTorch 2.0.1, and CUDA 11.8.

```bash
conda create -n rasplat python=3.10 -y
conda activate rasplat
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt "numpy<2" "opencv-python<4.12"
```

## Dataset Preparation

- The THuman2.0 dataset is obtained through [GPS-Gaussian](https://github.com/aipixel/GPS-Gaussian).
- The THumanSit dataset is obtained through [Ins-HOI](https://github.com/jiajunzhang16/ins-hoi/).

## Dataset structure

Set `dataset.data_root` in the training configuration to the directory containing `train/` and `val/`.

```text
dataset_root/
├── train/
│   ├── img/
│   │   └── SAMPLE/
│   │       ├── 0.jpg
│   │       ├── 1.jpg
│   │       ├── 2.jpg
│   │       ├── 3.jpg
│   │       └── 4.jpg
│   ├── mask/
│   │   └── SAMPLE/
│   │       ├── 0.png
│   │       └── 1.png
│   ├── depth/
│   │   └── SAMPLE/
│   │       ├── 0.png
│   │       └── 1.png
│   └── parm/
│       └── SAMPLE/
│           ├── 0_intrinsic.npy
│           ├── 0_extrinsic.npy
│           ├── ...
│           ├── 4_intrinsic.npy
│           └── 4_extrinsic.npy
├── val/
│   └── ...
└── test/
    └── ...
```

With `dataset.use_processed_data: true`, rectified training data are cached automatically under `dataset_root/rectified_local/`.

## Training

Configure the dataset and stage initialization settings in `config/stage1.yaml` and `config/stage2.yaml` before training. Stage 1 trains the stereo frontend; Stage 2 jointly trains geometry and Gaussian prediction.

```bash
CUDA_VISIBLE_DEVICES=0 python train_stage1.py --config config/stage1.yaml
CUDA_VISIBLE_DEVICES=0 python train_stage2.py --config config/stage2.yaml
```

## Results

### Comparison Results

Comparison with other methods.

<img src="images/Comparison%20Results.png" alt="Comparison results" width="600">

### Results on Real Captured Data 

Results on real-world captured data provided by GPS-Gaussian.

<img src="images/Real%20Dataset%20Results.png" alt="Results on real captured data" width="400">

## Acknowledgements

This project builds on GPS-Gaussian and MC-Stereo. We thank their authors for sharing their code.

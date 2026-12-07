# RobustHAC: Robust Human Amodal Completion under Imperfect Modal Masks

<p align="center">
  <span style="display:inline-block; vertical-align:middle; margin-right:10px;">
    <img src="assets/CVLAB_logo_KWU.png" alt="Lab Logo" height="24">
  </span>
  <span style="display:inline-block; vertical-align:middle;">
    <b>Seung Young Noh</b> &nbsp;&nbsp;
    <b>Ju Yong Chang</b>
  </span>
</p>

<p align="center">
  {kelvinnoh, jychang}@kw.ac.kr
  <br>
  Dept. of ECE, Kwangwoon University, Seoul, Korea
</p>

![teaser](assets/fig1_teaser_v1.png)

RobustHAC is a framework for human amodal completion that is robust to imperfect input modal masks, as illustrated in (B) above. This repository contains the training and evaluation code, datasets, and pretrained checkpoints for RobustHAC. This work extends our ACM Multimedia 2025 paper, [Stable Diffusion-Based Approach for Human De-Occlusion](https://arxiv.org/abs/2508.12663).

## Documentation

Please refer to the following documents for setup and usage instructions:

- [Installation](docs/INSTALLATION.md)
- [Preprocessing](docs/PREPROCESSING.md)
- [Training](docs/TRAINING.md)
- [Inference](docs/INFERENCE.md)

## HITL-AHP Dataset

HITL-AHP provides 53,244 human-verified amodal masks obtained through SAM-assisted human-in-the-loop re-annotation and invalid-sample filtering of the [AHP training set](https://arxiv.org/abs/2103.11597). The annotations are available on Hugging Face.

Download [`train/amodal_mask.tar`](https://huggingface.co/datasets/tmddud20/HITL-AHP/blob/main/train/amodal_mask.tar) from the [HITL-AHP Hugging Face repository](https://huggingface.co/datasets/tmddud20/HITL-AHP/tree/main) and extract it before use.

The HITL-AHP annotations are subject to [the original AHP license](docs/AHP_DATASET_LICENSE.md) and terms of use, including the restriction to non-commercial research use. The MIT License applies only to the source code and does not apply to the HITL-AHP annotations or the corresponding source images.

## Pretrained Checkpoints

The pretrained checkpoints are available in the [RobustHAC Hugging Face repository](https://huggingface.co/tmddud20/RobustHAC).

- **Mask completion U-Net:** [`mask_completion/checkpoints/ckpt_iter_12000.pth.tar`](https://huggingface.co/tmddud20/RobustHAC/blob/main/mask_completion/checkpoints/ckpt_iter_12000.pth.tar)
- **RGB refinement U-Net:** [`rgb_refinement/checkpoints/ckpt_iter_10000.pth.tar`](https://huggingface.co/tmddud20/RobustHAC/blob/main/rgb_refinement/checkpoints/ckpt_iter_10000.pth.tar)
- **Diffusion model for coarse image completion:** [`coarse_rgb_completion`](https://huggingface.co/tmddud20/RobustHAC/tree/main/coarse_rgb_completion)

Place these checkpoints at the paths described in [Inference](docs/INFERENCE.md), and configure the additional pix2gestalt checkpoint as described in [Preprocessing Section 1](docs/PREPROCESSING.md#1-download-pretrained-weights).

## Quick Demo

Complete [installation](docs/INSTALLATION.md) and place the pretrained checkpoints as described in [Inference](docs/INFERENCE.md). Set the downloaded pix2gestalt checkpoint path in:

- `model.dm_ckpt` in [config_mask.yaml](unet/experiments/AHP/pcnet_m/robusthac/config_mask.yaml).
- `global.pretrained_model_name_or_path` in [DM/diffusion/config.yaml](DM/diffusion/config.yaml).

No changes to `config_rgb.yaml` are needed. Download [demo.tar](https://huggingface.co/datasets/tmddud20/HITL-AHP/resolve/main/demo.tar), place it in the project root, and extract it:

```bash
tar -xf demo.tar
```

The archive provides the following inputs:

```text
demo/
├── rgb/
├── modal_mask/
├── pose_json/
└── vqa_blip_all.csv
```

To use your own masks, replace the files in `demo/modal_mask/`, matching the RGB filename stems. Set `GPU` and `RGB_SAMPLES` in `demo.sh` as needed (defaults: GPU `0`, four RGB samples). Run from the project root:

```bash
bash demo.sh
```

The demo runs all three stages without GT data and saves final results to `output/demo/refined/`.

## Acknowledgements

The structure of this repository largely follows [EgoSMPLX](https://github.com/naso06/EgoSMPLX). Parts of the code are based on [Amodal Completion in the Wild](https://github.com/Championchess/Amodal-Completion-in-the-Wild), [BLIP](https://github.com/salesforce/BLIP), [deocclusion](https://github.com/XiaohangZhan/deocclusion), [DPMesh](https://github.com/RammusLeo/DPMesh), [pix2gestalt](https://github.com/cvlab-columbia/pix2gestalt), [Segment Anything](https://github.com/facebookresearch/segment-anything), [SiTH](https://github.com/SiTH-Diffusion/SiTH), and [X-as-Supervision](https://github.com/Charrrrrlie/X-as-Supervision). We thank the authors for making their work publicly available.

## Citation

If you find this work useful for your research, please consider citing the following papers:

```bibtex
@inproceedings{noh2025stable,
  author={Noh, Seung Young and Chang, Ju Yong},
  title={Stable Diffusion-Based Approach for Human De-Occlusion},
  booktitle={Proceedings of the ACM International Conference on Multimedia},
  pages={10044--10053},
  year={2025},
  publisher={ACM},
  doi={10.1145/3746027.3755346}
}
```

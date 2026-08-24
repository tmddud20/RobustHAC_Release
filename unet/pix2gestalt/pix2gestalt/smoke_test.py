import argparse

import torch
from omegaconf import OmegaConf

from inference import extract_pix2gestalt_features, load_model_from_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sd-finetune-pix2gestalt-c_concat-256.yaml")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_model_from_config(OmegaConf.load(args.config), args.ckpt, device, verbose=True)
    rgb = torch.zeros(args.batch_size, 3, 256, 256, device=device)
    mask = torch.ones(args.batch_size, 1, 256, 256, device=device)
    features = extract_pix2gestalt_features(model, rgb, mask)
    print({level: tuple(feature.shape) for level, feature in features.items()})


if __name__ == "__main__":
    main()

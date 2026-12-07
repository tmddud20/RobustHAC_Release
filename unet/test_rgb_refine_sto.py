import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from tqdm import tqdm

import models


IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--load_model", required=True, type=str)
    parser.add_argument("--image_root", required=True, type=str)
    parser.add_argument("--pred_vis_root", required=True, type=str)
    parser.add_argument("--pred_invis_root", required=True, type=str)
    parser.add_argument("--coarse_rgb_root", required=True, type=str)
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument(
        "--input_mode",
        default="single",
        choices=["single", "all"],
        help=(
            "single: use --mask_sample_idx for every coarse sample; "
            "all: use the matching mask sample index"
        ),
    )
    parser.add_argument(
        "--mask_sample_idx",
        default=0,
        type=int,
        help="Mask sample directory index for input_mode=single; match the DM input mask sample.",
    )
    parser.add_argument("--num_samples", default=4, type=int)
    parser.add_argument(
        "--pad_multiple",
        default=32,
        type=int,
        help=(
            "Pad only the right/bottom sides so H and W are multiples of this "
            "value. Use 1 to disable padding. No crop or resize is performed."
        ),
    )
    return parser.parse_args()


def load_config(args):
    """Load YAML values, while keeping command-line values authoritative."""
    cli_values = vars(args).copy()

    with open(args.config, "r") as file:
        config = yaml.load(file, Loader=yaml.FullLoader)

    for key, value in config.items():
        setattr(args, key, value)
    for key, value in cli_values.items():
        setattr(args, key, value)

    return args


def find_image(directory, image_stem):
    for extension in IMAGE_EXTS:
        path = os.path.join(directory, image_stem + extension)
        if os.path.isfile(path):
            return path

    raise FileNotFoundError(
        f"Missing image for stem '{image_stem}' under directory: {directory}"
    )


def read_rgb(path):
    """Read RGB as uint8 HWC, matching the source image values."""
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def read_soft_mask(path):
    """Match RGBRefDataset._load_mask_soft: grayscale values in [0, 1]."""
    mask = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    return mask / 255.0


def rgb_to_tensor(image):
    """Equivalent to torchvision ToTensor() * 2 - 1 for uint8 RGB."""
    image = np.ascontiguousarray(image.astype(np.float32) / 255.0)
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
    return tensor * 2.0 - 1.0


def mask_to_tensor(mask):
    """Equivalent to torchvision ToTensor() for a grayscale soft mask."""
    mask = np.ascontiguousarray(mask.astype(np.float32))
    return torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)


def calculate_padding(height, width, multiple):
    if multiple < 1:
        raise ValueError(f"pad_multiple must be >= 1, got {multiple}")
    if multiple == 1:
        return 0, 0

    pad_height = (multiple - height % multiple) % multiple
    pad_width = (multiple - width % multiple) % multiple
    return pad_height, pad_width


def pad_rgb_tensor(tensor, pad_height, pad_width):
    """Pad right/bottom with white in normalized RGB space."""
    if pad_height == 0 and pad_width == 0:
        return tensor
    return F.pad(
        tensor,
        (0, pad_width, 0, pad_height),
        mode="constant",
        value=1.0,
    )


def pad_mask_tensor(tensor, pad_height, pad_width):
    """Pad right/bottom with zero mask values."""
    if pad_height == 0 and pad_width == 0:
        return tensor
    return F.pad(
        tensor,
        (0, pad_width, 0, pad_height),
        mode="constant",
        value=0.0,
    )


def prediction_to_uint8(prediction, original_height, original_width):
    """Remove padding and convert normalized BCHW prediction to uint8 HWC."""
    prediction = prediction[:, :, :original_height, :original_width]
    prediction = prediction.detach().float().cpu().clamp(-1.0, 1.0)
    prediction = (prediction[0].permute(1, 2, 0).numpy() + 1.0) * 127.5
    return np.clip(prediction, 0, 255).astype(np.uint8)


class RGBRefineTester:
    def __init__(self, args):
        self.args = args
        if args.num_samples <= 0:
            raise ValueError("--num_samples must be positive")
        if getattr(args, "mask_sample_idx", 0) < 0:
            raise ValueError("--mask_sample_idx must be non-negative")
        if not os.path.isdir(args.image_root):
            raise FileNotFoundError(f"Invalid --image_root directory: {args.image_root}")
        for sample_idx in range(args.num_samples):
            directories = self._select_input_roots(sample_idx)
            for option, directory in zip(
                ("--pred_vis_root", "--pred_invis_root", "--coarse_rgb_root"), directories
            ):
                if not os.path.isdir(directory):
                    raise FileNotFoundError(f"Missing {option} sample directory: {directory}")
        self.image_paths = sorted(
            os.path.join(args.image_root, name)
            for name in os.listdir(args.image_root)
            if name.lower().endswith(IMAGE_EXTS)
        )

        if not self.image_paths:
            raise RuntimeError(f"No images found under: {args.image_root}")

    def _select_input_roots(self, sample_idx):
        """Pair each coarse sample with the selected or matching mask sample."""
        mask_idx = sample_idx if self.args.input_mode == "all" else getattr(self.args, "mask_sample_idx", 0)

        pred_vis_root = os.path.join(
            self.args.pred_vis_root,
            str(mask_idx),
        )
        pred_invis_root = os.path.join(
            self.args.pred_invis_root,
            str(mask_idx),
        )
        coarse_rgb_root = os.path.join(
            self.args.coarse_rgb_root,
            str(sample_idx),
        )

        return pred_vis_root, pred_invis_root, coarse_rgb_root

    @staticmethod
    def _validate_shapes(image_name, sample_idx, image, coarse_rgb, pred_vis, pred_invis):
        shapes = {
            "image": image.shape[:2],
            "coarse_rgb": coarse_rgb.shape[:2],
            "pred_vis": pred_vis.shape,
            "pred_invis": pred_invis.shape,
        }

        if len(set(shapes.values())) != 1:
            raise ValueError(
                f"Spatial-size mismatch for image={image_name}, "
                f"sample={sample_idx}: {shapes}"
            )

    @torch.no_grad()
    def run(self):
        model = models.__dict__[self.args.model["algo"]](
            self.args.model,
            dist_model=False,
        )
        model.load_state(self.args.load_model)
        model.switch_to("eval")
        model.model.eval()

        if not hasattr(model, "infer_rgb_refine"):
            raise AttributeError(
                "The loaded AWSDM class does not provide infer_rgb_refine(). "
                "Replace the project aw_sdm.py with the unified AWSDM version."
            )

        os.makedirs(self.args.output, exist_ok=True)
        sample_indices = range(self.args.num_samples)
        pad_multiple = int(self.args.pad_multiple)

        for image_path in tqdm(self.image_paths):
            image_name = os.path.splitext(os.path.basename(image_path))[0]
            image = read_rgb(image_path)
            original_height, original_width = image.shape[:2]

            for sample_idx in sample_indices:
                pred_vis_root, pred_invis_root, coarse_rgb_root = (
                    self._select_input_roots(sample_idx)
                )

                pred_vis_path = find_image(pred_vis_root, image_name)
                pred_invis_path = find_image(pred_invis_root, image_name)
                coarse_rgb_path = find_image(coarse_rgb_root, image_name)

                # Keep predicted masks soft, exactly as RGBRefDataset does.
                pred_vis = read_soft_mask(pred_vis_path)
                pred_invis = read_soft_mask(pred_invis_path)
                coarse_rgb = read_rgb(coarse_rgb_path)

                self._validate_shapes(
                    image_name,
                    sample_idx,
                    image,
                    coarse_rgb,
                    pred_vis,
                    pred_invis,
                )

                # No bbox, crop, or resize. Padding preserves the full scene.
                pad_height, pad_width = calculate_padding(
                    original_height,
                    original_width,
                    pad_multiple,
                )

                image_tensor = pad_rgb_tensor(
                    rgb_to_tensor(image),
                    pad_height,
                    pad_width,
                )
                coarse_rgb_tensor = pad_rgb_tensor(
                    rgb_to_tensor(coarse_rgb),
                    pad_height,
                    pad_width,
                )
                pred_vis_tensor = pad_mask_tensor(
                    mask_to_tensor(pred_vis),
                    pad_height,
                    pad_width,
                )
                pred_invis_tensor = pad_mask_tensor(
                    mask_to_tensor(pred_invis),
                    pad_height,
                    pad_width,
                )

                prediction = model.infer_rgb_refine(
                    image_tensor,
                    coarse_rgb_tensor,
                    pred_vis_tensor,
                    pred_invis_tensor,
                )
                prediction = prediction_to_uint8(
                    prediction,
                    original_height,
                    original_width,
                )

                output_directory = os.path.join(
                    self.args.output,
                    str(sample_idx),
                )
                os.makedirs(output_directory, exist_ok=True)
                Image.fromarray(prediction).save(
                    os.path.join(output_directory, f"{image_name}.png")
                )


if __name__ == "__main__":
    RGBRefineTester(load_config(parse_args())).run()

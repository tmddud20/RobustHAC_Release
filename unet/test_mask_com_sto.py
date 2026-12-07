import argparse
import csv
import os
import random

import cv2
import numpy as np
import torch
import utils
import yaml
from tqdm import tqdm

import inference as infer
import models
from datasets.reader import AHPDataset


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).lower()
    if value in ("yes", "true", "t", "1", "y"):
        return True
    if value in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--load_model", required=True, type=str)
    parser.add_argument("--amodal_th", default=0.5, type=float)
    parser.add_argument("--num_samples", default=16, type=int)
    parser.add_argument("--save_vis_invis_prob_map", nargs="?", const=True, default=False, type=str2bool)
    parser.add_argument("--save_vis_invis_prob_heatmap", nargs="?", const=True, default=False, type=str2bool)
    parser.add_argument("--dataset", default="AHP", type=str)
    parser.add_argument("--modal_root", required=True, type=str)
    parser.add_argument("--gt_modal_root", default="", type=str)
    parser.add_argument("--amodal_root", default="", type=str)
    parser.add_argument("--image_root", required=True, type=str)
    parser.add_argument("--json_root", required=True, type=str)
    parser.add_argument("--test_num", default=-1, type=int)
    parser.add_argument("--output", default=None, type=str)
    parser.add_argument("--iter", default="", type=str)
    parser.add_argument("--exp", default="", type=str)
    return parser.parse_args()


def load_config(args):
    cli_values = vars(args).copy()
    with open(args.config, "r") as file:
        config = yaml.load(file, Loader=yaml.FullLoader)
    for key, value in config.items():
        setattr(args, key, value)
    for key, value in cli_values.items():
        setattr(args, key, value)
    return args


class Tester:
    def __init__(self, args):
        self.args = args
        if args.dataset != "AHP":
            raise ValueError(f"Only AHP is supported, got {args.dataset}")
        has_gt_modal = bool(args.gt_modal_root)
        has_amodal = bool(args.amodal_root)
        if has_gt_modal != has_amodal:
            raise ValueError("gt_modal_root and amodal_root must either both be provided or both be omitted")
        self.evaluate = has_gt_modal and has_amodal
        self.data_reader = AHPDataset(args.image_root, args.modal_root, args.gt_modal_root, args.amodal_root, args.json_root, "test")
        self.data_length = self.data_reader.get_image_length()
        if args.test_num != -1:
            self.data_length = min(self.data_length, args.test_num)
        self.output_name = str(args.output) if args.output is not None else str(args.exp)

    def prepare_model(self):
        if self.args.model.get("task") != "mask_completion":
            raise ValueError(f"Expected task=mask_completion, got {self.args.model.get('task')}")
        backbone = self.args.model.get("backbone_param", {})
        if int(backbone.get("in_channels", -1)) != 2:
            raise ValueError(f"Mask completion expects in_channels=2, got {backbone}")
        if int(backbone.get("n_classes", -1)) != 2:
            raise ValueError(f"Mask completion expects n_classes=2, got {backbone}")
        if not bool(self.args.model.get("use_diffusion_prior", False)):
            raise ValueError("Mask completion requires model.use_diffusion_prior=True")

        self.model = models.__dict__[self.args.model["algo"]](self.args.model, dist_model=False)
        self.model.load_state(self.args.load_model)
        self.model.switch_to("eval")

    @staticmethod
    def set_random_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @staticmethod
    def to_2d_mask(mask):
        mask = np.asarray(mask)
        if mask.ndim == 3 and mask.shape[0] == 1:
            return mask[0]
        if mask.ndim == 3 and mask.shape[-1] == 1:
            return mask[..., 0]
        if mask.ndim != 2:
            raise ValueError(f"Expected 2D mask, got {mask.shape}")
        return mask

    def expand_bbox(self, bbox):
        if bbox is None:
            raise ValueError("Cannot infer from an empty bbox mask")
        center_x = bbox[0] + bbox[2] / 2.0
        center_y = bbox[1] + bbox[3] / 2.0
        size = max(np.sqrt(bbox[2] * bbox[3] * float(self.args.data["enlarge_box"])), bbox[2] * 1.1, bbox[3] * 1.1)
        return np.asarray([int(center_x - size / 2.0), int(center_y - size / 2.0), int(size), int(size)])

    @staticmethod
    def prob_to_uint8(probability):
        probability = np.nan_to_num(np.asarray(probability, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        return np.clip(probability * 255.0, 0, 255).astype(np.uint8)

    def save_gray(self, path, image):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cv2.imwrite(path, np.clip(image, 0, 255).astype(np.uint8))

    def probability_path(self, kind, sample_idx, image_name):
        suffix = {"vis": "vis_prob", "invis": "invis_prob", "vis_heatmap": "vis_prob_heatmap", "invis_heatmap": "invis_prob_heatmap"}[kind]
        return os.path.join(".", f"{self.output_name}_{suffix}", str(sample_idx), f"{image_name}.png")

    def save_probability_outputs(self, sample_idx, image_name, visible_prob, invisible_prob):
        if self.args.save_vis_invis_prob_map:
            self.save_gray(self.probability_path("vis", sample_idx, image_name), self.prob_to_uint8(visible_prob))
            self.save_gray(self.probability_path("invis", sample_idx, image_name), self.prob_to_uint8(invisible_prob))
        if self.args.save_vis_invis_prob_heatmap:
            vis_heatmap = cv2.applyColorMap(self.prob_to_uint8(visible_prob), cv2.COLORMAP_JET)
            invis_heatmap = cv2.applyColorMap(self.prob_to_uint8(invisible_prob), cv2.COLORMAP_JET)
            self.save_gray(self.probability_path("vis_heatmap", sample_idx, image_name), vis_heatmap)
            self.save_gray(self.probability_path("invis_heatmap", sample_idx, image_name), invis_heatmap)

    @staticmethod
    def metric_arrays(intersections, unions, l1_meters):
        miou = np.asarray([intersections[index].sum / (unions[index].sum + 1e-10) * 100.0 for index in range(len(intersections))])
        l1 = np.asarray([meter.avg * 10.0 for meter in l1_meters])
        return miou, l1

    @staticmethod
    def append_summary(path, header, iteration, values):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        exists = os.path.exists(path)
        with open(path, "a", newline="") as file:
            writer = csv.writer(file)
            if not exists:
                writer.writerow(header)
            writer.writerow([iteration] + [array.mean() for array in values])
            writer.writerow([f"{iteration}_std"] + [array.std() for array in values])
            best = [array.max() if "iou" in name.lower() else array.min() for name, array in zip(header[1:], values)]
            writer.writerow([f"{iteration}_best"] + best)

    def run(self):
        self.prepare_model()
        num_samples = int(self.args.num_samples)
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")

        meters = {name: [utils.AverageMeter() for _ in range(num_samples)] for name in ("amodal_inter", "amodal_union", "amodal_l1", "pred_invis_inter", "pred_invis_union")} if self.evaluate else None
        print("Mode: inference + evaluation" if self.evaluate else "Mode: inference only (GT unavailable)")

        for index in tqdm(range(self.data_length)):
            image, amodal_gt, modal, bbox, category, image_path, gt_modal = self.data_reader.get_instance(index)
            xy_score, _ = self.data_reader.get_openpose_result(index, modal)
            if bbox is None:
                print(f"[SKIP] Empty modal/amodal bbox: {image_path}")
                continue
            bbox = self.expand_bbox(bbox)
            image_name = os.path.splitext(os.path.basename(image_path))[0]
            modal_input = np.expand_dims(modal.astype(np.float32), axis=0)
            if self.evaluate:
                amodal_gt = self.to_2d_mask(amodal_gt).astype(np.uint8)
                gt_modal = self.to_2d_mask(gt_modal).astype(np.uint8)
                invisible_gt = ((amodal_gt == 1) & (gt_modal == 0)).astype(np.uint8)
            category = [category] if isinstance(category, (int, np.integer)) else category

            for sample_idx in range(num_samples):
                seed = index * num_samples + sample_idx
                self.set_random_seed(seed)
                self.args.seed = seed
                predictions = infer.infer_amodal_aw_sdm_dp(self.model, image_name, image, modal_input, category, [bbox], xy_score, input_size=512, args=self.args)
                prediction = np.asarray(predictions[0])

                visible_prob = self.to_2d_mask(infer.patch_to_fullimage([prediction[0]], [bbox], image.shape[0], image.shape[1], interp="linear"))
                invisible_prob = self.to_2d_mask(infer.patch_to_fullimage([prediction[1]], [bbox], image.shape[0], image.shape[1], interp="linear"))
                invisible_mask = (invisible_prob >= 0.5).astype(np.uint8)
                amodal_prob = 1.0 - (1.0 - visible_prob) * (1.0 - invisible_prob)
                # amodal_prob = np.maximum(visible_prob, invisible_prob)
                amodal_pred = (amodal_prob >= float(self.args.amodal_th)).astype(np.uint8)

                if self.evaluate:
                    meters["amodal_inter"][sample_idx].update(((amodal_pred == 1) & (amodal_gt == 1)).sum())
                    meters["amodal_union"][sample_idx].update(((amodal_pred == 1) | (amodal_gt == 1)).sum())
                    meters["amodal_l1"][sample_idx].update(np.mean(np.abs(amodal_pred.astype(np.float32) - amodal_gt.astype(np.float32))))
                    meters["pred_invis_inter"][sample_idx].update(((invisible_mask == 1) & (invisible_gt == 1)).sum())
                    meters["pred_invis_union"][sample_idx].update(((invisible_mask == 1) | (invisible_gt == 1)).sum())

                output_path = os.path.join(".", self.output_name, str(sample_idx), f"{image_name}.png")
                self.save_gray(output_path, amodal_pred * 255)
                self.save_probability_outputs(sample_idx, image_name, visible_prob, invisible_prob)

        if not self.evaluate:
            print("Inference completed.")
            return

        amodal_miou, amodal_l1 = self.metric_arrays(meters["amodal_inter"], meters["amodal_union"], meters["amodal_l1"])
        invis_miou = np.asarray([meters["pred_invis_inter"][index].sum / (meters["pred_invis_union"][index].sum + 1e-10) * 100.0 for index in range(num_samples)])

        # base = os.path.join(".")
        # self.append_summary(os.path.join(base, "results.csv"), ["iter", "miou", "inv-miou", "l1"], self.args.iter, [amodal_miou, invis_miou, amodal_l1])
        print(f"{self.args.iter}th Evaluation: mIoU={amodal_miou.mean():.4g}, inv_mIoU={invis_miou.mean():.4g}, l1={amodal_l1.mean():.4g}")


if __name__ == "__main__":
    Tester(load_config(parse_args())).run()

import json
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms


IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def list_images(directory):
    return sorted(name for name in os.listdir(directory) if name.lower().endswith(IMAGE_EXTS))


def find_by_stem(directory, filename):
    stem = os.path.splitext(os.path.basename(filename))[0]
    for ext in IMAGE_EXTS:
        path = os.path.join(directory, stem + ext)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"Missing file for stem '{stem}' under {directory}")


def resolve_generated_dir(root_dir, preferred_name):
    preferred_dir = os.path.join(root_dir, preferred_name)
    if os.path.isdir(preferred_dir):
        return preferred_dir

    suffix = preferred_name.split("_", 1)[-1].lower()
    candidates = [
        os.path.join(root_dir, name)
        for name in os.listdir(root_dir)
        if name.lower().endswith("_" + suffix)
        and os.path.isdir(os.path.join(root_dir, name))
    ]
    return candidates[0] if len(candidates) == 1 else preferred_dir


class MaskComDataset(Dataset):
    def __init__(self, config):
        self.root_dir = config["train_root_dir"]
        self.transform = transforms.ToTensor()
        self.mask_dir = os.path.join(self.root_dir, "modal_mask")
        self.mask_gt_dir = os.path.join(self.root_dir, "amodal_mask")
        self.pred_mask_dir = os.path.join(self.root_dir, "pred_modal_mask05")
        self.rgb_dir = os.path.join(self.root_dir, "rgb")
        self.rgb_gt_dir = os.path.join(self.root_dir, "rgb_gt_masked")
        self.json_dir = os.path.join(self.root_dir, "pose_json")
        self.file_list = list_images(self.rgb_dir)

    def __len__(self):
        return len(self.file_list)

    @staticmethod
    def _load_binary_mask(path, add_channel=True):
        mask = torch.from_numpy((np.asarray(Image.open(path).convert("L")) > 127).astype(np.float32))
        return mask.unsqueeze(0) if add_channel else mask

    @staticmethod
    def _select_openpose_person(json_data, mask):
        people = json_data.get("people", [])
        if not people:
            return np.zeros((25, 3), dtype=np.float32)

        height, width = mask.shape
        scores = []
        poses = []
        for person in people:
            pose = np.asarray(person.get("pose_keypoints_2d", []), dtype=np.float32)
            if pose.size == 0 or pose.size % 3 != 0:
                continue
            pose = pose.reshape(-1, 3)
            score = 0.0
            for x, y, confidence in pose:
                x_int, y_int = int(x), int(y)
                if confidence > 0 and 0 <= x_int < width and 0 <= y_int < height:
                    score += float(mask[y_int, x_int])
            poses.append(pose)
            scores.append(score)

        if not poses:
            return np.zeros((25, 3), dtype=np.float32)
        return poses[int(np.argmax(scores))].astype(np.float32)

    def __getitem__(self, idx):
        filename = self.file_list[idx]
        pred_mask = self._load_binary_mask(find_by_stem(self.pred_mask_dir, filename))
        mask_gt = self._load_binary_mask(find_by_stem(self.mask_gt_dir, filename))
        mask_2d = self._load_binary_mask(find_by_stem(self.mask_dir, filename), add_channel=False)
        rgb_gt = self.transform(Image.open(find_by_stem(self.rgb_gt_dir, filename)).convert("RGB")) * 2.0 - 1.0
        rgb = self.transform(Image.open(os.path.join(self.rgb_dir, filename)).convert("RGB")) * 2.0 - 1.0

        json_path = os.path.join(self.json_dir, os.path.splitext(filename)[0] + ".json")
        if not os.path.isfile(json_path):
            raise FileNotFoundError(f"Missing pose JSON: {json_path}")
        with open(json_path, "r") as file:
            openpose_res = self._select_openpose_person(json.load(file), mask_2d.numpy())

        return pred_mask, mask_gt, mask_2d.unsqueeze(0), rgb_gt, rgb, openpose_res


class RGBRefDataset(Dataset):
    def __init__(self, config):
        self.root_dir = config["train_root_dir"]
        self.to_tensor = transforms.ToTensor()
        self.rgb_occ_dir = os.path.join(self.root_dir, "rgb")
        self.coarse_dir = os.path.join(self.root_dir, "coarse_rgb")
        self.rgb_gt_dir = os.path.join(self.root_dir, "rgb_gt_masked")
        self.pred_modal_dir = resolve_generated_dir(self.root_dir, "26TIP_pred05_vis")
        self.pred_invis_dir = resolve_generated_dir(self.root_dir, "26TIP_pred05_invis")
        self.gt_modal_dir = os.path.join(self.root_dir, "modal_mask")
        self.gt_amodal_dir = os.path.join(self.root_dir, "amodal_mask")
        self.coarse_ids = list(config.get("coarse_ids", [0, 1, 2, 3]))
        self.coarse_subdirs = [os.path.join(self.coarse_dir, str(index)) for index in self.coarse_ids]
        for directory in self.coarse_subdirs:
            if not os.path.isdir(directory):
                raise FileNotFoundError(f"Missing coarse RGB subdirectory: {directory}")
        self.file_list = list_images(self.rgb_occ_dir)

    def __len__(self):
        return len(self.file_list)

    def _load_rgb(self, path):
        return self.to_tensor(Image.open(path).convert("RGB")) * 2.0 - 1.0

    def _load_mask_soft(self, path):
        return self.to_tensor(Image.open(path).convert("L")).float()

    def _load_mask_binary(self, path):
        return (self._load_mask_soft(path) > 0.5).float()

    def _sample_coarse_path(self, filename):
        directory = random.choice(self.coarse_subdirs)
        return find_by_stem(directory, filename)

    @staticmethod
    def _validate_shapes(filename, tensors):
        shapes = {name: tuple(tensor.shape[-2:]) for name, tensor in tensors.items()}
        if len(set(shapes.values())) != 1:
            raise ValueError(f"Spatial-size mismatch for {filename}: {shapes}")

    def __getitem__(self, idx):
        filename = self.file_list[idx]
        rgb_occ = self._load_rgb(os.path.join(self.rgb_occ_dir, filename))
        coarse_rgb = self._load_rgb(self._sample_coarse_path(filename))
        rgb_gt = self._load_rgb(find_by_stem(self.rgb_gt_dir, filename))
        pred_modal = self._load_mask_soft(find_by_stem(self.pred_modal_dir, filename))
        pred_invis = self._load_mask_soft(find_by_stem(self.pred_invis_dir, filename))
        gt_modal = self._load_mask_binary(find_by_stem(self.gt_modal_dir, filename))
        gt_amodal = self._load_mask_binary(find_by_stem(self.gt_amodal_dir, filename))
        tensors = {"rgb_occ": rgb_occ, "coarse_rgb": coarse_rgb, "rgb_gt": rgb_gt, "pred_modal": pred_modal, "pred_invis": pred_invis, "gt_modal": gt_modal, "gt_amodal": gt_amodal}
        self._validate_shapes(filename, tensors)
        return rgb_occ, coarse_rgb, pred_modal, pred_invis, rgb_gt, gt_modal, gt_amodal

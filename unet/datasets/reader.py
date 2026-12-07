import json
import os

import numpy as np
from PIL import Image

import utils


IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def read_AHP(modal):
    bbox = utils.mask_to_bbox(modal)
    return modal, bbox, 1


class AHPDataset:
    def __init__(self, image_root, modal_root, gt_modal_root, amodal_root, json_root, phase, use_vqa=None):
        del use_vqa
        self.phase = phase
        self.image_dir = image_root
        self.modal_dir = modal_root
        self.gt_modal_dir = gt_modal_root
        self.amodal_dir = amodal_root
        self.json_dir = json_root
        self.image_paths = sorted(os.path.join(image_root, name) for name in os.listdir(image_root) if name.lower().endswith(IMAGE_EXTS))
        if not self.image_paths:
            raise RuntimeError(f"No images found in {image_root}")
        self.has_gt = bool(gt_modal_root) and bool(amodal_root)
        if bool(gt_modal_root) != bool(amodal_root):
            raise ValueError("gt_modal_root and amodal_root must either both be provided or both be omitted")
        if self.phase == "test":
            for name, directory in (("modal_root", modal_root), ("json_root", json_root)):
                if not directory or not os.path.isdir(directory):
                    raise FileNotFoundError(f"Invalid {name}: {directory}")
            if self.has_gt:
                for name, directory in (("gt_modal_root", gt_modal_root), ("amodal_root", amodal_root)):
                    if not os.path.isdir(directory):
                        raise FileNotFoundError(f"Invalid {name}: {directory}")

    @staticmethod
    def _stem(path):
        return os.path.splitext(os.path.basename(path))[0]

    @staticmethod
    def _read_rgb(path):
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)

    @staticmethod
    def _read_binary_mask(path):
        return (np.asarray(Image.open(path).convert("L"), dtype=np.uint8) > 127).astype(np.uint8)

    @staticmethod
    def _find_image(directory, name_stem):
        for extension in IMAGE_EXTS:
            path = os.path.join(directory, name_stem + extension)
            if os.path.isfile(path):
                return path

    def get_image_length(self):
        return len(self.image_paths)

    def get_instance(self, idx):
        image_path = self.image_paths[idx]
        name_stem = self._stem(image_path)
        image = self._read_rgb(image_path)

        if self.phase in ("train", "val"):
            amodal = self._read_binary_mask(self._find_image(self.amodal_dir, name_stem))
            _, bbox, category = read_AHP(amodal)
            return image, amodal, bbox, category, image_path

        if self.phase == "test":
            modal = self._read_binary_mask(self._find_image(self.modal_dir, name_stem))
            if self.has_gt:
                amodal = self._read_binary_mask(self._find_image(self.amodal_dir, name_stem))
                gt_modal = self._read_binary_mask(self._find_image(self.gt_modal_dir, name_stem))
                _, bbox, category = read_AHP(amodal)
            else:
                amodal = None
                gt_modal = None
                _, bbox, category = read_AHP(modal)
            return image, amodal, modal, bbox, category, image_path, gt_modal

    def get_openpose_result(self, idx, modal):
        name_stem = self._stem(self.image_paths[idx])
        json_path = os.path.join(self.json_dir, name_stem + ".json")
        if not os.path.isfile(json_path):
            raise FileNotFoundError(f"Missing pose JSON: {json_path}")
        with open(json_path, "r") as file:
            people = json.load(file).get("people", [])

        if not people:
            return np.zeros((25, 3), dtype=np.float32), 0.0

        height, width = modal.shape[-2:]
        poses, scores = [], []
        for person in people:
            pose = np.asarray(person.get("pose_keypoints_2d", []), dtype=np.float32)
            if pose.size == 0 or pose.size % 3 != 0:
                continue
            pose = pose.reshape(-1, 3)
            score = 0.0
            for x, y, confidence in pose:
                x_int, y_int = int(x), int(y)
                if confidence > 0 and 0 <= x_int < width and 0 <= y_int < height:
                    score += float(modal[y_int, x_int])
            poses.append(pose)
            scores.append(score)

        if not poses:
            return np.zeros((25, 3), dtype=np.float32), 0.0
        best_index = int(np.argmax(scores))
        return poses[best_index].astype(np.float32), float(scores[best_index])

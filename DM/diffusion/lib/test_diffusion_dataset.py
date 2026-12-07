import os
import csv
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTS = (".jpg", ".jpeg", ".png")


def _resolve_generated_dir(root_dir, preferred_name):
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


def _pil_bilinear_resample():
    if hasattr(Image, "Resampling"):
        return Image.Resampling.BILINEAR
    return Image.BILINEAR

def rgb_tensor(img, size):
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5],
        ),
    ])(img)

clip_tf = transforms.Compose([
    transforms.Resize(
        (224, 224),
        interpolation=transforms.InterpolationMode.BILINEAR,
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.48145466, 0.4578275, 0.40821073],
        std=[0.26862954, 0.26130258, 0.27577711],
    ),
])

def mask_tensor_01(mask_img, size):
    return transforms.Compose([
        transforms.Resize(
            (size, size),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.ToTensor(),
    ])(mask_img).to(dtype=torch.float32).clamp(0.0, 1.0)

def _fit_pil_to_size(img, size):
    if img.size == tuple(size):
        return img
    return img.resize(tuple(size), resample=_pil_bilinear_resample())

def _bbox_from_pred_masks(
    pred_vis_img,
    pred_invis_img,
    rgb_size,
    threshold=0.4,
    padding_ratio=0.10,
    padding_pixels=0,
):
    width, height = map(int, rgb_size)
    vis = np.asarray(pred_vis_img, dtype=np.float32) / 255.0
    invis = np.asarray(pred_invis_img, dtype=np.float32) / 255.0
    union = np.maximum(vis, invis) >= float(threshold)

    ys, xs = np.where(union)
    if len(xs) == 0 or len(ys) == 0:
        return (0, 0, width, height)

    raw_left = int(xs.min())
    raw_top = int(ys.min())
    raw_right = int(xs.max()) + 1
    raw_bottom = int(ys.max()) + 1
    bbox_w = max(1, raw_right - raw_left)
    bbox_h = max(1, raw_bottom - raw_top)

    pad = int(round(max(bbox_w, bbox_h) * float(padding_ratio))) + int(padding_pixels)
    left = max(0, raw_left - pad)
    top = max(0, raw_top - pad)
    right = min(width, raw_right + pad)
    bottom = min(height, raw_bottom + pad)

    if right <= left or bottom <= top:
        return (0, 0, width, height)
    return (left, top, right, bottom)

def _square_pad_pil(img, fill=0):
    w, h = img.size
    side = max(int(w), int(h), 1)
    pad_left = (side - int(w)) // 2
    pad_top = (side - int(h)) // 2
    pad_right = side - int(w) - pad_left
    pad_bottom = side - int(h) - pad_top

    if img.mode == "RGB":
        fill_color = (0, 0, 0) if fill == 0 else fill
    else:
        fill_color = int(fill)

    canvas = Image.new(img.mode, (side, side), color=fill_color)
    canvas.paste(img, (pad_left, pad_top))
    return canvas, (pad_left, pad_top, pad_right, pad_bottom, side)


class AHPDataset(Dataset):
    def __init__(self, args):
        self.img_size = args.resolution
        self.root_dir = args.input_path

        ## bbox crop
        self.bbox_crop_mask_threshold = 0.4
        self.bbox_crop_padding_ratio = 0.1
        self.bbox_crop_padding_pixels = 0

        ## input RGB
        self.rgb_dir = os.path.join(self.root_dir, "rgb")

        ## predicted visible / invisible masks
        vis_prob_root = getattr(args, "vis_prob_root", None)
        invis_prob_root = getattr(args, "invis_prob_root", None)
        if (vis_prob_root is None) != (invis_prob_root is None):
            raise ValueError("--vis_prob_root and --invis_prob_root must be provided together")
        if vis_prob_root is not None:
            for option, directory in (("--vis_prob_root", vis_prob_root),
                                      ("--invis_prob_root", invis_prob_root)):
                if not os.path.isdir(directory):
                    raise FileNotFoundError(f"Invalid {option} directory: {directory}")
            self.vis_control_dir = vis_prob_root
            self.invis_control_dir = invis_prob_root
        else:
            self.vis_control_dir = _resolve_generated_dir(self.root_dir, "pred_vis_prob")
            self.invis_control_dir = _resolve_generated_dir(self.root_dir, "pred_invis_prob")

        # VQA result
        self.vqa_csv_path = os.path.join(self.root_dir, "vqa_blip_all.csv")
        self.caption_dict = self._load_vqa_csv(self.vqa_csv_path) if os.path.exists(self.vqa_csv_path) else {}

        self.file_list = sorted([
            f for f in os.listdir(self.rgb_dir)
            if f.lower().endswith(IMG_EXTS)
        ])

    def __len__(self):
        return len(self.file_list)

    def _load_vqa_csv(self, csv_path):
        caption_dict = {}
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                file_name = str(row["file_name"]).strip()
                caption = str(row["vqa_caption"]).strip()
                stem, _ = os.path.splitext(file_name)
                if len(stem) == 0:
                    continue
                caption_dict[stem] = caption
        return caption_dict

    def _find_path(self, folder, filename):
        stem, _ = os.path.splitext(filename)
        candidates = [
            os.path.join(folder, filename),
            os.path.join(folder, stem + ".png"),
            os.path.join(folder, stem + ".jpg"),
            os.path.join(folder, stem + ".jpeg"),
        ]
        for path in candidates:
            if os.path.exists(path):
                return path

    def _get_caption(self, filename):
        stem, _ = os.path.splitext(filename)
        return self.caption_dict.get(stem, "")

    def _load_mask_pil(self, folder, filename):
        mask_path = self._find_path(folder, filename)
        with Image.open(mask_path) as img:
            return img.convert("L")

    def __getitem__(self, idx):
        filename = self.file_list[idx]
        stem, _ = os.path.splitext(filename)

        rgb_path = self._find_path(self.rgb_dir, filename)
        with Image.open(rgb_path) as img:
            rgb_img = img.convert("RGB")

        orig_w, orig_h = rgb_img.size
        orig_size = torch.tensor([orig_w, orig_h], dtype=torch.long)

        pred_vis_orig = self._load_mask_pil(self.vis_control_dir, filename)
        pred_invis_orig = self._load_mask_pil(self.invis_control_dir, filename)
        pred_vis_aligned = _fit_pil_to_size(pred_vis_orig, rgb_img.size)
        pred_invis_aligned = _fit_pil_to_size(pred_invis_orig, rgb_img.size)

        crop_bbox = _bbox_from_pred_masks(
            pred_vis_aligned,
            pred_invis_aligned,
            rgb_size=rgb_img.size,
            threshold=self.bbox_crop_mask_threshold,
            padding_ratio=self.bbox_crop_padding_ratio,
            padding_pixels=self.bbox_crop_padding_pixels,
        )

        crop_bbox_t = torch.tensor(crop_bbox, dtype=torch.long)
        rgb_crop = rgb_img.crop(crop_bbox)
        pred_vis_crop = pred_vis_aligned.crop(crop_bbox)
        pred_invis_crop = pred_invis_aligned.crop(crop_bbox)

        rgb_model_img, square_pad_info = _square_pad_pil(rgb_crop, fill=0)
        pred_vis_model_img, _ = _square_pad_pil(pred_vis_crop, fill=0)
        pred_invis_model_img, _ = _square_pad_pil(pred_invis_crop, fill=0)

        occ_src_img = rgb_tensor(rgb_model_img, self.img_size)
        occ_src_clip_img = clip_tf(rgb_model_img)
        pred_vis_mask_01 = mask_tensor_01(pred_vis_model_img, self.img_size)
        pred_invis_mask_01 = mask_tensor_01(pred_invis_model_img, self.img_size)

        return {
            "occ_src_img": occ_src_img,
            "occ_src_clip_img": occ_src_clip_img,
            "pred_vis_mask_01": pred_vis_mask_01,
            "pred_invis_mask_01": pred_invis_mask_01,

            "occ_src_caption": self._get_caption(filename),
            "filename": filename,

            "name": stem,
            "orig_size": orig_size,
            "crop_bbox": crop_bbox_t,
            "square_pad_info": torch.tensor(square_pad_info, dtype=torch.long),
        }

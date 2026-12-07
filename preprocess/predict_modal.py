import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

IMAGE_EXTENSIONS = (".png", ".jpg")

class SamInput:
    def __init__(self, image_tensor, box_tensor, original_size, output_path):
        self.image_tensor = image_tensor
        self.box_tensor = box_tensor
        self.original_size = original_size
        self.output_path = output_path

def str_to_bool(value):
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"true", "t", "1", "yes", "y"}:
        return True
    if normalized in {"false", "f", "0", "no", "n"}:
        return False
    print(f"[ERROR] Invalid --use_keypoints value: {value}")
    return False

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--sam_ckpt", required=True)
    parser.add_argument("--image_root", required=True)
    parser.add_argument("--use_keypoints", required=True, type=str_to_bool)
    parser.add_argument("--npz_root", default="")
    parser.add_argument("--mask_root", default="")
    parser.add_argument("--bbox_noise", type=float, default=0.05)
    parser.add_argument("--sam_type", default="vit_h", choices=["vit_b", "vit_l", "vit_h"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    return parser.parse_args()

def resolve_device(device, gpu):
    if device == "cuda":
        device = f"cuda:{gpu}"
    if device.startswith("cuda") and not torch.cuda.is_available():
        print(f"[ERROR] CUDA unavailable: {device}")
        return None
    return device

def ensure_parent(path):
    path.parent.mkdir(parents=True, exist_ok=True)

def prepare_image(image_array, transform, device):
    transformed = transform.apply_image(image_array)
    tensor = torch.as_tensor(transformed, device=device)
    return tensor.permute(2, 0, 1).contiguous()

def bbox_from_points(points_xy, height, width, padding_ratio=0.10):
    points_xy = np.asarray(points_xy, dtype=np.float32)
    if points_xy.size == 0:
        return None
    if points_xy.ndim != 2 or points_xy.shape[1] != 2:
        print(f"[WARN] Invalid point shape: {points_xy.shape}")
        return None
    finite = np.isfinite(points_xy).all(axis=1)
    points_xy = points_xy[finite]
    if points_xy.size == 0:
        return None
    x_min = float(points_xy[:, 0].min())
    y_min = float(points_xy[:, 1].min())
    x_max = float(points_xy[:, 0].max())
    y_max = float(points_xy[:, 1].max())
    box_width = max(1.0, x_max - x_min)
    box_height = max(1.0, y_max - y_min)
    padding = float(padding_ratio) * max(box_width, box_height)
    x1 = np.clip(x_min - padding, 0.0, float(width - 1))
    y1 = np.clip(y_min - padding, 0.0, float(height - 1))
    x2 = np.clip(x_max + padding, 0.0, float(width - 1))
    y2 = np.clip(y_max + padding, 0.0, float(height - 1))
    if x2 <= x1:
        x2 = min(float(width - 1), x1 + 1.0)
    if y2 <= y1:
        y2 = min(float(height - 1), y1 + 1.0)
    return np.array([[x1, y1, x2, y2]], dtype=np.float32)

def bbox_from_pose(keypoints, height, width, padding_ratio=0.10, joint_schema="coco"):
    if joint_schema != "coco":
        print(f"[WARN] Unsupported joint schema: {joint_schema}")
        return None
    keypoints = np.asarray(keypoints)
    if keypoints.ndim != 2 or keypoints.shape[1] < 2:
        print(f"[WARN] Invalid keypoint shape: {keypoints.shape}")
        return None
    xy = keypoints[:, :2].astype(np.float32)
    if keypoints.shape[1] >= 3:
        visible = keypoints[:, 2] > 0
    else:
        visible = np.ones(len(keypoints), dtype=bool)
    visible &= np.isfinite(xy).all(axis=1)
    visible &= ~np.all(xy == 0, axis=1)
    return bbox_from_points(xy[visible], height, width, padding_ratio)

def bbox_from_mask(mask_array, height, width, padding_ratio=0.10):
    mask_array = np.asarray(mask_array)
    if mask_array.ndim == 3:
        mask_array = mask_array[..., 0]
    ys, xs = np.where(mask_array > 0)
    if xs.size == 0 or ys.size == 0:
        return None
    points = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    return bbox_from_points(points, height, width, padding_ratio)

def add_bbox_noise(bbox, height, width, noise=0.05):
    if noise < 0:
        print("[WARN] Negative bbox_noise changed to 0")
        noise = 0
    if noise == 0:
        return bbox.astype(np.float32, copy=True)
    x1, y1, x2, y2 = [float(value) for value in bbox[0]]
    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)
    scale_x = 1.0 + float(np.random.uniform(-noise, noise))
    scale_y = 1.0 + float(np.random.uniform(-noise, noise))
    shift_x = float(np.random.uniform(-noise, noise) * box_width)
    shift_y = float(np.random.uniform(-noise, noise) * box_height)
    center_x = (x1 + x2) * 0.5 + shift_x
    center_y = (y1 + y2) * 0.5 + shift_y
    new_width = max(1.0, box_width * scale_x)
    new_height = max(1.0, box_height * scale_y)
    new_x1 = np.clip(center_x - new_width * 0.5, 0.0, float(width - 1))
    new_y1 = np.clip(center_y - new_height * 0.5, 0.0, float(height - 1))
    new_x2 = np.clip(center_x + new_width * 0.5, 0.0, float(width - 1))
    new_y2 = np.clip(center_y + new_height * 0.5, 0.0, float(height - 1))
    if new_x2 <= new_x1:
        new_x2 = min(float(width - 1), new_x1 + 1.0)
    if new_y2 <= new_y1:
        new_y2 = min(float(height - 1), new_y1 + 1.0)
    return np.array([[new_x1, new_y1, new_x2, new_y2]], dtype=np.float32)

def resolve_image_path(image_root, relative_path):
    relative = Path(str(relative_path))
    if relative.is_absolute() and relative.is_file():
        return relative
    direct = image_root / relative
    if direct.is_file():
        return direct
    stem_path = direct.with_suffix("") if direct.suffix else direct
    for extension in IMAGE_EXTENSIONS:
        candidate = stem_path.with_suffix(extension)
        if candidate.is_file():
            return candidate
    return None

def collect_npz_files(npz_root):
    if npz_root.is_file():
        if npz_root.suffix.lower() != ".npz":
            print(f"[ERROR] Invalid NPZ file: {npz_root}")
            return []
        return [npz_root]
    if not npz_root.is_dir():
        print(f"[ERROR] NPZ path not found: {npz_root}")
        return []
    files = sorted(npz_root.rglob("*.npz"))
    if not files:
        print(f"[ERROR] No NPZ files: {npz_root}")
    return files

def collect_mask_files(mask_root):
    if not mask_root.is_dir():
        print(f"[ERROR] Mask root not found: {mask_root}")
        return []
    files = sorted(path for path in mask_root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        print(f"[ERROR] No mask files: {mask_root}")
    return files

def make_sam_input(image_array, bbox, output_path, transform, device):
    image_tensor = prepare_image(image_array, transform, device)
    transformed_box = transform.apply_boxes(bbox, image_array.shape[:2])
    box_tensor = torch.as_tensor(transformed_box, dtype=torch.float32, device=device)
    return SamInput(image_tensor, box_tensor, (int(image_array.shape[0]), int(image_array.shape[1])), output_path)

def run_sam_batch(sam, samples):
    if not samples:
        return 0
    model_inputs = [{"image": sample.image_tensor, "boxes": sample.box_tensor, "original_size": sample.original_size} for sample in samples]
    with torch.no_grad():
        outputs = sam(model_inputs, multimask_output=False)
    saved = 0
    for sample, output in zip(samples, outputs):
        mask = output["masks"].squeeze().detach().cpu().numpy().astype(np.uint8)
        ensure_parent(sample.output_path)
        Image.fromarray(mask * 255).save(sample.output_path)
        saved += 1
    return saved

def flush_batches(sam, pending, batch_size):
    saved = 0
    while len(pending) >= batch_size:
        chunk = pending[:batch_size]
        del pending[:batch_size]
        saved += run_sam_batch(sam, chunk)
    return saved

def process_keypoint_mode(sam, transform, device, image_root, npz_root, out_root, bbox_noise, batch_size):
    npz_files = collect_npz_files(npz_root)
    pending = []
    saved = 0
    skipped = 0
    for npz_path in npz_files:
        try:
            data = np.load(npz_path, allow_pickle=False)
        except Exception as exc:
            print(f"[WARN] Failed NPZ {npz_path}: {exc}")
            skipped += 1
            continue
        if "imgname" not in data or "part" not in data:
            print(f"[WARN] Missing imgname or part: {npz_path}")
            skipped += 1
            continue
        image_names = data["imgname"].astype(str)
        keypoints_all = data["part"]
        if len(image_names) != len(keypoints_all):
            print(f"[WARN] Length mismatch: {npz_path}")
            skipped += 1
            continue
        npz_subdir = npz_path.stem if len(npz_files) > 1 else ""
        iterator = zip(image_names, keypoints_all)
        for index, (image_name, keypoints) in enumerate(tqdm(iterator, total=len(image_names), desc=f"Keypoints: {npz_path.name}")):
            image_path = resolve_image_path(image_root, image_name)
            if image_path is None:
                print(f"[WARN] Image not found: {image_name}")
                skipped += 1
                continue
            try:
                image_array = np.asarray(Image.open(image_path).convert("RGB"))
                height, width = image_array.shape[:2]
                bbox = bbox_from_pose(keypoints, height, width)
                if bbox is None:
                    print(f"[WARN] No visible keypoints: {image_name}")
                    skipped += 1
                    continue
                bbox = add_bbox_noise(bbox, height, width, bbox_noise)
                relative_image = Path(str(image_name))
                if relative_image.is_absolute():
                    relative_image = Path(relative_image.name)
                output_name = f"{relative_image.stem}_{index}.png"
                output_path = out_root / npz_subdir / relative_image.parent / output_name
                pending.append(make_sam_input(image_array, bbox, output_path, transform, device))
                saved += flush_batches(sam, pending, batch_size)
            except Exception as exc:
                print(f"[WARN] Failed sample {image_name}: {exc}")
                skipped += 1
    if pending:
        saved += run_sam_batch(sam, pending)
    return saved, skipped

def process_mask_mode(sam, transform, device, image_root, mask_root, out_root, bbox_noise, batch_size):
    mask_files = collect_mask_files(mask_root)
    pending = []
    saved = 0
    skipped = 0
    for mask_path in tqdm(mask_files, desc="Masks"):
        relative_mask = mask_path.relative_to(mask_root)
        image_path = resolve_image_path(image_root, relative_mask)
        if image_path is None:
            print(f"[WARN] Image not found: {relative_mask}")
            skipped += 1
            continue
        try:
            image = Image.open(image_path).convert("RGB")
            image_array = np.asarray(image)
            height, width = image_array.shape[:2]
            mask = Image.open(mask_path).convert("L")
            if mask.size != image.size:
                resampling = getattr(Image, "Resampling", Image)
                mask = mask.resize(image.size, resampling.NEAREST)
            bbox = bbox_from_mask(np.asarray(mask), height, width)
            if bbox is None:
                print(f"[WARN] Empty mask: {mask_path}")
                skipped += 1
                continue
            bbox = add_bbox_noise(bbox, height, width, bbox_noise)
            output_path = out_root / relative_mask.with_suffix(".png")
            pending.append(make_sam_input(image_array, bbox, output_path, transform, device))
            saved += flush_batches(sam, pending, batch_size)
        except Exception as exc:
            print(f"[WARN] Failed mask {mask_path}: {exc}")
            skipped += 1
    if pending:
        saved += run_sam_batch(sam, pending)
    return saved, skipped

def validate_args(args):
    valid = True
    if args.batch_size < 1:
        print("[ERROR] batch_size must be at least 1")
        valid = False
    if args.bbox_noise < 0:
        print("[ERROR] bbox_noise must be non-negative")
        valid = False
    if args.use_keypoints and not args.npz_root:
        print("[ERROR] npz_root is required")
        valid = False
    if not args.use_keypoints and not args.mask_root:
        print("[ERROR] mask_root is required")
        valid = False
    return valid

def main():
    args = parse_args()
    if not validate_args(args):
        return
    device = resolve_device(args.device, args.gpu)
    if device is None:
        return
    image_root = Path(args.image_root).expanduser().resolve()
    out_root = Path(args.out_root).expanduser().resolve()
    sam_ckpt = Path(args.sam_ckpt).expanduser().resolve()
    if not image_root.is_dir():
        print(f"[ERROR] Image root not found: {image_root}")
        return
    if not sam_ckpt.is_file():
        print(f"[ERROR] SAM checkpoint not found: {sam_ckpt}")
        return
    out_root.mkdir(parents=True, exist_ok=True)
    try:
        from segment_anything import sam_model_registry
        from segment_anything.utils.transforms import ResizeLongestSide
    except ModuleNotFoundError:
        print("[ERROR] segment_anything is not installed")
        return
    sam = sam_model_registry[args.sam_type](checkpoint=str(sam_ckpt))
    sam.to(device=device)
    sam.eval()
    transform = ResizeLongestSide(sam.image_encoder.img_size)
    if args.use_keypoints:
        saved, skipped = process_keypoint_mode(sam, transform, device, image_root, Path(args.npz_root).expanduser().resolve(), out_root, args.bbox_noise, args.batch_size)
    else:
        saved, skipped = process_mask_mode(sam, transform, device, image_root, Path(args.mask_root).expanduser().resolve(), out_root, args.bbox_noise, args.batch_size)
    print(f"[DONE] saved masks: {saved}")
    print(f"[INFO] skipped samples: {skipped}")
    print(f"[INFO] output: {out_root}")

if __name__ == "__main__":
    main()

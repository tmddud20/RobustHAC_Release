import argparse
import csv
import math
import os
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from lavis.models import load_model_and_preprocess

IMG_EXTS = (".png", ".jpg")
GARMENTS = (
    "hat",
    "sunglasses",
    "upper-clothes",
    "skirt",
    "pants",
    "dress",
    "belt",
    "shoes",
    "bag",
    "scarf",
)

_VQA_TRAILING_BAD_WORDS = {
    "and", "or", "with", "in", "of", "on", "to", "for", "by", "at"
}
_VQA_NON_POSE_ANSWERS = {
    "short", "tall", "young", "old", "male", "female", "man", "woman",
    "person", "adult", "child", "boy", "girl",
}

def remove_extension(file_name):
    return str(Path(file_name).with_suffix(""))

def find_image_path(folder, file_name):
    folder = Path(folder)
    supplied = Path(file_name)

    candidates = []
    if supplied.suffix:
        candidates.append(folder / file_name)
        stem = supplied.stem
        candidates.extend(folder / f"{stem}{ext}" for ext in IMG_EXTS)
    else:
        candidates.extend(folder / f"{file_name}{ext}" for ext in IMG_EXTS)

    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            return candidate

def make_vqa_input_pil(
    input_path,
    mask_path=None,
    img_size=256,
    use_mask=True,
):
    image = Image.open(input_path).convert("RGB")
    resampling = getattr(Image, "Resampling", Image)
    image = image.resize((img_size, img_size), resampling.BILINEAR)

    if not use_mask or mask_path is None:
        return image

    mask = Image.open(mask_path).convert("L")
    mask = mask.resize((img_size, img_size), resampling.NEAREST)

    image_np = np.asarray(image, dtype=np.uint8)
    mask_np = np.asarray(mask, dtype=np.float32) / 255.0
    masked_np = (image_np * mask_np[..., None]).astype(np.uint8)
    return Image.fromarray(masked_np)

def chunks(items, batch_size):
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]

def load_done_set(csv_path):
    path = Path(csv_path)
    if not path.is_file() or path.stat().st_size == 0:
        return set()

    done = set()
    try:
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                file_name = (row.get("file_name") or "").strip()
                caption = (row.get("vqa_caption") or "").strip()
                if file_name and caption:
                    done.add(remove_extension(file_name))
    except Exception as exc:
        print(f"[ERROR] Cannot read resume CSV {path}: {exc}")
        return set()
    return done

def ensure_trailing_newline(csv_path):
    path = Path(csv_path)
    if not path.is_file() or path.stat().st_size == 0:
        return
    with path.open("rb+") as handle:
        handle.seek(-1, os.SEEK_END)
        if handle.read(1) not in (b"\n", b"\r"):
            handle.write(b"\n")

def load_file_names(imageset_path, input_dir):
    if imageset_path is not None:
        path = Path(imageset_path)
        if not path.is_file():
            print(f"[ERROR] Image-set file does not exist: {path}")
            return []
        with path.open("r", encoding="utf-8") as handle:
            return [line.strip() for line in handle if line.strip()]

    input_path = Path(input_dir)
    names = sorted(
        item.name for item in input_path.iterdir()
        if item.is_file() and item.suffix.lower() in IMG_EXTS
    )
    if not names:
        print(f"[ERROR] No supported images found in {input_path}")
        return []
    return names

def _vqa_norm_space(value):
    return re.sub(r"\s+", " ", str(value or "")).strip()

def _vqa_is_bad_answer(value):
    text = _vqa_norm_space(value).lower()
    return text in {
        "", "unknown", "none", "no", "n/a", "not sure", "unclear",
        "cannot tell", "can't tell", "not visible", "invisible",
    }

def _vqa_has_negative_meaning(value):
    text = _vqa_norm_space(value).lower()
    if not text:
        return False
    patterns = (
        r"^no\b", r"\bno\s+\w+", r"^not\b", r"\bnot wearing\b",
        r"\bwithout\b", r"\bnone\b",
    )
    return any(re.search(pattern, text) for pattern in patterns)

def _vqa_strip_bad_trailing_words(text):
    tokens = _vqa_norm_space(text).split()
    while tokens and tokens[-1].lower() in _VQA_TRAILING_BAD_WORDS:
        tokens.pop()
    return " ".join(tokens)

def _vqa_collapse_adjacent_repeated_ngrams(text, max_n=4):
    tokens = _vqa_norm_space(text).split()
    if not tokens:
        return ""

    changed = True
    while changed:
        changed = False
        for n in range(max_n, 0, -1):
            index = 0
            new_tokens = []
            while index < len(tokens):
                if (
                    index + 2 * n <= len(tokens)
                    and tokens[index:index + n] == tokens[index + n:index + 2 * n]
                ):
                    new_tokens.extend(tokens[index:index + n])
                    index += 2 * n
                    changed = True
                else:
                    new_tokens.append(tokens[index])
                    index += 1
            tokens = new_tokens
    return " ".join(tokens)

def _vqa_remove_boundary_repeated_ngrams(text, max_n=3):
    tokens = _vqa_norm_space(text).split()
    if len(tokens) <= 2:
        return " ".join(tokens)
    for n in range(min(max_n, len(tokens) // 2), 0, -1):
        if tokens[:n] == tokens[-n:]:
            tokens = tokens[:-n]
            break
    return " ".join(tokens)

def _vqa_remove_tail_if_redundant(text):
    tokens = _vqa_norm_space(text).split()
    if len(tokens) >= 4 and tokens[-1].lower() in [token.lower() for token in tokens[:-1]]:
        tokens = tokens[:-1]
    return " ".join(tokens)

def _vqa_remove_repeated_phrase_with_modifier(
    text,
    min_n=2,
    max_n=3,
):
    tokens = _vqa_norm_space(text).split()
    if len(tokens) < 2 * min_n + 1:
        return " ".join(tokens)

    for n in range(max_n, min_n - 1, -1):
        index = 0
        while index + n <= len(tokens):
            phrase = tokens[index:index + n]
            other = index + n
            while other + n <= len(tokens):
                if tokens[other:other + n] == phrase:
                    start = max(other - 1, index + n)
                    return " ".join(tokens[:start] + tokens[other + n:])
                other += 1
            index += 1
    return " ".join(tokens)

def _vqa_clean_fragment(value):
    text = str(value or "").lower().strip(" .,!?:;\"'")
    text = re.sub(r"\bstyle\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bfacial hair\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:he|she) has\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:it|this) is\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:the|this) person is\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:the|this) person has\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:man|woman|person|he|she)\s+is\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bis\s+made\s+of\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bis\s+[\w\s-]+?\s+in\s+color\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bone\s+in\s+air\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*is\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bis\s+(rolled\s+up|cuffed|tucked\s+in|striped|plaid|knitted|crocheted)\b", r"\1", text, flags=re.IGNORECASE)

    text = _vqa_norm_space(text)
    text = _vqa_strip_bad_trailing_words(text)
    text = _vqa_collapse_adjacent_repeated_ngrams(text)
    text = _vqa_remove_boundary_repeated_ngrams(text)
    text = _vqa_remove_repeated_phrase_with_modifier(text)
    text = _vqa_remove_tail_if_redundant(text)
    return _vqa_norm_space(_vqa_strip_bad_trailing_words(text))

def _vqa_garment_label(garment):
    return "top" if garment == "upper-clothes" else garment.replace("-", " ")

def _vqa_clean_garment_item(
    garment,
    kind,
    color,
    style,
    drop_one_token_garments=False,
):
    if _vqa_has_negative_meaning(kind):
        return ""

    kind_clean = _vqa_clean_fragment(kind)
    color_clean = _vqa_clean_fragment(color)
    style_clean = _vqa_clean_fragment(style)
    if _vqa_has_negative_meaning(kind_clean):
        return ""

    clean_parts = [
        part for part in (color_clean, kind_clean, style_clean)
        if not _vqa_is_bad_answer(part) and not _vqa_has_negative_meaning(part)
    ]
    if not clean_parts:
        return ""

    label = _vqa_garment_label(garment)
    has_kind = not _vqa_is_bad_answer(kind_clean) and not _vqa_has_negative_meaning(kind_clean)
    desc = _vqa_norm_space(" ".join(clean_parts))

    if not has_kind and label and label not in desc.split():
        desc = _vqa_norm_space(f"{desc} {label}")

    desc = _vqa_strip_bad_trailing_words(desc)
    desc = _vqa_collapse_adjacent_repeated_ngrams(desc)
    desc = _vqa_remove_boundary_repeated_ngrams(desc)
    desc = _vqa_remove_repeated_phrase_with_modifier(desc)
    desc = _vqa_remove_tail_if_redundant(desc)
    desc = _vqa_norm_space(_vqa_strip_bad_trailing_words(desc))

    if not desc or _vqa_has_negative_meaning(desc):
        return ""
    if drop_one_token_garments and len(desc.split()) == 1 and desc != label:
        return ""
    return desc

def _vqa_unique_nonempty_in_order(items):
    seen = set()
    result = []
    for item in items:
        item = _vqa_norm_space(item)
        key = re.sub(r"[^\w\s]", "", item.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            result.append(item)
    return result

def _vqa_clean_pose(pose):
    text = _vqa_clean_fragment(pose)
    if (
        _vqa_is_bad_answer(text)
        or _vqa_has_negative_meaning(text)
        or text in _VQA_NON_POSE_ANSWERS
    ):
        return ""
    return _vqa_strip_bad_trailing_words(text)

def _vqa_build_compact_caption(
    gender,
    hair_color,
    hair_style,
    has_facial_hair,
    facial_hair,
    pose,
    garment_descriptions,
    max_garments=0,
    drop_woman_facial_hair=True,
):
    gender_clean = _vqa_clean_fragment(gender)
    if gender_clean not in {"man", "woman"}:
        gender_clean = "person"

    attrs = [f"A {gender_clean}"]
    hair_parts = [
        part for part in (_vqa_clean_fragment(hair_color), _vqa_clean_fragment(hair_style))
        if not _vqa_is_bad_answer(part) and not _vqa_has_negative_meaning(part)
    ]
    if hair_parts:
        hair = _vqa_remove_tail_if_redundant(
            _vqa_remove_boundary_repeated_ngrams(
                _vqa_collapse_adjacent_repeated_ngrams(" ".join(hair_parts))
            )
        )
        attrs.append("bald" if "bald" in hair.split() else f"{hair} hair")

    facial_hair_clean = _vqa_clean_fragment(facial_hair)
    if "yes" in str(has_facial_hair or "").lower():
        if not (drop_woman_facial_hair and gender_clean == "woman"):
            if not _vqa_is_bad_answer(facial_hair_clean) and not _vqa_has_negative_meaning(facial_hair_clean):
                attrs.append(facial_hair_clean)

    pose_clean = _vqa_clean_pose(pose)
    if pose_clean:
        attrs.append(pose_clean)

    garments = _vqa_unique_nonempty_in_order(garment_descriptions)
    if max_garments > 0:
        garments = garments[:max_garments]
    if garments:
        attrs.append("wearing " + ", ".join(garments))

    caption = _vqa_norm_space(
        _vqa_strip_bad_trailing_words(
            _vqa_collapse_adjacent_repeated_ngrams(", ".join(attrs))
        )
    )
    if caption:
        caption = caption[0].upper() + caption[1:]
    return caption if caption.endswith(".") else caption + "."

@torch.no_grad()
def extract_vqa_caption_batch_from_pil(
    raw_images,
    vqa_model,
    vis_processors,
    txt_processors,
    device="cuda:0",
    max_garments=0,
    drop_one_token_garments=False,
    drop_woman_facial_hair=True,
):
    if not raw_images:
        return []

    images = torch.cat(
        [vis_processors["eval"](image).unsqueeze(0) for image in raw_images],
        dim=0,
    ).to(device)
    batch_size = len(raw_images)

    def ask_batch(questions, image_indices=None):
        if image_indices is None:
            current_images = images
            current_size = batch_size
        else:
            current_images = images[list(image_indices)]
            current_size = len(image_indices)

        if current_size == 0:
            return []
        if isinstance(questions, str):
            text_inputs = [txt_processors["eval"](questions)] * current_size
        else:
            if len(questions) != current_size:
                print("[ERROR] The number of questions does not match the selected images.")
                return [""] * current_size
            text_inputs = [txt_processors["eval"](question) for question in questions]

        return vqa_model.predict_answers(
            samples={"image": current_images, "text_input": text_inputs},
            inference_method="generate",
        )

    genders = ask_batch("Is this person a man or a woman?")
    hair_colors = ask_batch("What is the hair color of this person?")
    hair_styles = ask_batch("What is the hair style of this person?")
    has_facial_hair = ask_batch("Does this person have facial hair?")
    poses = ask_batch("Describe the pose of this person.")

    facial_hair = [""] * batch_size
    beard_indices = [
        index for index, answer in enumerate(has_facial_hair)
        if "yes" in str(answer or "").lower()
    ]
    if beard_indices:
        beard_answers = ask_batch(
            "How is the facial hair of this person?",
            image_indices=beard_indices,
        )
        for index, answer in zip(beard_indices, beard_answers):
            facial_hair[index] = answer

    garment_descriptions = [[] for _ in range(batch_size)]
    for garment in GARMENTS:
        has_garment = ask_batch(f"Is this person wearing {garment}?")
        yes_indices = [
            index for index, answer in enumerate(has_garment)
            if "yes" in str(answer or "").lower()
        ]
        if not yes_indices:
            continue

        kinds = ask_batch(
            f"What {garment} is the person wearing?",
            image_indices=yes_indices,
        )
        colors = ask_batch(
            [f"What is the color of the {kind} {garment}?" for kind in kinds],
            image_indices=yes_indices,
        )
        styles = ask_batch(
            [f"What is the style of the {kind} {garment}?" for kind in kinds],
            image_indices=yes_indices,
        )

        for local_index, global_index in enumerate(yes_indices):
            desc = _vqa_clean_garment_item(
                garment=garment,
                kind=kinds[local_index],
                color=colors[local_index],
                style=styles[local_index],
                drop_one_token_garments=drop_one_token_garments,
            )
            if desc and not _vqa_is_bad_answer(desc):
                garment_descriptions[global_index].append(desc)

    return [
        _vqa_build_compact_caption(
            gender=genders[index],
            hair_color=hair_colors[index],
            hair_style=hair_styles[index],
            has_facial_hair=has_facial_hair[index],
            facial_hair=facial_hair[index],
            pose=poses[index],
            garment_descriptions=garment_descriptions[index],
            max_garments=max_garments,
            drop_woman_facial_hair=drop_woman_facial_hair,
        )
        for index in range(batch_size)
    ]

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb_dir", required=True)
    parser.add_argument("--modal_dir", required=True)
    parser.add_argument("--imageset", default=None)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_garments", type=int, default=0)
    parser.add_argument("--drop_one_token_garments", action="store_true")
    parser.add_argument("--keep_woman_facial_hair", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()

def main():
    args = parse_args()

    input_dir = Path(args.rgb_dir)
    modal_dir = Path(args.modal_dir)
    if not input_dir.is_dir():
        print(f"[ERROR] RGB directory does not exist: {input_dir}")
        return
    if not modal_dir.is_dir():
        print(f"[ERROR] Modal-mask directory does not exist: {modal_dir}")
        return

    imageset_path = Path(args.imageset) if args.imageset else None
    file_names = load_file_names(imageset_path, input_dir)
    output_path = Path(args.out_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    done = load_done_set(output_path) if args.resume else set()
    target_names = [name for name in file_names if remove_extension(name) not in done]

    print(f"[INFO] rgb_dir: {input_dir}")
    print(f"[INFO] modal_dir: {modal_dir}")
    print(f"[INFO] imageset: {imageset_path or '[scan rgb_dir]'}")
    print(f"[INFO] out_csv: {output_path}")
    print(f"[INFO] img_size: {args.img_size}")
    print(f"[INFO] batch_size: {args.batch_size}")
    print(f"[INFO] device: {args.device}")
    print(f"[INFO] total files: {len(file_names)}")
    print(f"[INFO] already done: {len(done)}")
    print(f"[INFO] remaining: {len(target_names)}")

    model, vis_processors, txt_processors = load_model_and_preprocess(
        name="blip_vqa",
        model_type="vqav2",
        is_eval=True,
        device=args.device,
    )
    model.eval()

    append = args.resume and output_path.is_file() and output_path.stat().st_size > 0
    if append:
        ensure_trailing_newline(output_path)
    mode = "a" if append else "w"
    write_header = not append

    total_batches = math.ceil(len(target_names) / args.batch_size) if target_names else 0
    saved_count = 0
    with output_path.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file_name", "vqa_caption"])
        if write_header:
            writer.writeheader()

        for batch_names in tqdm(
            chunks(target_names, args.batch_size),
            total=total_batches,
            desc="Generating compact VQA captions",
        ):
            images = []
            valid_names = []

            for file_name in batch_names:
                try:
                    image_path = find_image_path(input_dir, file_name)
                    mask_path = find_image_path(modal_dir, file_name)
                    images.append(
                        make_vqa_input_pil(
                            input_path=image_path,
                            mask_path=mask_path,
                            img_size=args.img_size,
                            use_mask=True,
                        )
                    )
                    valid_names.append(file_name)
                except Exception as exc:
                    print(f"[WARN] Skipping {file_name}: {exc}")

            if not images:
                continue

            try:
                captions = extract_vqa_caption_batch_from_pil(
                    raw_images=images,
                    vqa_model=model,
                    vis_processors=vis_processors,
                    txt_processors=txt_processors,
                    device=args.device,
                    max_garments=args.max_garments,
                    drop_one_token_garments=args.drop_one_token_garments,
                    drop_woman_facial_hair=not args.keep_woman_facial_hair,
                )

                for file_name, caption in zip(valid_names, captions):
                    caption = caption
                    writer.writerow({"file_name": remove_extension(file_name), "vqa_caption": caption})
                    saved_count += 1
                handle.flush()

            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    print("[ERROR] CUDA out of memory. Retry with a smaller --batch_size.")
                    if args.device.startswith("cuda"):
                        torch.cuda.empty_cache()
                else:
                    print(f"[ERROR] Batch failed: {exc}")
            except Exception as exc:
                print(f"[ERROR] Batch failed: {exc}")

    print(f"[DONE] saved to {output_path}")
    print(f"[INFO] newly saved rows: {saved_count}")
    print(f"[INFO] requested remaining rows: {len(target_names)}")

if __name__ == "__main__":
    main()

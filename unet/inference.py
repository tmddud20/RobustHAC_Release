import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
import utils


def net_forward_aw_sdm(model, prior_features, input_patch):
    prior_features = {level: feature.detach().cuda(non_blocking=True) for level, feature in prior_features.items()}
    input_tensor = torch.from_numpy(input_patch.astype(np.float32)).unsqueeze(0).permute(0, 3, 1, 2).cuda(non_blocking=True)
    with torch.no_grad():
        output = model.model(input_tensor, prior_features)

    return torch.sigmoid(output[0]).cpu().numpy()


def resize_mask(mask, size, interp):
    if interp == "linear":
        return cv2.resize(mask.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    if interp == "linear_th":
        resized = cv2.resize(mask.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
        return (resized > 0.5).astype(np.uint8)
    if interp == "nearest":
        return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


def recover_mask(mask, bbox, height, width, interp):
    size = int(bbox[2])
    if interp == "linear":
        resized = cv2.resize(mask.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    elif interp == "linear_th":
        resized = cv2.resize(mask.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
        resized = (resized > 0.5).astype(np.uint8)
    elif interp == "nearest":
        resized = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)

    x_offset, y_offset = int(bbox[0]), int(bbox[1])
    return utils.crop_padding(resized, [-x_offset, -y_offset, width, height], pad_value=(0,))


def recover_rgb(rgb, bbox, height, width, interp):
    size = int(bbox[2])
    if interp == "linear":
        resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    elif interp == "cubic":
        resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_CUBIC)
    elif interp == "lanczos":
        resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LANCZOS4)

    x_offset, y_offset = int(bbox[0]), int(bbox[1])
    return utils.crop_padding(resized, [-x_offset, -y_offset, width, height], pad_value=(255, 255, 255))


def patch_to_fullimage(patches, bboxes, height, width, interp):
    outputs = []
    for patch, bbox in zip(patches, bboxes):
        if patch.ndim == 2:
            outputs.append(recover_mask(patch, bbox, height, width, interp))
        elif patch.ndim == 3:
            outputs.append(recover_rgb(patch, bbox, height, width, interp))
    return np.asarray(outputs)


def infer_amodal_aw_sdm_dp(model, image_fn, image, inmodal, category, bboxes, xy_score, input_size, th=0.5, args=None, prompt=None):
    del th, prompt
    if args is None:
        raise ValueError("args is required")
    if inmodal.ndim != 3 or inmodal.shape[0] != 1:
        raise ValueError(f"Expected inmodal [1,H,W], got {inmodal.shape}")
    if len(bboxes) != 1:
        raise ValueError(f"Fixed mask inference expects one bbox, got {len(bboxes)}")

    bbox = bboxes[0]
    transform = transforms.ToTensor()
    cropped_image = utils.crop_padding(image, bbox, pad_value=(0, 0, 0))
    rgb = transform(cropped_image).unsqueeze(0)

    mask_crop = utils.crop_padding(inmodal[0], bbox, pad_value=(0,))
    mask_crop_tensor = torch.from_numpy(mask_crop.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    seed = int(getattr(args, "seed", 42))
    prior_features = model.get_pix2gestalt_res(rgb * 2.0 - 1.0, mask_crop_tensor, seed=seed)
    prior_features = {level: prior_features[level] for level in range(4)}

    from models.aw_sdm import add_interpolated_joints, generate_heatmap

    xy_score = torch.as_tensor(xy_score, dtype=torch.float32).unsqueeze(0)
    openpose_res = xy_score[:, :19].clone()
    _, height, width = inmodal.shape
    arrange = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (10, 11), (8, 12), (12, 13), (13, 14)]
    updated_tensor = add_interpolated_joints(openpose_res, arrange, int(args.model["sub_joint"]))
    valid_joint = updated_tensor[:, :, 2] > 0.05
    x = updated_tensor[:, :, 0].long().clamp(0, width - 1)
    y = updated_tensor[:, :, 1].long().clamp(0, height - 1)
    visible_uncertainty = generate_heatmap(valid_joint, x, y, height, width, default_radius=int(args.model["default_radius"]))

    visible_patch = utils.crop_padding(inmodal[0], bbox, pad_value=(0,))
    visible_patch = np.expand_dims(resize_mask(visible_patch, input_size, "linear_th"), axis=2)
    uncertainty_patch = utils.crop_padding(visible_uncertainty[0, 0].cpu().numpy(), bbox, pad_value=(0,))
    uncertainty_patch = np.expand_dims(resize_mask(uncertainty_patch, input_size, "linear"), axis=2)
    input_patch = np.concatenate([visible_patch, uncertainty_patch], axis=2)

    category_value = float(category[0]) if isinstance(category, (list, tuple, np.ndarray)) else float(category)
    prediction = net_forward_aw_sdm(model, prior_features, input_patch * category_value)
    return [prediction]

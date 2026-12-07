import numpy as np
from PIL import Image
import io
import cv2

def pil_loader(img_str):
    buff = io.BytesIO(img_str)
    return Image.open(buff).convert('RGB')

def combine_bbox(bboxes):
    '''
    bboxes: Nx4, xywh
    '''
    l = bboxes[:,0].min()
    u = bboxes[:,1].min()
    r = (bboxes[:,0] + bboxes[:,2]).max()
    b = (bboxes[:,1] + bboxes[:,2]).max()
    w = r - l
    h = b - u
    return np.array([l, u, w, h])

def mask_to_bbox(mask):
    mask = (mask == 1)
    if np.all(~mask):
        return [0, 0, 0, 0]
    if len(mask.shape) == 3:
        mask = mask[:, :, 0]
    assert len(mask.shape) == 2
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return [cmin.item(), rmin.item(), cmax.item() + 1 - cmin.item(), rmax.item() + 1 - rmin.item()] # xywh

def bbox_iou(b1, b2):
    '''
    b: (x1,y1,x2,y2)
    '''
    lx = max(b1[0], b2[0])
    rx = min(b1[2], b2[2])
    uy = max(b1[1], b2[1])
    dy = min(b1[3], b2[3])
    if rx <= lx or dy <= uy:
        return 0.
    else:
        interArea = (rx-lx)*(dy-uy)
        a1 = float((b1[2] - b1[0]) * (b1[3] - b1[1]))
        a2 = float((b2[2] - b2[0]) * (b2[3] - b2[1]))
        return interArea / (a1 + a2 - interArea)
    
def crop_padding(img, roi, pad_value):
    '''
    img: HxW or HxWxC np.ndarray
    roi: (x,y,w,h)
    pad_value: [b,g,r]
    '''
    need_squeeze = False
    if len(img.shape) == 2:
        img = img[:,:,np.newaxis]
        need_squeeze = True
    assert len(pad_value) == img.shape[2]
    x,y,w,h = roi
    x,y,w,h = int(x),int(y),int(w),int(h)
    H, W = img.shape[:2]
    output = np.tile(np.array(pad_value), (h, w, 1)).astype(img.dtype)
    if bbox_iou((x,y,x+w,y+h), (0,0,W,H)) > 0:
        output[max(-y,0):min(H-y,h), max(-x,0):min(W-x,w), :] = img[max(y,0):min(y+h,H), max(x,0):min(x+w,W), :]
    if need_squeeze:
        output = np.squeeze(output)
    return output

def place_eraser(inst, eraser, min_overlap, max_overlap):
    assert len(inst.shape) == 2
    assert len(eraser.shape) == 2
    assert min_overlap <= max_overlap
    h, w = inst.shape
    overlap = np.random.uniform(low=min_overlap, high=max_overlap)
    offx = np.random.uniform(overlap - 1, 1 - overlap)
    if offx < 0:
        over_y = overlap / (offx + 1)
        if np.random.rand() > 0.5:
            offy = over_y - 1
        else:
            offy = 1 - over_y
    else:
        over_y = overlap / (1 - offx)
        if np.random.rand() > 0.5:
            offy = over_y - 1
        else:
            offy = 1 - over_y
    assert offy > -1 and offy < 1
    bbox = (int(offx * h), int(offy * h), w, h)
    shift_eraser = crop_padding(eraser, bbox, pad_value=(0,))
    assert inst.max() <= 1, "inst max: {}".format(inst.max())
    assert shift_eraser.max() <= 1, "eraser max: {}".format(eraser.max())
    ratio = ((inst == 1) & (shift_eraser == 1)).sum() / float((inst == 1).sum() + 1e-5)
    return shift_eraser, ratio


def place_eraser_in_ratio(inst, eraser, min_overlap, max_overlap, min_ratio, max_ratio, max_iter):
    for i in range(max_iter):
        shift_eraser, ratio = place_eraser(inst, eraser, min_overlap, max_overlap)
        if ratio >= min_ratio and ratio < max_ratio:
            break
    return shift_eraser


def scissor_mask(inst, eraser, min_overlap, max_overlap):
    assert len(inst.shape) == 2
    assert len(eraser.shape) == 2
    assert min_overlap <= max_overlap
    h, w = inst.shape
    overlap = np.random.uniform(low=min_overlap, high=max_overlap)
    offx = np.random.uniform(overlap - 1, 1 - overlap)
    if offx < 0:
        over_y = overlap / (offx + 1)
        if np.random.rand() > 0.5:
            offy = over_y - 1
        else:
            offy = 1 - over_y
    else:
        over_y = overlap / (1 - offx)
        if np.random.rand() > 0.5:
            offy = over_y - 1
        else:
            offy = 1 - over_y
    assert offy > -1 and offy < 1
    bbox = (int(offx * h), int(offy * h), w, h)
    shift_eraser = crop_padding(eraser, bbox, pad_value=(0,)) > 0.5 # bool
    ratio = ((inst > 0.5) & shift_eraser).sum() / float((inst > 0.5).sum())
    inst_erased = inst.copy()
    inst_erased[shift_eraser] = 0
    return inst_erased, shift_eraser, ratio


def scissor_mask_force(inst, eraser, min_overlap, max_overlap, min_ratio, max_ratio, max_iter):
    for i in range(max_iter):
        inst_erased, shift_eraser, ratio = scissor_mask(inst, eraser, min_overlap, max_overlap)
        if ratio >= min_ratio and ratio < max_ratio:
            break
    return inst_erased, shift_eraser

def mask_aug(mask, config):
    '''
    mask: uint8 (HxW), 0 (bg), 128 (ignore), 255 (fg)
    '''
    oldh, oldw = mask.shape
    if config['flip'] and np.random.rand() > 0.5:
        mask = mask[:,::-1]
    assert config['scale'][0] <= config['scale'][1]
    if not (config['scale'][0] == 1 and config['scale'][0] == 1):
        scale = np.random.uniform(config['scale'][0], config['scale'][1])
        newh, neww = int(scale * oldh), int(scale * oldw)
        mask = cv2.resize(mask, (neww, newh), interpolation=cv2.INTER_NEAREST)
        bbox = [(neww - oldw) // 2, (newh - oldh) // 2, oldw, oldh]
        mask = crop_padding(mask, bbox, pad_value=(0,))
    return mask

def base_aug(img, scis_img, config):
    '''
    img, scis_img: HW
    '''
    oldh, oldw = img.shape
    if config['flip'] and np.random.rand() > 0.5:
        img = img[:,::-1]
        scis_img = scis_img[:,::-1]
    assert config['scale'][0] <= config['scale'][1]
    scale = np.random.uniform(config['scale'][0], config['scale'][1])
    newh, neww = int(scale * oldh), int(scale * oldw)
    offx = int(oldw * np.random.uniform(config['shift'][0], config['shift'][1]))
    offy = int(oldh * np.random.uniform(config['shift'][0], config['shift'][1]))

    bbox = [(neww - oldw) // 2 - offx, (newh - oldh) // 2 - offy, oldw, oldh]
    img = cv2.resize(img, (neww, newh), interpolation=cv2.INTER_NEAREST)
    img = crop_padding(img, bbox, pad_value=(0,))
    scis_img = cv2.resize(scis_img, (neww, newh), interpolation=cv2.INTER_NEAREST)
    scis_img = crop_padding(scis_img, bbox, pad_value=(0,))
    return img, scis_img


class EraserSetter(object):

    def __init__(self, config):
        self.min_overlap = config['min_overlap']
        self.max_overlap = config['max_overlap']
        self.min_cut_ratio = config['min_cut_ratio']
        self.max_cut_ratio = config.get('max_cut_ratio', 1.0)

    def __call__(self, inst, eraser):
        return place_eraser_in_ratio(inst, eraser, self.min_overlap,
                                           self.max_overlap, self.min_cut_ratio,
                                           self.max_cut_ratio, 100)

# newly added for rgb
class EraserSetterRGB(object):

    def __init__(self, config):
        self.min_overlap = config['min_overlap']
        self.max_overlap = config['max_overlap']
        self.min_cut_ratio = config['min_cut_ratio']
        self.max_cut_ratio = config.get('max_cut_ratio', 1.0)

    def __call__(self, inst, eraser, rgb):
        return place_eraser_in_ratio_rgb(inst, eraser, rgb, self.min_overlap,
                                           self.max_overlap, self.min_cut_ratio,
                                           self.max_cut_ratio, 100)


def place_eraser_in_ratio_rgb(inst, eraser, rgb, min_overlap, max_overlap, min_ratio, max_ratio, max_iter):
    for i in range(max_iter):
        # print(i)
        # import time
        # start_t = time.time()
        shift_eraser, ratio, shift_rgb = place_eraser_rgb(inst, eraser, rgb, min_overlap, max_overlap)
        # print('place_eraser_rgb_time', time.time() - start_t)
        # ipdb.set_trace()
        if ratio >= min_ratio and ratio < max_ratio:
            break
    return shift_eraser, shift_rgb


def place_eraser_rgb(inst, eraser, rgb, min_overlap, max_overlap):
    assert len(inst.shape) == 2
    assert len(eraser.shape) == 2
    assert min_overlap <= max_overlap
    h, w = inst.shape
    overlap = np.random.uniform(low=min_overlap, high=max_overlap)
    offx = np.random.uniform(overlap - 1, 1 - overlap)
    if offx < 0:
        over_y = overlap / (offx + 1)
        if np.random.rand() > 0.5:
            offy = over_y - 1
        else:
            offy = 1 - over_y
    else:
        over_y = overlap / (1 - offx)
        if np.random.rand() > 0.5:
            offy = over_y - 1
        else:
            offy = 1 - over_y
    assert offy > -1 and offy < 1
    bbox = (int(offx * h), int(offy * h), w, h)
    shift_eraser = crop_padding(eraser, bbox, pad_value=(0,))
    shift_rgb = crop_padding(rgb, bbox, pad_value=(0,0,0))
    assert inst.max() <= 1, "inst max: {}".format(inst.max())
    assert shift_eraser.max() <= 1, "eraser max: {}".format(eraser.max())
    ratio = ((inst == 1) & (shift_eraser == 1)).sum() / float((inst == 1).sum() + 1e-5)
    return shift_eraser, ratio, shift_rgb

# newly added for rgb
class EraserSetterBbox(object):

    def __init__(self, config):
        self.min_overlap = config['min_overlap']
        self.max_overlap = config['max_overlap']
        self.min_cut_ratio = config['min_cut_ratio']
        self.max_cut_ratio = config['max_cut_ratio']

    def __call__(self, inst, eraser, rgb):
        return place_eraser_in_ratio_bbox(inst, eraser, rgb, self.min_overlap,
                                           self.max_overlap, self.min_cut_ratio,
                                           self.max_cut_ratio)
    

def place_eraser_in_ratio_bbox(inst, eraser, rgb, min_overlap, max_overlap, min_ratio, max_ratio):
    idx = 0
    is_while = True
    while(is_while):
        shift_eraser, ratio, shift_rgb = place_eraser_bbox(inst, eraser, rgb, min_overlap, max_overlap)
        idx += 1
        # print('place_eraser_rgb_time', time.time() - start_t)
        # ipdb.set_trace()
        if ratio >= min_ratio and ratio < max_ratio:
            # print(f'ratio: {ratio}')
            # print(f'idx: {idx}\n')
            # import pdb
            # pdb.set_trace()
            is_while = False
            idx_big = False
        elif idx > 10:
            # print(f'idx is too big!: {idx}')
            is_while = False
            idx_big = True
    return shift_eraser, shift_rgb, idx_big, ratio


def place_eraser_bbox(inst, eraser, rgb, min_overlap, max_overlap):
    assert len(inst.shape) == 2
    assert len(eraser.shape) == 2
    assert min_overlap <= max_overlap
    bbox = mask_to_bbox(inst)
    eraser_bbox = mask_to_bbox(eraser)

    x0, y0, w0, h0 = bbox
    x1, y1, w1, h1 = eraser_bbox
    h, w = inst.shape

    new_x1 = np.random.uniform(max(x0-w1, 0), min(x0+w0, w-w1))
    new_y1 = np.random.uniform(max(y0-h1, 0), min(y0+h0, h-h1))

    new_bbox = (new_x1, new_y1, w1, h1)
    shift_eraser = crop_and_shift(eraser, eraser_bbox, new_bbox)
    shift_rgb = crop_and_shift(rgb, eraser_bbox, new_bbox)
    assert inst.max() <= 1, "inst max: {}".format(inst.max())
    assert shift_eraser.max() <= 1, "eraser max: {}".format(eraser.max())
    ratio = ((inst == 1) & (shift_eraser == 1)).sum() / float((inst == 1).sum() + 1e-5)
    return shift_eraser, ratio, shift_rgb


def crop_and_shift(target, ori_bbox, new_bbox):
    """
    target: np.ndarray (H, W) or (H, W, C)
    ori_bbox: (x, y, w, h) - 원본에서 잘라낼 영역
    new_bbox: (x, y, w, h) - 새롭게 삽입할 위치
    """
    # target이 흑백(2D)인지 RGB(3D)인지 확인
    is_gray = len(target.shape) == 2
    if is_gray:
        target = target[:, :, np.newaxis]  # 흑백을 (H, W, 1)로 변환
    
    H, W, C = target.shape
    x1, y1, w1, h1 = map(int, ori_bbox)
    x2, y2, w2, h2 = map(int, new_bbox)
    
    # 원본 bbox 영역 crop (범위 초과 방지)
    crop = target[max(y1, 0):min(y1 + h1, H), max(x1, 0):min(x1 + w1, W), :]
    
    # crop된 이미지가 new_bbox 크기와 다르면 resize (비율 유지 x)
    crop_h, crop_w = crop.shape[:2]
    if (crop_h, crop_w) != (h2, w2):
        crop = cv2.resize(crop, (w2, h2), interpolation=cv2.INTER_NEAREST)  # 최근접 보간 사용
        crop_h, crop_w = h2, w2  # resize 후 크기 업데이트
    
    # 새 이미지 생성
    shifted = np.zeros_like(target)
    
    # crop을 새로운 bbox 위치에 삽입 (범위 초과 방지)
    shifted[max(y2, 0):max(y2, 0) + crop_h, max(x2, 0):max(x2, 0) + crop_w, :] = crop
    
    if is_gray:
        shifted = shifted[:, :, 0]  # 다시 2D로 변환
    
    return shifted
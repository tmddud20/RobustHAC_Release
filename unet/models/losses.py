import torch
import torch.nn as nn
import torch.nn.functional as F


class AdversarialLoss(nn.Module):
    def __init__(
        self,
        type="hinge",
        target_real_label=1.0,
        target_fake_label=0.0,
    ):
        super().__init__()

        self.type = type
        self.register_buffer("real_label", torch.tensor(target_real_label))
        self.register_buffer("fake_label", torch.tensor(target_fake_label))

        if type == "nsgan":
            self.criterion = nn.BCEWithLogitsLoss()
        elif type == "lsgan":
            self.criterion = nn.MSELoss()
        elif type == "hinge":
            self.criterion = nn.ReLU()

    def forward(self, outputs, is_real, is_disc=None):
        if self.type == "hinge":
            if is_disc:
                if is_real:
                    outputs = -outputs
                return self.criterion(1 + outputs).mean()
            return (-outputs).mean()

        labels = (
            self.real_label if is_real else self.fake_label
        ).expand_as(outputs)
        return self.criterion(outputs, labels)


class RGBPatchDiscriminator(nn.Module):
    def __init__(
        self,
        in_channels=4,
        base_channels=64,
        num_layers=4,
        max_channels=512,
        use_spectral_norm=True,
    ):
        super().__init__()

        def make_conv(in_ch, out_ch, stride, use_norm):
            conv = nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=4,
                stride=stride,
                padding=1,
            )
            if use_spectral_norm:
                conv = nn.utils.spectral_norm(conv)

            layers = [conv]
            if use_norm:
                layers.append(nn.InstanceNorm2d(out_ch, affine=True))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        layers = []
        channels = base_channels
        layers.extend(
            make_conv(in_channels, channels, stride=2, use_norm=False)
        )

        for layer_idx in range(1, num_layers):
            next_channels = min(
                base_channels * (2 ** layer_idx),
                max_channels,
            )
            stride = 1 if layer_idx == num_layers - 1 else 2
            layers.extend(
                make_conv(channels, next_channels, stride, use_norm=True)
            )
            channels = next_channels

        output_conv = nn.Conv2d(
            channels,
            1,
            kernel_size=4,
            stride=1,
            padding=1,
        )
        if use_spectral_norm:
            output_conv = nn.utils.spectral_norm(output_conv)
        layers.append(output_conv)

        self.net = nn.Sequential(*layers)

    def forward(self, rgb):
        return self.net(rgb)


def dice_loss_from_logits(logits, target, eps=1e-6):
    probs = torch.sigmoid(logits)
    numerator = 2 * (probs * target).sum(dim=(1, 2, 3)) + eps
    denominator = (
        (probs * probs).sum(dim=(1, 2, 3))
        + (target * target).sum(dim=(1, 2, 3))
        + eps
    )
    return (1.0 - numerator / denominator).mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=1.0, dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        return (
            self.bce_weight * self.bce(logits, targets)
            + self.dice_weight * dice_loss_from_logits(logits, targets)
        )


def soft_union_from_logits(vis_logits, invis_logits):
    vis_probs = torch.sigmoid(vis_logits)
    invis_probs = torch.sigmoid(invis_logits)
    return vis_probs + invis_probs - vis_probs * invis_probs


def dice_loss_from_probs(probs, target, eps=1e-6):
    numerator = 2 * (probs * target).sum(dim=(1, 2, 3)) + eps
    denominator = (
        (probs * probs).sum(dim=(1, 2, 3))
        + (target * target).sum(dim=(1, 2, 3))
        + eps
    )
    return (1.0 - numerator / denominator).mean()


def sobel_boundary_map(x, eps=1e-6):
    sobel_x = torch.tensor(
        [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3)
    sobel_y = torch.tensor(
        [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3)

    gx = F.conv2d(x, sobel_x, padding=1)
    gy = F.conv2d(x, sobel_y, padding=1)
    boundary = torch.sqrt(gx * gx + gy * gy + eps)

    boundary_max = boundary.flatten(2).max(
        dim=-1,
        keepdim=True,
    )[0].unsqueeze(-1)
    return boundary / (boundary_max + eps)


class BCEWithUnionBoundaryLoss(nn.Module):
    def __init__(
        self,
        bce_weight=1.0,
        dice_weight=0.5,
        vis_weight=1.0,
        invis_weight=1.0,
        boundary_weight=10.0,
        boundary_type="l1",
    ):
        super().__init__()

        self.seg_loss = BCEDiceLoss(
            bce_weight=bce_weight,
            dice_weight=dice_weight,
        )
        self.vis_weight = vis_weight
        self.invis_weight = invis_weight
        self.boundary_weight = boundary_weight
        self.boundary_type = boundary_type

    def boundary_loss(self, vis_logits, invis_logits, gt_whole):
        pred_union = soft_union_from_logits(vis_logits, invis_logits)
        pred_boundary = sobel_boundary_map(pred_union)
        gt_boundary = sobel_boundary_map(gt_whole.float())

        if self.boundary_type == "l1":
            return F.l1_loss(pred_boundary, gt_boundary)
        if self.boundary_type == "mse":
            return F.mse_loss(pred_boundary, gt_boundary)
        if self.boundary_type == "dice":
            return dice_loss_from_probs(pred_boundary, gt_boundary.float())

    def forward(
        self,
        vis_logits,
        invis_logits,
        vis_targets,
        invis_targets,
        gt_whole,
        return_dict=False,
    ):
        loss_vis = self.seg_loss(vis_logits, vis_targets)
        loss_invis = self.seg_loss(invis_logits, invis_targets)
        loss_boundary = self.boundary_loss(
            vis_logits,
            invis_logits,
            gt_whole,
        )

        total_loss = (
            self.vis_weight * loss_vis
            + self.invis_weight * loss_invis
            + self.boundary_weight * loss_boundary
        )

        if return_dict:
            return {
                "L_vis": loss_vis,
                "L_invis": loss_invis,
                "L_bound": loss_boundary,
                "L_total": total_loss,
            }
        return total_loss


class RGBRefineLoss(nn.Module):
    def __init__(
        self,
        w_vis_offset=2.0,
        w_invis_keep=0.1,
        w_band_edge_excess=0.1,
        w_delta_mag=0.1,
        w_delta_smooth=0.1,
        w_outside=3.0,
        vis_core_erode=3,
        outside_margin_kernel=1,
        use_gt_masks_for_loss=True,
        eps=1e-6,
        charbonnier_eps=1e-3,
    ):
        super().__init__()

        self.w_vis_offset = float(w_vis_offset)
        self.w_invis_keep = float(w_invis_keep)
        self.w_band_edge_excess = float(w_band_edge_excess)
        self.w_delta_mag = float(w_delta_mag)
        self.w_delta_smooth = float(w_delta_smooth)
        self.w_outside = float(w_outside)

        self.vis_core_erode = int(vis_core_erode)
        self.outside_margin_kernel = int(outside_margin_kernel)
        self.use_gt_masks_for_loss = bool(use_gt_masks_for_loss)
        self.eps = float(eps)
        self.charbonnier_eps = float(charbonnier_eps)

        sobel_kx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3)
        sobel_ky = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
        ).view(1, 1, 3, 3)

        self.register_buffer("sobel_kx", sobel_kx)
        self.register_buffer("sobel_ky", sobel_ky)

    def charbonnier(self, x):
        return torch.sqrt(x * x + self.charbonnier_eps ** 2)

    def weighted_mean(self, x, weight):
        weight = weight.float().clamp(0, 1)
        return (x * weight).sum() / (
            weight.sum() * x.shape[1] + self.eps
        )

    def sobel_xy(self, x):
        kernel_x = self.sobel_kx.to(x.device, x.dtype).repeat(3, 1, 1, 1)
        kernel_y = self.sobel_ky.to(x.device, x.dtype).repeat(3, 1, 1, 1)
        grad_x = F.conv2d(x, kernel_x, padding=1, groups=3)
        grad_y = F.conv2d(x, kernel_y, padding=1, groups=3)
        return grad_x, grad_y

    def edge_magnitude(self, x):
        grad_x, grad_y = self.sobel_xy(x)
        return torch.sqrt(
            grad_x * grad_x + grad_y * grad_y + self.eps
        ).mean(dim=1, keepdim=True)

    @staticmethod
    def soft_union(a, b):
        return (a + b - a * b).clamp(0, 1)

    @staticmethod
    def dilate_mask(mask, kernel_size):
        if kernel_size <= 1:
            return mask.float().clamp(0, 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        padding = kernel_size // 2
        return F.max_pool2d(
            mask.float().clamp(0, 1),
            kernel_size,
            stride=1,
            padding=padding,
        )

    @staticmethod
    def erode_mask(mask, kernel_size):
        if kernel_size <= 1:
            return mask.float().clamp(0, 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        padding = kernel_size // 2
        return -F.max_pool2d(
            -mask.float().clamp(0, 1),
            kernel_size,
            stride=1,
            padding=padding,
        )

    def select_loss_masks(
        self,
        pred_modal,
        pred_invis,
        gt_modal=None,
        gt_amodal=None,
    ):
        pred_modal = pred_modal.float().clamp(0, 1)
        pred_invis = pred_invis.float().clamp(0, 1)

        if (
            self.use_gt_masks_for_loss
            and gt_modal is not None
            and gt_amodal is not None
        ):
            visible = gt_modal.float().clamp(0, 1)
            whole = gt_amodal.float().clamp(0, 1)
            invisible = (whole * (1.0 - visible)).clamp(0, 1)
        else:
            visible = pred_modal
            invisible = (pred_invis * (1.0 - visible)).clamp(0, 1)
            whole = self.soft_union(visible, pred_invis)

        return visible, invisible, whole

    def delta_smoothness_loss(self, delta, mask):
        mask = mask.float().clamp(0, 1)

        diff_x = self.charbonnier(
            delta[:, :, :, 1:] - delta[:, :, :, :-1]
        )
        mask_x = (
            mask[:, :, :, 1:] * mask[:, :, :, :-1]
        ).clamp(0, 1)

        diff_y = self.charbonnier(
            delta[:, :, 1:, :] - delta[:, :, :-1, :]
        )
        mask_y = (
            mask[:, :, 1:, :] * mask[:, :, :-1, :]
        ).clamp(0, 1)

        return self.weighted_mean(diff_x, mask_x) + self.weighted_mean(
            diff_y,
            mask_y,
        )

    def outside_mask(self, whole):
        whole_margin = self.dilate_mask(
            whole,
            self.outside_margin_kernel,
        )
        return (1.0 - whole_margin).clamp(0, 1)

    def forward(
        self,
        pred,
        target,
        coarse,
        occ_rgb,
        pred_modal,
        pred_invis,
        gt_modal=None,
        gt_amodal=None,
        base_rgb=None,
        boundary_gate=None,
        offset_base=None,
        delta=None,
    ):
        visible, invisible, whole = self.select_loss_masks(
            pred_modal=pred_modal,
            pred_invis=pred_invis,
            gt_modal=gt_modal,
            gt_amodal=gt_amodal,
        )

        if base_rgb is None:
            base_rgb = visible * target + (1.0 - visible) * coarse
        if offset_base is None:
            offset_base = base_rgb
        if delta is None:
            delta = pred - offset_base

        if boundary_gate is None:
            boundary_gate = (
                visible * (1.0 - visible) * 4.0
            ).clamp(0, 1)
        else:
            boundary_gate = boundary_gate.float().clamp(0, 1)

        visible_core = self.erode_mask(visible, self.vis_core_erode)

        target_delta_visible = target - offset_base
        loss_vis_offset = self.weighted_mean(
            self.charbonnier(delta - target_delta_visible),
            visible_core,
        )
        loss_invis_keep = self.weighted_mean(
            self.charbonnier(pred - coarse),
            invisible,
        )

        pred_edge = self.edge_magnitude(pred)
        target_edge = self.edge_magnitude(target)
        edge_excess = torch.relu(pred_edge - target_edge)
        loss_band_edge_excess = self.weighted_mean(
            edge_excess,
            boundary_gate,
        )

        loss_delta_mag = self.weighted_mean(
            self.charbonnier(delta),
            whole,
        )
        loss_delta_smooth = self.delta_smoothness_loss(delta, whole)

        outside = self.outside_mask(whole)
        white_target = torch.ones_like(pred)
        loss_outside = self.weighted_mean(
            self.charbonnier(pred - white_target),
            outside,
        )

        l_vis_off = (
            self.w_vis_offset
            * loss_vis_offset
        )

        l_invis = (
            self.w_invis_keep
            * loss_invis_keep
        )

        l_edge = (
            self.w_band_edge_excess
            * loss_band_edge_excess
        )

        l_reg = (
            self.w_delta_mag * loss_delta_mag
            + self.w_delta_smooth * loss_delta_smooth
            + self.w_outside * loss_outside
        )

        l_total = (
            l_vis_off
            + l_invis
            + l_edge
            + l_reg
        )

        return {
            "L_vis_off": l_vis_off,
            "L_invis": l_invis,
            "L_edge": l_edge,
            "L_reg": l_reg,
            "L_total": l_total,
        }

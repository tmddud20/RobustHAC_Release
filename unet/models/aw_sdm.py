import torch
import torch.nn.functional as F

import os
import sys
import cv2
import utils
import random
import numpy as np
from omegaconf import OmegaConf
from . import SingleStageModel
from models.losses import (
    AdversarialLoss,
    RGBPatchDiscriminator,
    BCEWithUnionBoundaryLoss,
    RGBRefineLoss,
)


class AWSDM(SingleStageModel):
    def __init__(self, params, load_pretrain=None, dist_model=False):
        super(AWSDM, self).__init__(params, dist_model)
        self.params = params

        ## diffusion prior
        if self.params['use_diffusion_prior']:
            sys.path.insert(0, os.path.abspath("pix2gestalt/pix2gestalt"))
            from pix2gestalt.pix2gestalt.inference import load_model_from_config

            config = OmegaConf.load(self.params['dm_config'])
            device = torch.device("cuda")
            self.device = device

            self.pix2gestalt = load_model_from_config(config, self.params['dm_ckpt'], device)
            self.pix2gestalt.eval()
            self.pix2gestalt.requires_grad_(False)

        ## loss
        self.task = self.params.get("task")
        if self.task == "rgb_refine":
            self.criterion = RGBRefineLoss()

            ## GAN settings
            self.w_adv = 5e-4
            self.adv_warmup_steps = 2000
            self.adv_ramp_steps = 2000
            self.rgb_adv_step = 0

            self.rgb_discriminator = RGBPatchDiscriminator().cuda()
            self.adv_criterion = AdversarialLoss().cuda()

            self.optim_d = torch.optim.Adam(
                self.rgb_discriminator.parameters(),
                lr=5e-5,
                betas=(0.0, 0.9),
            )
        else:
            self.criterion = BCEWithUnionBoundaryLoss()

    ## mask competion U-Net
    def get_pix2gestalt_res(self, rgb, mask, seed=42):
        with torch.no_grad():
            input_im = F.interpolate(rgb, size=(self.params['prior_img_res'], self.params['prior_img_res']),
                                     mode='bilinear', align_corners=False).cuda()
            mask = (mask > 0.5).float()
            mask = mask * 2 - 1
            rgb_visible_mask = F.interpolate(mask, size=(self.params['prior_img_res'], self.params['prior_img_res']),
                                             mode='nearest').repeat(1, 3, 1, 1).cuda()

            input_im_encoding = self.pix2gestalt.encode_first_stage(input_im).mode().detach()
            visible_mask_encoding = self.pix2gestalt.encode_first_stage(rgb_visible_mask).mode().detach()
            c_concat = torch.cat((input_im_encoding, visible_mask_encoding), dim = 1)

            clip_emb = self.pix2gestalt.get_learned_conditioning(input_im)
            text_feature = self.pix2gestalt.cc_projection(clip_emb)
            c_crossattn = text_feature

            c_in = {}
            c_in['c_crossattn'] = [c_crossattn]
            c_in['c_concat'] = [c_concat]

            x_start = self.pix2gestalt.get_first_stage_encoding(input_im_encoding).detach()
            t_in = torch.full((x_start.shape[0],), self.params['timestep'], device=x_start.device, dtype=torch.long)

            if seed is not None:
                generator = torch.Generator(device=x_start.device)
                generator.manual_seed(int(seed))

                noise = torch.randn(
                    x_start.shape,
                    device=x_start.device,
                    dtype=x_start.dtype,
                    generator=generator,
                )
            else:
                noise = torch.randn_like(x_start)

            x_noisy = self.pix2gestalt.q_sample(x_start=x_start, t=t_in, noise=noise)
            outs = self.pix2gestalt.apply_model(x_noisy, t_in, c_in)

            return outs

    def aug_visible_mask_batch(self, vis_mask, erase_prob=0.15, add_prob=0.15, min_frac=0.1, max_frac=0.20,
                               downsample_min=4, downsample_max=16, blur_kernel=31, num_trials=8):
        B, C, H, W = vis_mask.shape
        device = vis_mask.device
        dtype = vis_mask.dtype

        x = (vis_mask > 0.5).float()
        out = x.clone()

        if blur_kernel % 2 == 0:
            blur_kernel += 1

        for b in range(B):
            p = random.random()

            if p < erase_prob:
                mode = "erase"
            elif p < erase_prob + add_prob:
                mode = "add"
            else:
                continue

            mask_b = x[b:b+1]

            if mode == "erase":
                valid = (mask_b > 0.5).float()
            else:
                valid = (mask_b <= 0.5).float()

            valid_area = int(valid.sum().item())
            if valid_area == 0:
                continue

            target_frac = random.uniform(min_frac, max_frac)
            target_area = max(1, int(valid_area * target_frac))

            best_blob = None
            best_diff = None

            for _ in range(num_trials):
                scale = random.randint(downsample_min, downsample_max)
                gh = max(4, H // scale)
                gw = max(4, W // scale)

                noise_small = torch.rand((1, 1, gh, gw), device=device, dtype=torch.float32)
                noise = F.interpolate(noise_small, size=(H, W), mode="bilinear", align_corners=False)

                noise = F.avg_pool2d(
                    noise,
                    kernel_size=blur_kernel,
                    stride=1,
                    padding=blur_kernel // 2,
                )

                thr = random.uniform(0.45, 0.65)
                blob = (noise > thr).float()

                blob = blob * valid
                area = int(blob.sum().item())

                if area == 0:
                    continue

                diff = abs(area - target_area)
                if best_blob is None or diff < best_diff:
                    best_blob = blob
                    best_diff = diff

                if target_area * 0.5 <= area <= target_area * 1.5:
                    break

            if best_blob is None:
                continue

            if mode == "erase":
                out[b:b+1] = out[b:b+1] * (1.0 - best_blob)
            else:
                out[b:b+1] = torch.clamp(out[b:b+1] + best_blob, 0.0, 1.0)

        return out.to(dtype=dtype)

    def make_refined_amodal_targets(self, mask_gt, mask):
        whole_gt = (mask_gt > 0.5).float()
        old_modal = (mask > 0.5).float()

        conflict = ((old_modal > 0.5) & (whole_gt <= 0.5)).float()
        vis_gt = old_modal * whole_gt
        invis_gt = whole_gt * (1.0 - vis_gt)

        return whole_gt, vis_gt, invis_gt, conflict

    def set_input_mask(self, pred_mask, mask_gt, mask, rgb_gt, rgb, openpose_res):
        self.openpose_res = openpose_res.cuda()
        self.input_rgb = rgb.cuda()
        self.rgb_gt = rgb_gt.cuda()
        mask_gt = mask_gt.cuda()
        mask = mask.cuda()

        whole_gt, vis_gt, invis_gt, conflict = self.make_refined_amodal_targets(
            mask_gt=mask_gt,
            mask=mask,
        )
        self.target = whole_gt.long().squeeze(1)
        self.mask = vis_gt
        self.modal_conflict_mask = conflict

        self.pred_mask = pred_mask.cuda()
        self.invis_mask = invis_gt
        self.mask = vis_gt

        if self.params['use_mask_aug']:
            self.pred_mask = self.aug_visible_mask_batch(self.pred_mask)

        self.rgb = self.get_pix2gestalt_res(rgb, self.pred_mask)

        openpose_res = self.openpose_res[:, :19].clone()
        B, H, W = self.target.shape
        arrange = [(0,1), (1,2), (2,3), (3,4), (1,5), (5,6), (6,7), (1,8),
                (8,9), (9,10), (10,11), (8,12), (12,13), (13,14)]

        num_points = self.params['sub_joint']
        updated_tensor = add_interpolated_joints(openpose_res, arrange, num_points)
        
        valid_joint = updated_tensor[:, :, 2] > 0.05
        x = updated_tensor[:, :, 0].long().clamp(0, W - 1)
        y = updated_tensor[:, :, 1].long().clamp(0, H - 1)

        if self.params['use_vis_uncertainty']:
            visible_uncertainty = generate_heatmap(valid_joint, x, y,
                                                           H, W, default_radius=self.params['default_radius'])
            self.visible_uncertainty = visible_uncertainty.cuda()

    def step_mask_completion(self):
        input_tensor = torch.cat((self.pred_mask, self.visible_uncertainty), dim=1)
        output = self.model(input_tensor, self.rgb)
        refined_visible_mask, predicted_invisible_mask = torch.split(output, 1, dim=1)
        loss_dict = self.criterion(refined_visible_mask, predicted_invisible_mask, self.mask.float(), 
                                   self.invis_mask.float(), self.target.unsqueeze(1).float(), return_dict=True)
        loss = loss_dict["L_total"] / self.world_size

        self.optim.zero_grad()
        loss.backward()
        utils.average_gradients(self.model)
        self.optim.step()

        return {key: (value / self.world_size).detach() for key, value in loss_dict.items()}

    ## RGB refine U-Net
    @staticmethod
    def soft_union(a, b):
        return a + b - a * b

    def _make_multiband_alpha_and_support(self, vis_mask, invis_mask):
        vis_batch = vis_mask.detach().float().clamp(0, 1).squeeze(1).cpu().numpy()
        invis_batch = invis_mask.detach().float().clamp(0, 1).squeeze(1).cpu().numpy()
        support_kernel = np.ones((3, 3), dtype=np.uint8)
        alphas, supports = [], []

        for vis, invis in zip(vis_batch, invis_batch):
            vis = np.clip(vis.astype(np.float32), 0.0, 1.0)
            invis = np.clip(invis.astype(np.float32), 0.0, 1.0)
            coarse_region = (invis >= vis).astype(np.uint8)
            dist_inside_coarse = cv2.distanceTransform(coarse_region, cv2.DIST_L2, 5)
            dist_inside_input = cv2.distanceTransform(1 - coarse_region, cv2.DIST_L2, 5)
            alpha = np.clip((dist_inside_coarse - dist_inside_input + 25.0) / 50.0, 0.0, 1.0)
            alpha = np.clip(alpha * alpha * (3.0 - 2.0 * alpha), 0.0, 1.0).astype(np.float32)
            support = (vis >= 0.5).astype(np.uint8)
            support = cv2.erode(support, support_kernel, iterations=1).astype(np.float32)
            alpha = 1.0 - support * (1.0 - alpha)
            alphas.append(np.clip(alpha, 0.0, 1.0).astype(np.float32))
            supports.append(np.clip(support, 0.0, 1.0).astype(np.float32))

        alpha = torch.from_numpy(np.stack(alphas)).to(vis_mask.device, dtype=vis_mask.dtype).unsqueeze(1)
        support = torch.from_numpy(np.stack(supports)).to(vis_mask.device, dtype=vis_mask.dtype).unsqueeze(1)
        return alpha, support

    @staticmethod
    def _pyr_down(x):
        h, w = x.shape[-2:]
        return F.interpolate(x, size=(max(1, h // 2), max(1, w // 2)), mode="bilinear", align_corners=False)

    @staticmethod
    def _pyr_up(x, size_hw):
        return F.interpolate(x, size=size_hw, mode="bilinear", align_corners=False)

    def _multiband_blend_torch(self, input_img, coarse_img, alpha):
        levels = min(4, max(1, int(np.floor(np.log2(max(min(input_img.shape[-2:]), 2)))) - 2))
        gp_input, gp_coarse, gp_alpha = [input_img], [coarse_img], [alpha]

        for _ in range(levels):
            gp_input.append(self._pyr_down(gp_input[-1]))
            gp_coarse.append(self._pyr_down(gp_coarse[-1]))
            gp_alpha.append(self._pyr_down(gp_alpha[-1]).clamp(0, 1))

        lp_input, lp_coarse = [], []

        for i in range(levels):
            size_hw = gp_input[i].shape[-2:]
            lp_input.append(gp_input[i] - self._pyr_up(gp_input[i + 1], size_hw))
            lp_coarse.append(gp_coarse[i] - self._pyr_up(gp_coarse[i + 1], size_hw))

        lp_input.append(gp_input[-1])
        lp_coarse.append(gp_coarse[-1])
        blended = [lp_input[i] * (1.0 - gp_alpha[i].clamp(0, 1)) + 
                   lp_coarse[i] * gp_alpha[i].clamp(0, 1) for i in range(levels + 1)]
        output = blended[-1]

        for i in range(levels - 1, -1, -1):
            output = self._pyr_up(output, blended[i].shape[-2:]) + blended[i]

        return output.clamp(-1.0, 1.0)

    def make_multiband_composite(self):
        alpha, support = self._make_multiband_alpha_and_support(self.pred_modal, self.pred_invis)
        safe_input = self.input_rgb * support + self.coarse_rgb * (1.0 - support)
        return self._multiband_blend_torch(safe_input, self.coarse_rgb, alpha)

    @staticmethod
    def make_boundary_gate(vis_mask, whole_mask):
        vis = vis_mask.float().clamp(0, 1)
        whole = whole_mask.float().clamp(0, 1)
        invis = (whole * (1.0 - vis)).clamp(0, 1)
        vis_dil = F.max_pool2d(vis, kernel_size=15, stride=1, padding=7)
        invis_dil = F.max_pool2d(invis, kernel_size=15, stride=1, padding=7)
        band = (vis_dil * invis_dil).clamp(0, 1)
        weight = torch.ones(1, 1, 15, 15, device=band.device, dtype=band.dtype) / 225.0
        band = F.conv2d(band, weight, padding=7)
        uncertainty = (vis * (1.0 - vis) * 4.0).clamp(0, 1)
        return torch.maximum(band, uncertainty).clamp(0, 1)

    @staticmethod
    def decode_rgb_refine_output(raw, composite_rgb):
        delta = 0.25 * torch.tanh(raw)
        rgb_pred = (composite_rgb + delta).clamp(-1.0, 1.0)
        return rgb_pred, delta

    def _forward_rgb_refine_core(self, input_rgb, coarse_rgb, pred_modal, pred_invis):
        pred_modal = pred_modal.float().clamp(0, 1)
        pred_invis = pred_invis.float().clamp(0, 1)

        pred_whole = self.soft_union(pred_modal, pred_invis).clamp(0, 1)
        alpha, support = self._make_multiband_alpha_and_support(pred_modal, pred_invis)
        safe_input = input_rgb * support + coarse_rgb * (1.0 - support)
        composite_rgb = self._multiband_blend_torch(safe_input, coarse_rgb, alpha)

        rgb_input = torch.cat(
            [input_rgb, coarse_rgb, composite_rgb, pred_modal, pred_invis],
            dim=1,
        )
        raw = self.model(rgb_input)
        if raw.shape[2:] != input_rgb.shape[2:]:
            raw = F.interpolate(
                raw,
                size=input_rgb.shape[2:],
                mode="bilinear",
                align_corners=False,
            )

        boundary_gate = self.make_boundary_gate(pred_modal, pred_whole)
        rgb_pred, delta = self.decode_rgb_refine_output(raw, composite_rgb)
        return rgb_pred, composite_rgb, boundary_gate, delta

    @torch.no_grad()
    def infer_rgb_refine(self, rgb_occ, coarse_rgb, pred_modal, pred_invis):
        device = next(self.model.parameters()).device
        rgb_occ = rgb_occ.to(device, non_blocking=True)
        coarse_rgb = coarse_rgb.to(device, non_blocking=True)
        pred_modal = pred_modal.to(device, non_blocking=True)
        pred_invis = pred_invis.to(device, non_blocking=True)

        rgb_pred, _, _, _ = self._forward_rgb_refine_core(
            rgb_occ,
            coarse_rgb,
            pred_modal,
            pred_invis,
        )
        return rgb_pred

    def set_input_rgb_refine(self, rgb_occ, coarse_rgb, pred_modal, pred_invis, rgb_gt, gt_modal, gt_amodal):
        self.input_rgb = rgb_occ.cuda(non_blocking=True)
        self.coarse_rgb = coarse_rgb.cuda(non_blocking=True)
        self.pred_modal = pred_modal.cuda(non_blocking=True).float().clamp(0, 1)
        self.pred_invis = pred_invis.cuda(non_blocking=True).float().clamp(0, 1)
        self.rgb_gt = rgb_gt.cuda(non_blocking=True)
        self.gt_modal = gt_modal.cuda(non_blocking=True).float()
        self.gt_amodal = gt_amodal.cuda(non_blocking=True).float()

    @staticmethod
    def build_rgb_adv_input(rgb, vis_mask):
        if vis_mask.shape[-2:] != rgb.shape[-2:]:
            vis_mask = F.interpolate(vis_mask, size=rgb.shape[-2:], mode="nearest")

        return torch.cat([rgb, vis_mask.to(dtype=rgb.dtype)], dim=1)

    def get_current_adv_weight(self):
        step = int(self.rgb_adv_step)

        if step < self.adv_warmup_steps:
            return 0.0

        progress = (step - self.adv_warmup_steps) / float(self.adv_ramp_steps)
        return self.w_adv * max(0.0, min(1.0, progress))

    def forward_rgb_refine(self):
        rgb_pred, composite_rgb, boundary_gate, delta = self._forward_rgb_refine_core(
            self.input_rgb,
            self.coarse_rgb,
            self.pred_modal,
            self.pred_invis,
        )
        loss_dict = self.criterion(pred=rgb_pred, target=self.rgb_gt, coarse=self.coarse_rgb, occ_rgb=self.input_rgb,
                                   pred_modal=self.pred_modal, pred_invis=self.pred_invis, gt_modal=self.gt_modal, gt_amodal=self.gt_amodal,
                                   base_rgb=composite_rgb, boundary_gate=boundary_gate, offset_base=composite_rgb, delta=delta)
        return rgb_pred, loss_dict

    def step_rgb_refine(self):
        rgb_pred, recon_losses = self.forward_rgb_refine()
        adv_vis_mask = self.pred_modal.detach().float().clamp(0, 1)

        ## Discriminator
        self.rgb_discriminator.requires_grad_(True)
        self.optim_d.zero_grad()
        d_real = self.rgb_discriminator(self.build_rgb_adv_input(self.rgb_gt.detach(), adv_vis_mask))
        d_fake = self.rgb_discriminator(self.build_rgb_adv_input(rgb_pred.detach(), adv_vis_mask))
        loss_d_real = self.adv_criterion(d_real, is_real=True, is_disc=True)
        loss_d_fake = self.adv_criterion(d_fake, is_real=False, is_disc=True)
        loss_d = 0.5 * (loss_d_real + loss_d_fake)
        (loss_d / self.world_size).backward()

        if self.world_size > 1:
            utils.average_gradients(self.rgb_discriminator)

        self.optim_d.step()

        ## Generator
        self.rgb_discriminator.requires_grad_(False)
        self.optim.zero_grad()
        d_fake_for_g = self.rgb_discriminator(self.build_rgb_adv_input(rgb_pred, adv_vis_mask))
        loss_adv_raw = self.adv_criterion(d_fake_for_g, is_real=True, is_disc=False)
        loss_gan = self.get_current_adv_weight() * loss_adv_raw
        loss_total = recon_losses["L_total"] + loss_gan
        loss_scaled = loss_total / self.world_size
        loss_scaled.backward()
        utils.average_gradients(self.model)
        self.optim.step()

        self.rgb_adv_step += 1
        log_scale = 1.0 / self.world_size

        return {
            "L_vis_off": (recon_losses["L_vis_off"] * log_scale).detach(),
            "L_invis": (recon_losses["L_invis"] * log_scale).detach(),
            "L_edge": (recon_losses["L_edge"] * log_scale).detach(),
            "L_reg": (recon_losses["L_reg"] * log_scale).detach(),
            "L_gan": (loss_gan * log_scale).detach(),
            "L_total": loss_scaled.detach(),
        }

    ## Forward
    def step(self):
        if self.task == "rgb_refine":
            return self.step_rgb_refine()

        if self.task == "mask_completion":
            return self.step_mask_completion()


## dense body-structure heatmap
def interpolate_joints(x1, y1, s1, x2, y2, s2, num_points):
    batch_size = x1.shape[0]

    x_interp = torch.stack([torch.linspace(x1[i].item(), x2[i].item(),
                                           steps=num_points + 2, device=x1.device)[1:-1] for i in range(batch_size)])
    y_interp = torch.stack([torch.linspace(y1[i].item(), y2[i].item(),
                                           steps=num_points + 2, device=y1.device)[1:-1] for i in range(batch_size)])
    s_interp = torch.stack([torch.linspace(s1[i].item(), s2[i].item(),
                                           steps=num_points + 2, device=s1.device)[1:-1] for i in range(batch_size)])

    return torch.stack((x_interp, y_interp, s_interp), dim=-1)

def add_interpolated_joints(joint_tensor, arrange, num_points):
    b, j, _ = joint_tensor.shape
    new_joints = []

    for i, k in arrange:
        x1, y1, s1 = joint_tensor[:, i, 0], joint_tensor[:, i, 1], joint_tensor[:, i, 2]
        x2, y2, s2 = joint_tensor[:, k, 0], joint_tensor[:, k, 1], joint_tensor[:, k, 2]
        valid_mask = (s1 >= 0.05) & (s2 >= 0.05)

        if valid_mask.any():
            interpolated_joints = interpolate_joints(x1[valid_mask], y1[valid_mask], s1[valid_mask],
                                                     x2[valid_mask], y2[valid_mask], s2[valid_mask], num_points)
            padded_joints = torch.zeros((b, num_points, 3), device=joint_tensor.device)
            padded_joints[valid_mask] = interpolated_joints
            new_joints.append(padded_joints)

    if new_joints:
        new_joints = torch.cat(new_joints, dim=1)
        new_joint_tensor = torch.cat([joint_tensor, new_joints], dim=1)
    else:
        new_joint_tensor = joint_tensor

    return new_joint_tensor

def generate_heatmap(FN, x, y, H, W, default_radius=8, amplitude=None):
    B, _ = FN.shape
    uncertainty_map = torch.zeros((B, 1, H, W), dtype=torch.float32, device=FN.device)
    y_indices = torch.arange(H, device=FN.device).view(H, 1).expand(H, W)
    x_indices = torch.arange(W, device=FN.device).view(1, W).expand(H, W)

    for b in range(B):
        valid_x = x[b][FN[b]]
        valid_y = y[b][FN[b]]

        if valid_x.numel() == 0:
            continue

        radius = torch.full((valid_x.shape[0],), default_radius, device=FN.device)
        dist = (x_indices.unsqueeze(0) - valid_x.view(-1, 1, 1))**2 + \
               (y_indices.unsqueeze(0) - valid_y.view(-1, 1, 1))**2
        gaussian_map = torch.exp(-dist / (2 * radius.view(-1, 1, 1)**2))

        if amplitude is not None:
            valid_amp = amplitude[b][FN[b]].view(-1, 1, 1)
            gaussian_map = gaussian_map * valid_amp
        uncertainty_map[b, 0] = gaussian_map.max(dim=0).values

    return uncertainty_map

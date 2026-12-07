import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet_parts import inconv, down, up, outconv


class UNetSDM5Skip(nn.Module):
    def __init__(self, in_channels=3, w=2, n_classes=2, use_diffusion_prior=False):
        super().__init__()
        self.in_channels = int(in_channels)
        self.n_classes = int(n_classes)
        self.use_diffusion_prior = bool(use_diffusion_prior)

        c16, c32, c64, c128, c256 = (int(scale * w) for scale in (16, 32, 64, 128, 256))
        self.inc = inconv(self.in_channels, c16)
        self.down1 = down(c16, c32)
        self.down2 = down(c32, c64)
        self.down3 = down(c64, c128)
        self.down4 = down(c128, c256)
        self.down5 = down(c256, c256)

        if self.use_diffusion_prior:
            self.reduce_dim_0 = nn.Sequential(nn.Conv2d(1280, c128, kernel_size=1), nn.BatchNorm2d(c128), nn.ReLU(inplace=True))
            self.reduce_dim_1 = nn.Sequential(nn.Conv2d(1280, c128, kernel_size=1), nn.BatchNorm2d(c128), nn.ReLU(inplace=True))
            self.reduce_dim_2 = nn.Sequential(nn.Conv2d(640, c128, kernel_size=1), nn.BatchNorm2d(c128), nn.ReLU(inplace=True))
            self.reduce_dim_3 = nn.Sequential(nn.Conv2d(320, c128, kernel_size=1), nn.BatchNorm2d(c128), nn.ReLU(inplace=True))
            self.up0 = up(c256 + c128 + c256 + c128, c128)
            self.up1 = up(c128 + c128 + c128, c64)
            self.up2 = up(c64 + c64 + c128, c32)
        else:
            self.up0 = up(c256 + c256, c128)
            self.up1 = up(c128 + c128, c64)
            self.up2 = up(c64 + c64, c32)

        self.up3 = up(c32 + c32, c16)
        self.up4 = up(c16 + c16, c16)
        self.outc = outconv(c16, self.n_classes)

    def forward(self, x, rgb=None, return_feat=False):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x6 = self.down5(x5)

        if self.use_diffusion_prior:
            img_feat_0 = F.interpolate(self.reduce_dim_0(rgb[3]), size=x6.shape[2:], mode="bilinear", align_corners=False)
            img_feat_1 = F.interpolate(self.reduce_dim_1(rgb[2]), size=x5.shape[2:], mode="bilinear", align_corners=False)
            img_feat_2 = F.interpolate(self.reduce_dim_2(rgb[1]), size=x4.shape[2:], mode="bilinear", align_corners=False)
            img_feat_3 = F.interpolate(self.reduce_dim_3(rgb[0]), size=x3.shape[2:], mode="bilinear", align_corners=False)
            x = self.up0(torch.cat([x6, img_feat_0], dim=1), torch.cat([x5, img_feat_1], dim=1))
            x = self.up1(x, torch.cat([x4, img_feat_2], dim=1))
            x = self.up2(x, torch.cat([x3, img_feat_3], dim=1))
        else:
            x = self.up0(x6, x5)
            x = self.up1(x, x4)
            x = self.up2(x, x3)

        x = self.up3(x, x2)
        feat = self.up4(x, x1)
        output = self.outc(feat)
        return (output, feat) if return_feat else output


def unet2sdm5skip(in_channels, **kwargs):
    return UNetSDM5Skip(in_channels=in_channels, **kwargs)

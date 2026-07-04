import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from .modules import LRFEM, MLFCM


# VGG16 channel sizes after each maxpool block
_VGG_CHANNELS = [64, 128, 256, 512, 512]  # f1..f5


class WGN(nn.Module):
    """Rede de geração do mapa de peso (WGN).

    Extrai f1-f5 das primeiras camadas da VGG16, aplica LRFEM em f1-f3
    e MLFCM para fundir multi-escala, depois decodifica de volta à
    resolução original produzindo um mapa de peso de um canal.
    """

    def __init__(self, pretrained=True):
        super().__init__()
        vgg = tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
        features = list(vgg.features.children())

        # Split VGG16 features at each maxpool (indices 4,9,16,23,30)
        self.stage1 = nn.Sequential(*features[:5])    # → 64ch,  H/2
        self.stage2 = nn.Sequential(*features[5:10])  # → 128ch, H/4
        self.stage3 = nn.Sequential(*features[10:17]) # → 256ch, H/8
        self.stage4 = nn.Sequential(*features[17:24]) # → 512ch, H/16
        self.stage5 = nn.Sequential(*features[24:31]) # → 512ch, H/32

        lrfem_out = 64
        self.lrfem = LRFEM(
            in_channels_list=[64, 128, 256],
            out_channels=lrfem_out,
            scale_factor=4,
        )

        # MLFCM for (f1e, f2e, f3e, f4) → n2
        self.mlfcm_n2 = MLFCM(
            in_channels_list=[lrfem_out, lrfem_out, lrfem_out, 512],
            out_channels=256,
        )
        # MLFCM for (f2e, f3e, f4, f5) → n3
        self.mlfcm_n3 = MLFCM(
            in_channels_list=[lrfem_out, lrfem_out, 512, 512],
            out_channels=256,
        )

        # Decoder: iterative upsample + concat + conv back to original size
        # f5(512) upsample → cat f4(512) = 1024 → dec5 → 256
        # dec5(256) upsample → cat n3(256)       = 512  → dec4 → 128
        # dec4(128) upsample → cat n2(256)        = 384  → dec3 → 64
        # dec3(64)  upsample → cat f2e(64)         = 128  → dec2 → 64
        # dec2(64)  upsample → cat f1e(64)         = 128  → dec1 → 32
        self.dec5 = self._dec_block(512 + 512, 256)
        self.dec4 = self._dec_block(256 + 256, 128)
        self.dec3 = self._dec_block(128 + 256, 64)
        self.dec2 = self._dec_block(64 + lrfem_out, 64)
        self.dec1 = self._dec_block(64 + lrfem_out, 32)

        self.head = nn.Conv2d(32, 1, 1)

    @staticmethod
    def _dec_block(in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        H, W = x.shape[2], x.shape[3]

        f1 = self.stage1(x)   # 64,  H/2
        f2 = self.stage2(f1)  # 128, H/4
        f3 = self.stage3(f2)  # 256, H/8
        f4 = self.stage4(f3)  # 512, H/16
        f5 = self.stage5(f4)  # 512, H/32

        f1e, f2e, f3e = self.lrfem([f1, f2, f3])

        # Target size for MLFCM = f3e spatial size
        t2 = f3e.shape[2:]
        n2 = self.mlfcm_n2([f1e, f2e, f3e, f4], target_size=t2)
        n3 = self.mlfcm_n3([f2e, f3e, f4, f5], target_size=t2)

        # Decode: f5→f4→n3→n2→f2e→f1e, progressively upsample
        # n2 and n3 are both at f3e spatial size (H/8 after LRFEM ×4 on f3)
        d = F.interpolate(f5, size=f4.shape[2:], mode='bilinear', align_corners=False)
        d = self.dec5(torch.cat([d, f4], dim=1))            # 256, H/16

        d = F.interpolate(d, size=n3.shape[2:], mode='bilinear', align_corners=False)
        d = self.dec4(torch.cat([d, n3], dim=1))            # 128, n3 size

        d = F.interpolate(d, size=n2.shape[2:], mode='bilinear', align_corners=False)
        d = self.dec3(torch.cat([d, n2], dim=1))            # 64,  n2 size

        d = F.interpolate(d, size=f2e.shape[2:], mode='bilinear', align_corners=False)
        d = self.dec2(torch.cat([d, f2e], dim=1))           # 64,  f2e size

        d = F.interpolate(d, size=f1e.shape[2:], mode='bilinear', align_corners=False)
        d = self.dec1(torch.cat([d, f1e], dim=1))           # 32,  f1e size

        d = F.interpolate(d, size=(H, W), mode='bilinear', align_corners=False)
        weight_map = torch.sigmoid(self.head(d))
        return weight_map

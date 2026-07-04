import torch
import torch.nn as nn
import torch.nn.functional as F


class LRFEM(nn.Module):
    """Módulo de realce de características em baixa resolução (LRFEM).

    Amplia f1, f2, f3 por fator 4 e reduz canais via conv, recuperando
    detalhes de cabeças pequenas sem perder resolução espacial.
    """

    def __init__(self, in_channels_list, out_channels, scale_factor=4):
        super().__init__()
        self.scale_factor = scale_factor
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, out_channels, 1),
                nn.ReLU(inplace=True),
            )
            for c in in_channels_list
        ])

    def forward(self, features):
        enhanced = []
        for feat, conv in zip(features, self.convs):
            up = F.interpolate(feat, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
            enhanced.append(conv(up))
        return enhanced  # [f1e, f2e, f3e]


class MLFCM(nn.Module):
    """Módulo de compilação multi-camada (MLFCM).

    Redimensiona f1e, f2e, f3e, f4 para o mesmo tamanho espacial,
    concatena e funde em uma representação única com conv.
    """

    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        total_in = sum(in_channels_list)
        self.fuse = nn.Sequential(
            nn.Conv2d(total_in, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, features, target_size):
        resized = [
            F.interpolate(f, size=target_size, mode='bilinear', align_corners=False)
            for f in features
        ]
        cat = torch.cat(resized, dim=1)
        fused = self.fuse(cat)
        return F.interpolate(fused, size=target_size, mode='bilinear', align_corners=False)


class GlobalAttention(nn.Module):
    """Bloco de atenção global (non-local means com convs 1×1 + matmul).

    Entrada B×C×H×W, saída de mesma forma com dependências de longo alcance.
    """

    def __init__(self, in_channels):
        super().__init__()
        mid = max(in_channels // 8, 1)
        self.theta = nn.Conv2d(in_channels, mid, 1)
        self.phi   = nn.Conv2d(in_channels, mid, 1)
        self.g     = nn.Conv2d(in_channels, in_channels, 1)
        self.out   = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        theta = self.theta(x).view(B, -1, H * W).permute(0, 2, 1)  # B×HW×mid
        phi   = self.phi(x).view(B, -1, H * W)                      # B×mid×HW
        attn  = torch.softmax(torch.bmm(theta, phi), dim=-1)         # B×HW×HW
        g     = self.g(x).view(B, C, H * W).permute(0, 2, 1)        # B×HW×C
        out   = torch.bmm(attn, g).permute(0, 2, 1).view(B, C, H, W)
        return x + self.out(out)

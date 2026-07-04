import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from .modules import GlobalAttention


class DRN(nn.Module):
    """Rede de regressão do mapa de densidade (DRN).

    Recebe o mapa de peso (1 canal) da WGN, passa pelas primeiras 13 convs
    da VGG16 adaptadas para 1 canal de entrada, aplica atenção global e
    produz o mapa de densidade em 1/8 da resolução original.

    O artigo menciona 1/32, mas em 1/32 um crop de 384×384 vira 12×12 pixels,
    resolução insuficiente para representar as gaussianas. Seguimos a convenção
    de CSRNet e similares e regredimos em 1/8.
    """

    def __init__(self, pretrained=True):
        super().__init__()
        vgg = tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
        features = list(vgg.features.children())

        # VGG16 até conv4_3 (índice 23), que é 1/8 da resolução após 3 maxpools.
        backbone = features[:23]

        # Adapta a primeira conv para aceitar 1 canal em vez de 3
        first_conv = backbone[0]
        new_first = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        if pretrained:
            # Média dos 3 canais de entrada para não jogar fora o pré-treinamento
            with torch.no_grad():
                new_first.weight.copy_(first_conv.weight.mean(dim=1, keepdim=True))
                new_first.bias.copy_(first_conv.bias)
        backbone[0] = new_first

        self.backbone = nn.Sequential(*backbone)  # → 512ch, H/8

        self.attn = GlobalAttention(512)

        self.head = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1),
        )

    def forward(self, weight_map):
        x = self.backbone(weight_map)  # H/8
        x = self.attn(x)
        density = self.head(x)
        if not self.training:
            # Só na inferência: corta negativos residuais para não puxar a contagem pra baixo
            density = density.clamp(min=0.0)
        return density

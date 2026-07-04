import torch
import torch.nn as nn
import torch.nn.functional as F

from .wgn import WGN
from .drn import DRN


class WAFNet(nn.Module):
    """Rede completa WAFNet (WGN + DRN em série).

    Fluxo: imagem → WGN → mapa de peso → DRN → mapa de densidade

    No treino retorna (weight_map, density_map) para calcular as duas perdas.
    Na inferência retorna só o density_map.
    """

    def __init__(self, pretrained=True):
        super().__init__()
        self.wgn = WGN(pretrained=pretrained)
        self.drn = DRN(pretrained=pretrained)

    def forward(self, image, return_weight=True):
        weight_map = self.wgn(image)
        density_map = self.drn(weight_map)
        if return_weight:
            return weight_map, density_map
        return density_map

    def count(self, image, scale=1.0):
        """Retorna a contagem prevista para um único tensor de imagem."""
        with torch.no_grad():
            density = self.forward(image, return_weight=False)
        return density.sum().item() * scale

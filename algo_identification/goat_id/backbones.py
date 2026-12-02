"""Extracteurs de caractéristiques préentraînés pour la référence d'apparence.

Tous les poids sont chargés comme des données (safetensors / state dicts) ; aucun code distant n'est exécuté.
Définir HF_ENDPOINT (par ex. un miroir) et HF_HOME avant l'import si nécessaire.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T


class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))).pow(1.0 / self.p)


class MiewID(nn.Module):
    """MiewID-msv3 reconstruit à partir de ses poids publiés : EfficientNetV2-M + GeM + BatchNorm1d(2152)."""

    def __init__(self):
        super().__init__()
        import timm
        self.backbone = timm.create_model("efficientnetv2_rw_m", pretrained=False, num_classes=0)
        self.backbone.global_pool = GeM()
        self.bn = nn.BatchNorm1d(2152)
        self.dim = 2152

    def forward(self, x):
        f = self.backbone(x).flatten(1)
        return self.bn(f)

    @classmethod
    def from_hub(cls, repo: str = "conservationxlabs/miewid-msv3") -> "MiewID":
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        m = cls()
        sd = load_file(hf_hub_download(repo, "model.safetensors"))
        sd = {k: v for k, v in sd.items() if k.startswith(("backbone.", "bn."))}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"poids MiewID incompatibles : manquants={missing[:5]} inattendus={unexpected[:5]}")
        return m


def _square_tf(size: int, mean, std) -> T.Compose:
    # les découpes ne sont pas carrées ; on redimensionne sans recadrer pour ne couper aucune partie du corps
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(mean=mean, std=std)])


IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def load_backbone(name: str) -> tuple[nn.Module, T.Compose, int]:
    """Renvoie (modèle en mode évaluation, transformation de prétraitement, dimension du plongement)."""
    if name == "miewid":
        m = MiewID.from_hub()
        return m.eval(), _square_tf(440, *IMAGENET), m.dim
    import timm
    if name == "dinov2l":
        m = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=518)
        cfg = m.pretrained_cfg
        return m.eval(), _square_tf(518, cfg["mean"], cfg["std"]), m.num_features
    if name == "megadescriptor":
        m = timm.create_model("hf-hub:BVRA/MegaDescriptor-L-384", pretrained=True, num_classes=0)
        cfg = m.pretrained_cfg
        return m.eval(), _square_tf(384, cfg.get("mean", IMAGENET[0]), cfg.get("std", IMAGENET[1])), m.num_features
    raise ValueError(f"modèle inconnu : {name}")

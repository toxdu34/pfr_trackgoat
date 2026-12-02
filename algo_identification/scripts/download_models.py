"""Télécharge dans HF_HOME les poids préentraînés utilisés par la référence d'apparence.

Définir HF_ENDPOINT (par ex. https://hf-mirror.com), HF_HOME et, derrière un miroir, HF_HUB_DISABLE_XET=1.
Utilisation : python download_models.py [miewid|dinov2l|megadescriptor ...]   (par défaut : tous)
"""

import sys
import time

from huggingface_hub import hf_hub_download

JOBS = {
    "miewid": ("conservationxlabs/miewid-msv3", ["config.json", "model.safetensors"]),
    "dinov2l": ("timm/vit_large_patch14_dinov2.lvd142m", ["config.json", "model.safetensors"]),
    "megadescriptor": ("BVRA/MegaDescriptor-L-384", ["config.json", "pytorch_model.bin"]),
}

for name in sys.argv[1:] or list(JOBS):
    repo, files = JOBS[name]
    for f in files:
        t = time.time()
        p = hf_hub_download(repo, f)
        print(time.strftime("%H:%M:%S"), f"{repo}/{f} -> {p} ({time.time() - t:.0f}s)", flush=True)
    print(time.strftime("%H:%M:%S"), "TERMINÉ", name, flush=True)

"""Charge SAM 3.1 depuis un point de contrôle local et indique le temps de chargement et la mémoire GPU.

Utilisation : python sam3_smoke.py --ckpt <dossier_des_poids>/sam3.1_multiplex.pt
"""

import argparse
import time

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    t = time.time()
    pred = build_sam3_multiplex_video_predictor(checkpoint_path=args.ckpt, use_fa3=False, max_num_objects=24)
    torch.cuda.synchronize()
    print(f"chargé en {time.time() - t:.1f} s ; mémoire GPU allouée {torch.cuda.memory_allocated() / 1e9:.2f} Go, "
          f"réservée {torch.cuda.memory_reserved() / 1e9:.2f} Go ; prédicteur {type(pred).__name__}", flush=True)


if __name__ == "__main__":
    main()

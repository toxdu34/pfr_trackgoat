"""Exécute SAM 3.1 (invite textuelle) sur chaque segment préparé et enregistre un JSONL par segment.

Chaque segment est une session SAM 3 indépendante (invite sur sa première image, propagation vers l'avant).
Sortie par segment : <out>/chunk_XXX.jsonl au format save_sam3_jsonl (boîtes normalisées à l'image du
segment, scores, masques en RLE). Les sorties existantes sont ignorées, ce qui permet de reprendre l'exécution.

Utilisation (dans le venv SAM 3) :
  python sam3_track_chunks.py --chunks work/chunks_ch1_18h --ckpt models/sam3.1/sam3.1_multiplex.pt \
      --out work/sam3_ch1_18h [--only 0,1] [--prompt goat]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goat_id.sam3_io import save_sam3_jsonl  # noqa: E402


def _patch_start_session(pred) -> None:
    """Contourne une incompatibilité de SAM 3 (commit 31cb7e6) : le prédicteur de base passe
    `offload_state_to_cpu` à init_state, ce que le modèle multiplex de SAM 3.1 n'accepte pas."""
    import types
    import uuid

    def start_session(self, resource_path, session_id=None, offload_video_to_cpu=False, offload_state_to_cpu=False):
        kw = {"resource_path": resource_path, "offload_video_to_cpu": offload_video_to_cpu}
        if hasattr(self, "async_loading_frames"):
            kw["async_loading_frames"] = self.async_loading_frames
        state = self.model.init_state(**kw)
        sid = session_id or str(uuid.uuid4())
        now = time.time()
        self._all_inference_states[sid] = {"state": state, "session_id": sid, "start_time": now, "last_use_time": now}
        return {"session_id": sid}

    pred.start_session = types.MethodType(start_session, pred)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="goat")
    ap.add_argument("--only", default="", help="indices de segments séparés par des virgules ; vide = tous")
    ap.add_argument("--max-objects", type=int, default=24)
    ap.add_argument("--fps", type=float, default=5.0, help="cadence réelle des images du segment")
    ap.add_argument("--det-batch", type=int, default=4, help="images par appel de détection groupé")
    args = ap.parse_args()
    root, out = Path(args.chunks), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((root / "meta.json").read_text())
    chunks = meta["chunks"]
    if args.only:
        keep = {int(s) for s in args.only.split(",")}
        chunks = [c for c in chunks if c["k"] in keep]

    from sam3.model_builder import build_sam3_multiplex_video_predictor
    pred = build_sam3_multiplex_video_predictor(checkpoint_path=args.ckpt, use_fa3=False,
                                                max_num_objects=args.max_objects)
    _patch_start_session(pred)
    # le constructeur impose une détection groupée sur 16 images, ce qui sature la mémoire d'un GPU de 24 Go
    pred.model.batched_grounding_batch_size = args.det_batch
    for c in chunks:
        dst = out / f"chunk_{c['k']:03d}.jsonl"
        if dst.exists():
            continue
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        outputs, prompt_frame, errors = None, None, []
        for pf in (0, 5, 10):  # si l'image d'invite ne donne rien à suivre, SAM 3 lève une exception ; essayer une image plus tardive
            sid = pred.handle_request({"type": "start_session", "resource_path": str(root / c["dir"])})["session_id"]
            try:
                pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": pf, "text": args.prompt})
                outs = {}
                for r in pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid,
                                                     "propagation_direction": "forward",
                                                     "evict_cached_frame_outputs": True}):
                    o = r["outputs"]
                    outs[int(r["frame_index"])] = {k: o[k] for k in ("out_obj_ids", "out_probs", "out_boxes_xywh",
                                                                      "out_binary_masks")}
                outputs, prompt_frame = outs, pf
            except Exception as e:  # noqa: BLE001
                errors.append(f"image d'invite {pf} : {repr(e)[:200]}")
            finally:
                pred.handle_request({"type": "close_session", "session_id": sid})
                torch.cuda.empty_cache()
            if outputs is not None:
                break
        if outputs is None:
            (out / f"chunk_{c['k']:03d}.failed").write_text("\n".join(errors))
            print(json.dumps({"chunk": c["k"], "failed": errors}), flush=True)
            continue
        tmp = dst.with_suffix(".tmp")
        save_sam3_jsonl(tmp, outputs, video_fps=args.fps, with_masks=True,
                        meta={"chunk": c["k"], "first": c["first"], "last": c["last"], "prompt": args.prompt,
                              "prompt_frame": prompt_frame, "checkpoint": Path(args.ckpt).name, "errors": errors})
        tmp.rename(dst)
        n_obj = [len(o["out_obj_ids"]) for o in outputs.values()]
        ids = set()
        for o in outputs.values():
            ids.update(int(i) for i in o["out_obj_ids"])
        dt = time.time() - t0
        print(json.dumps({"chunk": c["k"], "frames": len(outputs), "objects_per_frame_mean": round(float(np.mean(n_obj)), 2),
                          "objects_min_max": [int(min(n_obj)), int(max(n_obj))], "distinct_ids": len(ids),
                          "seconds": round(dt, 1), "fps": round(len(outputs) / dt, 2),
                          "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}), flush=True)


if __name__ == "__main__":
    main()

"""Télécharge les poids entraînés de l'identification et vérifie leur empreinte SHA-256.

Les poids sont trop lourds pour l'historique git : ils sont joints à la pré-publication GitHub « poids-2026-12-03 »
du dépôt. Ce que contient chaque fichier, et sur quoi il a été entraîné : docs/poids.md.

Par défaut, les fichiers vont dans work/poids/ à la racine du dépôt (dossier ignoré par git). Un fichier déjà présent
et intact n'est pas retéléchargé.

Utilisation : python telecharger_poids.py [--out DOSSIER] [nom ...]   (par défaut : tous)
              python telecharger_poids.py --liste
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

DEPOT = "toxdu34/pfr_trackgoat"
TAG = "poids-2026-12-03"
# nom du fichier joint : (taille en octets, SHA-256, rôle)
POIDS = {
    "yolo11s-seg_ch1.pt": (20583332, "baf0be6f6920b9956e9c9d5d2a0adc619be2acc0f1ca439553a437583cb2f06c",
                          "YOLO11s-seg, pistes de la chaîne en place"),
    "miewid_r1.pt": (206190621, "619678a2268a4412cad39b9a551112a28a5b601d5a49ed13d700465054126955",
                    "MiewID auto-entraîné r1, classifieur en place"),
    "miewid_nobal_s1.pt": (206190621, "c1531d218b8706c2557ec3bd8689c1129a574fd5804f7d2031fc63cedead3352",
                          "MiewID auto-entraîné, graine 1 (ens4)"),
    "miewid_bal_s0.pt": (206190621, "96c65f32f91eac456c9aa996d5e28fcd84d4e17404721e8139ee70df2f6d71ee",
                        "MiewID auto-entraîné, classes rééquilibrées, graine 0 (ens4)"),
    "miewid_bal_s1.pt": (206190621, "dd786306fdde86c5d152f79fb3681a3b176251260a14ffbb96ebd8730e6d297a",
                        "MiewID auto-entraîné, classes rééquilibrées, graine 1 (ens4)"),
    "miewid_masked_18h.pt": (206191837, "8701c60e5f026c143c33ef817a7b9c778193f29b044ae025637d76e9480c7c56",
                            "MiewID sur 18 h seulement, sans arrière-plan (témoin)"),
    "miewid_box_18h.pt": (206188125, "175bba1574769cbceaf66b0edd5200115610568db951518dbd165a4ae564590e",
                         "MiewID sur 18 h seulement, avec arrière-plan"),
    "yolo11s_ch1_18h.pt": (19251866, "7283ac3d922610c7f9aa9387e95985f0f6600d94c98798d486e9b25027bda56f",
                          "YOLO11s détection, première version"),
    "metadonnees_entrainement.tar.gz": (113660, "9bf5eb88c8e06bcb7582bd3bef40810ee4d133234b7444cde97290d7c028ec92",
                                       "paramètres et résultats d'entraînement"),
}


def empreinte(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def taille_lisible(n: int) -> str:
    return f"{n / 1e6:.0f} Mo" if n >= 1e6 else f"{n / 1e3:.0f} Ko"


def intact(p: Path, taille: int, sha: str) -> bool:
    return p.is_file() and p.stat().st_size == taille and empreinte(p) == sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("noms", nargs="*", help="fichiers à télécharger (par défaut : tous)")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "work" / "poids")
    ap.add_argument("--liste", action="store_true", help="afficher les fichiers disponibles et quitter")
    args = ap.parse_args()
    if args.liste:
        for nom, (taille, _, role) in POIDS.items():
            print(f"{nom:32s} {taille_lisible(taille):>7s}  {role}")
        return
    inconnus = [n for n in args.noms if n not in POIDS]
    if inconnus:
        sys.exit(f"inconnu : {', '.join(inconnus)} (voir --liste)")
    args.out.mkdir(parents=True, exist_ok=True)
    for nom in args.noms or list(POIDS):
        taille, sha, _ = POIDS[nom]
        dest = args.out / nom
        if intact(dest, taille, sha):
            print(f"{nom} : déjà présent et intact")
            continue
        url = f"https://github.com/{DEPOT}/releases/download/{TAG}/{nom}"
        part = dest.with_name(nom + ".part")
        print(f"{nom} : téléchargement ({taille_lisible(taille)})", flush=True)
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        if not intact(part, taille, sha):
            part.unlink()
            sys.exit(f"{nom} : taille ou empreinte différente de celle attendue ; fichier supprimé")
        part.replace(dest)
        print(f"{nom} : vérifié -> {dest}")


if __name__ == "__main__":
    main()

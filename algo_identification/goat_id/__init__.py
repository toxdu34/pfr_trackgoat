"""Identification individuelle des chèvres à partir des pistes SAM 3.

Chaîne de traitement : masklets SAM 3 -> TrackTable (une ligne par objet et par
pas de temps) -> événements de contact (risque d'échange d'identité) -> indices
(lectures de marques, classifieur du troupeau) -> lissage HMM par chèvre +
affectation hongroise à chaque pas.
"""

from .tracks import TrackTable
from .sam3_io import table_from_sam3, save_sam3_jsonl, load_sam3_jsonl, rle_encode, rle_decode
from .events import detect_contacts
from .evidence import Evidence, MarkModel, classifier_loglr
from .assign import AssignParams, posteriors, decode, identify
from .metrics import identity_metrics, time_to_correction

__all__ = [
    "TrackTable",
    "table_from_sam3", "save_sam3_jsonl", "load_sam3_jsonl", "rle_encode", "rle_decode",
    "detect_contacts",
    "Evidence", "MarkModel", "classifier_loglr",
    "AssignParams", "posteriors", "decode", "identify",
    "identity_metrics", "time_to_correction",
]

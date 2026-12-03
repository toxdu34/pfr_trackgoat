import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goat_id import (AssignParams, Evidence, MarkModel, TrackTable, detect_contacts, identify,
                     identity_metrics, load_sam3_jsonl, rle_decode, rle_encode, save_sam3_jsonl,
                     table_from_sam3)
from goat_id.simulate import SimConfig, simulate


def _two_track_table(T=20, ids=(10, 11)):
    tab = TrackTable(step_hz=1.0)
    for _ in range(T):
        tab.append(list(ids), [[0.1, 0.1, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1]], [0.9, 0.9])
    return tab


def test_rle_roundtrip():
    rng = np.random.default_rng(0)
    for first in (0, 1):
        m = rng.random((7, 5)) > 0.5
        m[0, 0] = bool(first)
        assert np.array_equal(rle_decode(rle_encode(m)), m)
    empty = np.zeros((3, 4), dtype=bool)
    assert np.array_equal(rle_decode(rle_encode(empty)), empty)


def test_contacts_end_event():
    tab = TrackTable(step_hz=1.0)
    near = [[0.10, 0.1, 0.1, 0.1], [0.15, 0.1, 0.1, 0.1]]
    far = [[0.10, 0.1, 0.1, 0.1], [0.60, 0.1, 0.1, 0.1]]
    for boxes in (far, near, near, far):
        tab.append([1, 2], boxes, [0.9, 0.9])
    assert detect_contacts(tab) == [(3, 1, 2)]


def test_contacts_merge_short_separations():
    tab = TrackTable(step_hz=1.0)
    near = [[0.10, 0.1, 0.1, 0.1], [0.15, 0.1, 0.1, 0.1]]
    far = [[0.10, 0.1, 0.1, 0.1], [0.60, 0.1, 0.1, 0.1]]
    for boxes in (near, far, near, near, far, far, far, near, far, far, far):
        tab.append([1, 2], boxes, [0.9, 0.9])
    assert detect_contacts(tab) == [(1, 1, 2), (4, 1, 2), (8, 1, 2)]
    # une séparation d'un pas est fusionnée ; celle de trois pas ne l'est pas
    assert detect_contacts(tab, merge_gap=2) == [(4, 1, 2), (8, 1, 2)]
    assert detect_contacts(tab, merge_gap=2, min_steps=2) == [(4, 1, 2)]


def test_swap_is_recovered_with_contact():
    tab = _two_track_table()
    ev = Evidence(2)
    ev.add(2, 10, np.array([4.0, -4.0]))    # la piste 10 est la chèvre 0 au début
    ev.add(15, 10, np.array([-4.0, 4.0]))   # la piste 10 est la chèvre 1 à la fin
    labels, _, _ = identify(tab, ev, 2, AssignParams(accept=0.5), contacts=[(10, 10, 11)])
    col = tab.col(0, 10)
    assert labels[5][col] == 0 and labels[15][col] == 1
    assert labels[5][1 - col] == 1 and labels[15][1 - col] == 0


def test_exclusion_labels_last_free_track():
    tab = TrackTable(step_hz=1.0)
    for _ in range(5):
        tab.append([1, 2, 3], [[0.1, 0.1, .05, .05], [0.4, 0.4, .05, .05], [0.8, 0.8, .05, .05]], [.9, .9, .9])
    # indices neutres sur les autres chèvres : seule la passe d'exclusion peut trancher la piste 3
    ev = Evidence(3)
    ev.add(0, 1, np.array([6.0, 0.0, 0.0]))
    ev.add(0, 2, np.array([0.0, 6.0, 0.0]))
    lab_on, _, _ = identify(tab, ev, 3, AssignParams(exclusion=True), contacts=[])
    lab_off, _, _ = identify(tab, ev, 3, AssignParams(exclusion=False), contacts=[])
    assert lab_on[2].tolist() == [0, 1, 2]
    assert lab_off[2].tolist()[2] == -1


def test_exclusion_survives_goat_with_all_mass_on_used_track():
    from goat_id.assign import _assign_step
    # colonnes : piste 0, piste 1, absente. Les chèvres 0 et 1 se disputent la piste 0 sans masse ailleurs (0/0 à la
    # passe d'exclusion, cas rencontré à 19 h) ; la chèvre 2 doit quand même recevoir la piste 1.
    G = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.45, 0.05]])
    labels, _ = _assign_step(G, 2, AssignParams())
    assert labels[0] in (0, 1) and labels[1] == 2


def test_mark_model_prefers_true_goat():
    mm = MarkModel(["V", "T", "T1"], ["V", "T", "T1", None], confusable={"T": "T1", "T1": "T"})
    llr = mm.llr(1)  # le lecteur lit « T »
    assert int(np.argmax(llr)) == 1 and llr[2] > llr[0]


def test_sam3_jsonl_roundtrip(tmp_path):
    m1 = np.zeros((4, 6), dtype=bool); m1[1:3, 1:3] = True
    m0 = np.zeros((4, 6), dtype=bool)
    outputs = {
        0: {"out_obj_ids": np.array([3, 1]), "out_probs": np.array([0.8, 0.9]),
            "out_boxes_xywh": np.array([[.1, .1, .2, .2], [.5, .5, .2, .2]]),
            "out_binary_masks": np.stack([m1, m0])},
        1: {"out_obj_ids": np.array([1]), "out_probs": np.array([0.7]),
            "out_boxes_xywh": np.array([[.5, .5, .2, .2]]), "out_binary_masks": m1[None]},
    }
    p = tmp_path / "x.jsonl"
    save_sam3_jsonl(p, outputs, video_fps=10.0)
    header, frames = load_sam3_jsonl(p)
    assert header["video_fps"] == 10.0
    tab = table_from_sam3(frames, video_fps=10.0, step_hz=10.0)
    assert tab.objs[0].tolist() == [3]          # l'objet 1 avait un masque vide à l'image 0
    assert tab.objs[1].tolist() == [1]


def test_simulated_end_to_end_sanity():
    sim = simulate(SimConfig(duration_s=300, read_rate_per_s=1.0, seed=1))
    mm = MarkModel(sim.codes, sim.goat_codes, confusable=sim.confusable)
    ev = Evidence(sim.cfg.n_goats)
    for t, o, c, conf in sim.mark_reads:
        ev.add(t, o, mm.llr(c, conf))
    labels, _, _ = identify(sim.table, ev, sim.cfg.n_goats)
    m = identity_metrics(sim.gt, labels)
    assert m["precision"] > 0.9 and m["correct_time_fraction"] > 0.6


def test_fixed_lag_matches_forward_and_forward_backward():
    from goat_id.assign import posteriors, posteriors_lag
    sim = simulate(SimConfig(duration_s=120, read_rate_per_s=0.5, seed=2))
    mm = MarkModel(sim.codes, sim.goat_codes, confusable=sim.confusable)
    ev = Evidence(sim.cfg.n_goats)
    for t, o, c, conf in sim.mark_reads:
        ev.add(t, o, mm.llr(c, conf))
    tab, n = sim.table, sim.cfg.n_goats
    con = detect_contacts(tab)
    fwd = posteriors(tab, ev, con, n, AssignParams(smoothing="forward"))
    fb = posteriors(tab, ev, con, n, AssignParams())
    lag = posteriors_lag(tab, ev, con, n, [0, 10, tab.T], AssignParams())
    for t in range(tab.T):
        assert np.allclose(lag[0][t], fwd[t]) and np.allclose(lag[tab.T][t], fb[t])
    # un retard intermédiaire se situe entre les deux : identique à l'avant-arrière quand t + 10 atteint la fin
    assert np.allclose(lag[10][tab.T - 5], fb[tab.T - 5])


"""Unit tests on small synthetic data (no challenge files needed)."""
import numpy as np
import pandas as pd

from pgk2delml import chem, ensembles, selection, stage1, trainsets
from pgk2delml.config import Workspace


def test_tanimoto_known_values():
    a = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=np.uint8)
    t = chem.tanimoto(a)
    assert np.allclose(np.diag(t), 1.0, atol=1e-6)
    assert np.isclose(t[0, 1], 0.5, atol=1e-6)


def test_butina_cluster_assignment():
    bits = np.zeros((6, 8), dtype=np.uint8)
    bits[:3, :4] = 1                       # rows 0-2 identical
    bits[3:, 4:] = 1                       # rows 3-5 identical, disjoint from the first group
    clusters = chem.butina_clusters(bits, 0.4)
    assert sorted(len(v) for v in clusters.values()) == [3, 3]
    assert all(v == sorted(v) for v in clusters.values())          # members in row order


def test_rank_percentile_ties_and_range():
    p = chem.rank_percentile(np.array([1.0, 1.0, 3.0, 2.0]))
    assert p.max() == 1.0 and np.isclose(p[0], p[1]) and p[2] > p[3] > p[0]


def test_upweight_non_del_positives_only_repeats_non_del():
    t = pd.DataFrame({"SMILES": list("abcde"), "label": [1, 1, 0, 1, 0],
                      "source": [trainsets.DEL_POSITIVE, "chembl_pgk_hingebinder", "del_negative_pool", "medchemexpress", "x"]})
    out = trainsets.upweight_non_del_positives(t, 5)
    assert len(out) == 5 + 4 * 2
    assert (out.SMILES == "b").sum() == 5 and (out.SMILES == "a").sum() == 1


def test_al_training_rows_order_and_weights():
    al = pd.DataFrame({"Label": [0, 1, 0, 1]})
    rows, y = trainsets.al_training_rows(al, np.array([10, 11, 12, 13]), 3)
    assert list(rows[:2]) == [10, 12] and y[:2].sum() == 0               # negatives once, first
    assert (y == 1).sum() == 6 and list(rows[2:5]) == [11, 13, 11]      # the positive block is tiled, as in the original fits


def test_group_mean_weights_groups_equally():
    p = {("g1", "f", "a"): np.array([0.0, 1.0]), ("g1", "f", "b"): np.array([0.0, 1.0]), ("g2", "f", "c"): np.array([1.0, 0.0])}
    groups = {"g1": [], "g2": []}
    assert np.allclose(ensembles.group_mean(p, groups), [0.5, 0.5])


def test_challenge_docking_joins_by_id_and_ranks_missing_scores_at_the_minimum(tmp_path):
    ws = Workspace(tmp_path, tmp_path, tmp_path)
    (ws.reference / "docking_cnn_vs.csv").write_text("CatalogID,CNN_VS\nB,3.0\nA,1.0\nC,\n")
    scores = stage1.docking_score(ws, np.array(["C", "B", "A"]))
    np.testing.assert_array_equal(scores, [0.5, 1.0, 0.5])


def test_model_counts_match_the_report():
    assert len(ensembles.specs(ensembles.DELML_GROUPS)) == 33
    assert len(ensembles.specs(ensembles.NDAL_GROUPS)) == 24


def _scores(n=300, seed=0):
    rng = np.random.default_rng(seed)
    r = lambda: chem.rank_percentile(rng.random(n))
    unl = np.ones(n, dtype=bool)
    unl[:5] = False
    return selection.Scores(delml=r(), ndal=r(), ext=r(), docking=r(), alsim=r(), unlabelled=unl)


CFG = {"stage1": {"ndal_top": 100, "ext_top": 10, "docking_top": 10, "al_similarity_top": 10},
       "selection": {"n_total": 6, "n_delml_slots": 4, "delml_cluster_pool": 50, "butina_threshold": 0.4,
                     "similarity_slot_max_tanimoto": 0.4, "similarity_slot_candidates": 200}}


def test_selection_never_picks_labelled_and_is_unique():
    s = _scores()
    bits = (np.random.default_rng(1).random((300, 64)) < 0.2).astype(np.uint8)
    final, pool = selection.select_final(s, bits, CFG)
    assert len(final) == 6 == len(set(final))
    assert all(s.unlabelled[i] for i in final)
    assert pool[final[:4]].all()                                    # DEL-ML slots come from the shortlist


def test_score_table_tiers_and_labels():
    s = _scores()
    bits = (np.random.default_rng(1).random((300, 64)) < 0.2).astype(np.uint8)
    final, pool = selection.select_final(s, bits, CFG)
    ids = np.array([f"Z{i}" for i in range(300)])
    al = pd.DataFrame({"CatalogID": ids[:5], "Label": [1, 0, 0, 0, 0]})
    t = selection.score_table(s, final, pool, ids, al).set_index("CatalogID")
    assert t.Score["Z0"] == 1.0 and (t.Score[["Z1", "Z2", "Z3", "Z4"]] == 0.0).all()
    free = t.drop(index=ids[:5])
    sel, rest = free[free.Sel_50 == 1], free[free.Sel_50 == 0]
    assert sel.Score.min() > rest.Score.max()                       # selected tier on top
    assert t.Sel_50.sum() == 6 and free.Score.between(0, 1, inclusive="neither").all()

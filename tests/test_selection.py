"""Selection budgets cannot admit labelled or out-of-pool compounds."""
import numpy as np
import pytest

from pgk2delml import selection


def config(**overrides):
    values = dict(n_total=3, n_delml_slots=2, delml_cluster_pool=100,
                  butina_threshold=0.4, similarity_slot_max_tanimoto=0.4,
                  similarity_slot_candidates=100)
    values.update(overrides)
    return {"selection": values, "stage1": dict(ndal_top=100, ext_top=100,
                                               docking_top=0, al_similarity_top=100)}


@pytest.mark.parametrize("budget, expected", [(0, []), (1, [1]), (2, [1, 3]), (100, [1, 3])])
def test_shortlist_filters_labelled_rows_before_budget_and_preserves_ties(budget, expected):
    score = np.array([100.0, 2.0, 99.0, 2.0])
    eligible = np.array([False, True, False, True])
    mask = selection.top_unlabelled(score, eligible, budget)
    assert np.flatnonzero(mask).tolist() == expected


def test_shortlist_with_no_eligible_compounds_is_empty():
    assert not selection.top_unlabelled(np.array([100.0, 99.0]), np.zeros(2, bool), 100).any()


def test_delml_oversized_budgets_cannot_admit_high_scoring_outside_pool():
    score = np.array([100.0, 2.0, 99.0, 2.0])
    pool = np.array([False, True, False, True])
    assert selection.delml_slots(score, pool, np.eye(4), config(n_delml_slots=4)) == [1, 3]


def test_delml_score_order_and_ties_are_stable():
    score = np.array([1.0, 3.0, 3.0, 2.0])
    assert selection.delml_slots(score, np.ones(4, bool), np.eye(4),
                                 config(delml_cluster_pool=3, n_delml_slots=3)) == [1, 2, 3]


@pytest.mark.parametrize("pool, overrides", [([False, False], {}),
                                            ([True, True], {"delml_cluster_pool": 0}),
                                            ([True, True], {"n_delml_slots": 0})])
def test_delml_empty_pool_or_zero_budget_selects_nothing(pool, overrides):
    assert selection.delml_slots(np.array([2.0, 1.0]), np.array(pool), np.eye(2), config(**overrides)) == []


def test_similarity_oversized_budget_excludes_labelled_and_stops_when_candidates_run_out():
    score = np.array([100.0, 2.0, 99.0, 2.0])
    eligible = np.array([False, True, False, True])
    assert selection.similarity_slots([], score, eligible, np.eye(4), config(n_total=3)) == [1, 3]


def test_similarity_respects_diversity_when_insufficient_candidates_remain():
    assert selection.similarity_slots([0], np.array([0.0, 2.0, 1.0]), np.ones(3, bool),
                                     np.array([[1, 0], [1, 0], [0, 1]]), config(n_total=3)) == [0, 2]


@pytest.mark.parametrize("eligible, overrides", [([False, False], {}),
                                                ([True, True], {"similarity_slot_candidates": 0}),
                                                ([True, True], {"n_total": 0})])
def test_similarity_empty_candidates_or_zero_budget_selects_nothing(eligible, overrides):
    assert selection.similarity_slots([], np.array([2.0, 1.0]), np.array(eligible),
                                     np.eye(2), config(**overrides)) == []


def test_similarity_preserves_full_quota_and_does_not_mutate_picks():
    picks = [1, 3]
    result = selection.similarity_slots(picks, np.array([100.0, 2.0, 99.0, 1.0]),
                                        np.ones(4, bool), np.eye(4), config(n_total=2))
    assert result == picks == [1, 3]
    assert result is not picks


@pytest.mark.parametrize("delml_quota", [2, 4])
def test_final_selection_exact_quota_and_label_exclusion_with_oversized_pools(delml_quota):
    score = np.array([100.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    eligible = np.array([False, True, True, True, True, True])
    scores = selection.Scores(score, score, score, score, score, eligible)
    final, pool = selection.select_final(scores, np.eye(6), config(n_total=4, n_delml_slots=delml_quota))
    assert final == [1, 2, 3, 4]
    assert np.flatnonzero(pool).tolist() == [1, 2, 3, 4, 5]


def test_final_selection_reports_insufficient_eligible_compounds():
    score = np.array([100.0, 2.0, 1.0])
    eligible = np.array([False, True, True])
    scores = selection.Scores(score, score, score, score, score, eligible)
    with pytest.raises(RuntimeError, match="selected 2 compounds instead of 3"):
        selection.select_final(scores, np.eye(3), config(n_total=3, n_delml_slots=1))

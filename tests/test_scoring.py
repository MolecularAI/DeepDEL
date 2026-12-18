"""Settings, library handling and selection sizes of ``pgk2delml score`` (no GPU, no model, no raw challenge data needed)."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from pgk2delml.config import load_config
from pgk2delml.scoring import library, settings, steps

CFG = load_config()


def _settings(tmp_path, **kw):
    lib = tmp_path / "lib.csv"
    pd.DataFrame({"ID": ["a", "b", "c", "d"], "SMILES": ["CCOc1ccccc1", "not a smiles", "c1ccccc1OCC", "CCN(CC)CC"]}).to_csv(lib, index=False)
    y = {"library": str(lib), "work": str(tmp_path / "w"), "output": str(tmp_path / "out" / "r.csv"), **kw}
    f = tmp_path / "s.yaml"
    f.write_text("\n".join(f"{k}: {v}" for k, v in y.items()))
    return settings.load(f)


def test_the_default_settings_file_loads_and_means_what_it_says():
    s = settings.load()
    assert (s.n_select, s.delml_fraction, s.id_column, s.smiles_column) == (100, 0.7, "ID", "SMILES")
    assert s.library.name == "library.csv" and s.output.name == "scores.csv" and s.selected_output.name == "scores_selected.csv"


def test_unknown_keys_and_bad_values_are_rejected(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("n_selct: 10\n")
    with pytest.raises(SystemExit, match="unknown key"):
        settings.load(f)
    f.write_text("n_select: 1\n")
    with pytest.raises(SystemExit, match="n_select"):
        settings.load(f)
    f.write_text("delml_fraction: 1.5\n")
    with pytest.raises(SystemExit, match="delml_fraction"):
        settings.load(f)


def test_selection_sizes_follow_n_select_and_the_pools_scale_with_the_library(tmp_path):
    s = _settings(tmp_path)
    full = settings.scoring_config(CFG, s, 184632)
    assert (full["selection"]["n_total"], full["selection"]["n_delml_slots"]) == (100, 70)
    assert full["stage1"]["ndal_top"] == 8200 and full["stage1"]["docking_top"] == 0
    small = settings.scoring_config(CFG, s, 20000)
    assert small["stage1"]["docking_top"] == 0 and small["stage1"]["ndal_top"] == round(8200 * 20000 / 184632)
    assert small["selection"]["delml_cluster_pool"] >= 700 and all(v <= 20000 for k, v in small["stage1"].items() if k.endswith("_top"))
    fifty = settings.scoring_config(CFG, _settings(tmp_path, n_select=50, delml_fraction=0.7), 184632)
    assert (fifty["selection"]["n_total"], fifty["selection"]["n_delml_slots"]) == (50, 35)


def test_missing_inputs_are_explained(tmp_path):
    s = _settings(tmp_path, library=str(tmp_path / "nothing.csv"), training_workspace=str(tmp_path / "no_work"))
    with pytest.raises(SystemExit) as e:
        settings.check_inputs(s)
    assert "library not found" in str(e.value) and "training workspace" in str(e.value) and "submit_all" in str(e.value)


def test_library_handles_invalid_duplicate_and_labelled_compounds(tmp_path):
    s = _settings(tmp_path)
    labels = pd.Series({"CCOc1ccccc1": 1.0}, name="Label")          # canonical SMILES -> active-learning label
    lib = library.prepare(s, n_jobs=1, label_of=labels)
    assert list(lib.status) == ["ok", "invalid_smiles", "duplicate", "ok"]
    assert lib.compound_row.tolist() == [0, -1, 0, 1]
    assert lib.AL_label.tolist()[0] == 1 and lib.AL_label.tolist()[2] == 1 and pd.isna(lib.AL_label[3])
    comp = pd.read_csv(s.work / "compounds.csv")
    assert len(comp) == 2 and comp.is_library.all()


def test_a_missing_id_column_falls_back_to_row_numbers(tmp_path):
    s = _settings(tmp_path, id_column="no_such_column")
    lib = library.read_input(s.library, s.smiles_column, s.id_column)
    assert lib.ID.tolist() == ["1", "2", "3", "4"]


def test_docking_is_opt_in_and_preserves_challenge_settings(tmp_path):
    s = _settings(tmp_path, docking_scores="null", docking_column="CNN_VS")
    assert settings.load().docking_scores is s.docking_scores is None
    n = CFG["library"]["n_test"]
    assert settings.scoring_config(CFG, s, n)["stage1"]["docking_top"] == 0
    enabled = replace(s, docking_scores=s.library)
    assert settings.scoring_config(CFG, enabled, n)["stage1"]["docking_top"] == 1000
    assert settings.scoring_config(CFG, enabled, n * 2)["stage1"]["docking_top"] == 2000
    assert CFG["stage1"]["docking_top"] == 1000


def test_inline_scores_without_ids_require_original_smiles_order(tmp_path):
    s = _settings(tmp_path, docking_scores=tmp_path / "lib.csv", docking_column="Affinity")
    s.library.write_text("SMILES,Affinity\nCC,2\nCCC,1\nN,\n")
    lib = library.prepare(s, n_jobs=1)
    np.testing.assert_equal(steps.docking_percentile(s, lib, 3), [1.0, 0.5, np.nan])
    s.library.write_text("SMILES,Affinity\nCCC,1\nCC,2\nN,\n")
    with pytest.raises(SystemExit, match="row order"):
        steps.docking_percentile(s, lib, 3)


def test_docking_ignores_invalid_rows_and_uses_first_occurrence(tmp_path):
    s = _settings(tmp_path, docking_scores=tmp_path / "scores.csv")
    s.docking_scores.write_text("CatalogID,CNN_VS\nb,99\nc,88\nd,2\na,1\n")
    lib = library.prepare(s, n_jobs=1)
    np.testing.assert_equal(steps.docking_percentile(s, lib, 2), [0.5, 1.0])
    s.docking_scores.write_text("CatalogID,CNN_VS\nb,99\nc,88\n")
    with pytest.raises(SystemExit, match="first occurrences"):
        steps.docking_percentile(s, lib, 2)


@pytest.mark.parametrize("data, message", [
    ("", "empty docking score file"),
    ("ID,value\na,1", "docking_column"),
    ("other,CNN_VS\na,1", "ID column"),
    ("ID,CNN_VS\na,1\na,2", "unique"),
    ("ID,CNN_VS\n,1", "nonempty"),
    ("ID,CNN_VS\nx,1", "no finite"),
    ("ID,CNN_VS\na,bad", "nonnumeric"),
    ("ID,CNN_VS\na,inf", "infinite"),
])
def test_bad_docking_input_is_rejected(tmp_path, data, message):
    s = _settings(tmp_path, docking_scores=tmp_path / "scores.csv")
    s.docking_scores.write_text(data)
    with pytest.raises(SystemExit, match=message):
        library.read_docking_scores(s, library.read_input(s.library, s.smiles_column, s.id_column))


def test_docking_file_must_exist_and_cannot_be_overwritten(tmp_path):
    s = _settings(tmp_path, docking_scores=tmp_path / "scores.csv")
    with pytest.raises(SystemExit, match="docking_scores file not found"):
        settings.check_inputs(s)
    s.docking_scores.write_text("ID,CNN_VS\na,1\n")
    with pytest.raises(SystemExit, match="overwrite"):
        settings.check_paths(replace(s, output=s.docking_scores))


def test_inference_rejects_collisions_before_writing(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    ledger = train / "compounds.csv"
    ledger.write_text("original\n")
    alias = tmp_path / "link"
    alias.symlink_to(train)
    s = _settings(tmp_path, training_workspace=train)
    for work in (train, alias):
        with pytest.raises(SystemExit, match="separate"):
            library.prepare(replace(s, work=work), n_jobs=1)
    for output in (s.library, alias / "compounds.csv", s.work / "library.csv"):
        with pytest.raises(SystemExit, match="overwrite"):
            settings.check_inputs(replace(s, output=output))
    s.output.parent.mkdir()
    s.selected_output.hardlink_to(ledger)
    with pytest.raises(SystemExit, match="overwrite"):
        settings.check_inputs(s)
    assert ledger.read_text() == "original\n" and not s.work.exists()


def test_training_preflight_checks_configuration_tables_and_features(tmp_path, monkeypatch):
    from pgk2delml import cache

    monkeypatch.setattr(settings, "FEATURES", ["ecfp4"])
    config = tmp_path / "train.yaml"
    root = tmp_path / "train"
    s = _settings(tmp_path, config=config, training_workspace=root)
    with pytest.raises(SystemExit, match="train.yaml"):
        settings.check_inputs(s)
    config.write_text(yaml.safe_dump({**CFG, "paths": {"raw": str(tmp_path), "reference": str(tmp_path)}}))
    for name in ("Val-Test-set.zip", "active_learning_data.csv", "al_smiles_corrections.csv",
                 "external_references.csv", "ndal_decoys.csv"):
        (tmp_path / name).touch()
    (root / "tables").mkdir(parents=True)
    (root / "features").mkdir()
    comp = root / "compounds.csv"
    comp.write_text("SMILES,is_library\nCC,True\n")
    feat = root / "features/ecfp4.npy"
    feat.touch()
    with pytest.raises(SystemExit, match="training_ndal.csv"):
        settings.check_inputs(s)
    for target in ("delml", "ndal"):
        (root / f"tables/training_{target}.csv").write_text("SMILES,label,source\nCC,1,test\n")
    with pytest.raises(SystemExit, match="Invalid training workspace"):
        settings.check_inputs(s)
    np.save(feat, np.zeros((2, 3)))
    with pytest.raises(SystemExit, match="one row per compound"):
        settings.check_inputs(s)
    np.save(feat, np.zeros((1, 3)))
    with pytest.raises(SystemExit, match="provenance"):
        settings.check_inputs(s)
    cache.save(feat, np.zeros((1, 3)), {"kind": "fingerprint", "feature": "ecfp4", "compounds": cache.file_hash(comp)})
    settings.check_inputs(s)
    dock = tmp_path / "scores.csv"
    dock.write_text("ID,CNN_VS\nunknown,1\n")
    with pytest.raises(SystemExit, match="no finite"):
        settings.check_inputs(replace(s, docking_scores=dock))
    comp.write_text("SMILES,is_library\nCC,False\n")
    with pytest.raises(SystemExit, match="ordered compounds"):
        settings.check_inputs(s)


def test_final_selection_keeps_text_ids_and_numeric_labels(tmp_path, monkeypatch):
    s = _settings(tmp_path, id_column="Code", n_select=2)
    s.library.write_text("SMILES,Code,CNN_VS\nCC,0007,10\nCCC,7,1\nN,0012,5\nO,NA,3\n")
    library.prepare(s, n_jobs=1, label_of=pd.Series({"O": 0.0}))
    ctx = SimpleNamespace(comp=pd.DataFrame({"SMILES": ["CC"]}), al_test_rows=np.array([0]), y_al=np.array([1]))
    monkeypatch.setattr(steps, "_setup", lambda s: (CFG, None, None))
    monkeypatch.setattr(steps.fitting, "Context", lambda *args: ctx)
    monkeypatch.setattr(steps.fitting, "load_predictions", lambda *args, **kw: {("fp", "avalon", "et"): np.arange(4)})
    monkeypatch.setattr(steps.io, "read_reference", lambda *args: ctx.comp.assign(sand_original=True))
    monkeypatch.setattr(steps.features, "load", lambda ws, name, rows=None, **kw:
                        np.eye(4, dtype=np.float32) if rows is None else np.eye(4, dtype=np.float32)[rows])
    out = steps.select(s)
    assert out.ID.tolist() == ["0007", "7", "0012", "NA"]
    assert out.docking_CNN_VS.isna().all()
    assert pd.read_csv(s.selected_output).docking_CNN_VS.isna().all()
    assert out.AL_label.isna().sum() == 3 and out.Score.iloc[3] == 0
    assert pd.read_csv(s.output, dtype=str, keep_default_na=False).ID.tolist() == out.ID.tolist()

    inline = steps.select(replace(s, docking_scores=s.library))
    assert inline.docking_CNN_VS.tolist() == [1.0, 0.25, 0.75, 0.50]
    dock = tmp_path / "scores.csv"
    dock.write_text("CNN_VS,Code\n1,7\n10,0007\n5,0012\n3,NA\n")
    separate = steps.select(replace(s, docking_scores=dock))
    pd.testing.assert_frame_equal(inline, separate)


def test_sparse_docking_adds_only_scored_eligible_compounds(tmp_path, monkeypatch):
    # NDAL covers the last 400 rows. Only one of the two scored rows is unlabelled.
    n = 500
    s = _settings(tmp_path, n_select=2, docking_scores=tmp_path / "scores.csv")
    s.docking_scores.write_text("ID,CNN_VS\n0,100\n9,2\n")
    s.work.mkdir()
    comp = pd.DataFrame({"SMILES": [f"mol{i}" for i in range(n)], "AL_label": [1.0] + [np.nan] * (n - 1)})
    comp.to_csv(s.work / "compounds.csv", index=False)
    comp.assign(ID=np.arange(n), compound_row=np.arange(n), status="ok").to_csv(s.work / "library.csv", index=False)
    ctx = SimpleNamespace(comp=comp, al_test_rows=np.array([0]), y_al=np.array([1]))
    monkeypatch.setattr(steps, "_setup", lambda s: (CFG, None, None))
    monkeypatch.setattr(steps.fitting, "Context", lambda *args: ctx)
    monkeypatch.setattr(steps.fitting, "load_predictions", lambda *args, **kw: {("fp", "avalon", "et"): np.arange(n)})
    monkeypatch.setattr(steps.io, "read_reference", lambda *args: comp.iloc[:1].assign(sand_original=True))
    monkeypatch.setattr(steps.features, "load", lambda *args, **kw: np.eye(n, dtype=np.float32))
    monkeypatch.setattr(steps.stage1, "max_tanimoto", lambda *args: np.arange(n))
    monkeypatch.setattr(steps.stage1, "max_cosine", lambda *args: np.arange(n))

    original = steps.select(replace(s, docking_scores=None))
    scored = steps.select(s)
    assert original.in_shortlist.sum() == 400
    assert scored.in_shortlist.sum() == 401
    assert scored.index[scored.in_shortlist != original.in_shortlist].tolist() == [9]
    assert scored.loc[0, "Selected"] == 0
    pd.testing.assert_frame_equal(original[["DEL_ML", "NDAL"]], scored[["DEL_ML", "NDAL"]])

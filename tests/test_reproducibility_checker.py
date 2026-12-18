"""Acceptance compares observable values and failure masks, not rank similarity."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("determinism_checker", SCRIPTS / "check_determinism.py")
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


def test_exact_checker_rejects_raw_drift_hidden_by_unchanged_ranks():
    a = np.array([[0.1], [0.9]], np.float64)
    b = a.copy()
    b[0, 0] += 1e-12
    assert np.array_equal(a.argsort(axis=0), b.argsort(axis=0))
    assert not checker.compare(a, b)["equal"]
    assert checker.compare(a, b, atol=1e-10)["equal"]


@pytest.mark.parametrize("a,b", [
    (np.array([[1., np.nan]]), np.array([[np.nan, 1.]])),
    (np.array([[1., np.inf]]), np.array([[1., -np.inf]])),
    (np.full((2, 2), np.nan), np.full((2, 2), np.nan)),
    (np.empty((0, 2)), np.empty((0, 2))),
    (np.ones((1, 2)), np.ones((2, 1))),
    (np.ones((1, 2), np.float32), np.ones((1, 2), np.float64)),
    (np.array([[1.], [2.]]), np.array([[2.], [1.]])),
    (np.array([[0., 1.]]), np.array([[-0., 1.]])),
])
def test_exact_checker_rejects_masks_empty_dtype_order_and_native_bit_changes(a, b):
    assert not checker.compare(a, b)["equal"]


def test_matching_failed_rows_are_kept_in_report():
    a = np.array([[np.nan, np.inf], [1., 2.]])
    report = checker.compare(a, a.copy())
    assert report["equal"] and report["masks_equal"]
    assert report["finite_values"] == 2


def test_workspace_normalization_preserves_model_and_seed_identity():
    import check_reproducibility as harness
    left = {"paths": {"work": "/tmp/A/work"}, "seeds": {"tree": 42}, "weights": "abcdef"}
    right = {"paths": {"work": "/tmp/B/work"}, "seeds": {"tree": 42}, "weights": "abcdef"}
    assert harness.normalized(left, Path("/tmp/A")) == harness.normalized(right, Path("/tmp/B"))
    right["seeds"]["tree"] = 43
    assert harness.normalized(left, Path("/tmp/A")) != harness.normalized(right, Path("/tmp/B"))


def test_encoder_cli_starts_separate_processes_with_explicit_source_path(tmp_path, monkeypatch):
    import json
    import subprocess
    child = tmp_path / "fake_worker.py"
    child.write_text('''import json, os, pathlib, sys
import numpy as np
out = pathlib.Path(sys.argv[1]); out.mkdir()
np.save(out / "raw.npy", np.array([[1.], [2.]], dtype=np.float32))
p = {"smiles": ["C", "CC"], "failures": [None, None], "pid": os.getpid(),
     "options": {}, "runtime": {}, "weights": {}, "source": {}, "module_path": "fixture", "actual_model_parameters": {}}
(out / "provenance.json").write_text(json.dumps(p))
''')
    original = subprocess.run
    launched = []
    def run(cmd, *, env, check):
        assert "--worker" in cmd
        assert env["PYTHONPATH"] == str(SCRIPTS.parent / "src")
        output = cmd[cmd.index("--output") + 1]
        launched.append(output)
        return original([sys.executable, str(child), output], env=env, check=check)
    monkeypatch.setattr(checker.subprocess, "run", run)
    output = tmp_path / "comparison"
    assert checker.main(["--model", "minimol", "--output", str(output)]) == 0
    report = json.loads((output / "comparison.json").read_text())
    assert len(launched) == 2 and len(set(launched)) == 2
    assert report["repeat"]["separate_process_ids"]


def test_frozen_input_guard_detects_changed_bytes_with_preserved_timestamps(tmp_path):
    import os
    import check_reproducibility as harness
    path = tmp_path / "A/compounds.csv"
    path.parent.mkdir()
    path.write_text("SMILES\nC\n")
    fixture = {"run_input_hashes": {"A": {"compounds.csv": harness.cache.file_hash(path)}}}
    harness.verify_inputs(tmp_path, "A", fixture)
    before = path.stat()
    path.write_text("SMILES\nN\n")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(RuntimeError, match="input changed"):
        harness.verify_inputs(tmp_path, "A", fixture)


@pytest.mark.parametrize("git_exit,git_revision,expected_method,expected_revision", [
    (128, "", "PGK2_SOURCE_REVISION", "archived-commit"),
    (0, "checked-out-commit", "git", "checked-out-commit"),
])
def test_execution_report_uses_explicit_archive_revision_only_when_git_unavailable(
        monkeypatch, git_exit, git_revision, expected_method, expected_revision):
    import subprocess
    import check_reproducibility as harness
    def run(cmd, **kwargs):
        if cmd[0] == "git":
            return subprocess.CompletedProcess(cmd, git_exit, stdout=git_revision, stderr="" if not git_exit else "not a git repository")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unavailable in CPU test")
    monkeypatch.setattr(harness.subprocess, "run", run)
    monkeypatch.setattr(harness.cache, "runtime_identity", lambda cfg: {"torch": None})
    monkeypatch.setenv("PGK2_SOURCE_REVISION", "archived-commit")
    report = harness.execution_report({})
    assert report["source_commit"]["revision"] == expected_revision
    assert report["source_commit"]["method"] == expected_method

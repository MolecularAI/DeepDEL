"""The ``job`` key decides between a training job and an inference job."""
import pytest

from pgk2delml import jobs
from pgk2delml.config import REPO_ROOT
from pgk2delml.scoring import settings


def _write(tmp_path, text):
    f = tmp_path / "x.yaml"
    f.write_text(text)
    return f


def test_the_shipped_files_have_the_right_job():
    assert jobs.job_type(REPO_ROOT / "configs" / "default.yaml") == "training"
    assert jobs.job_type(REPO_ROOT / "configs" / "score.yaml") == "inference"
    assert jobs.job_type(REPO_ROOT / "configs" / "legacy_features.yaml") == "training"   # written before the key existed


def test_explicit_job_wins(tmp_path):
    assert jobs.job_type(_write(tmp_path, "job: inference\nlibrary: a.csv\n")) == "inference"
    assert jobs.job_type(_write(tmp_path, "job: training\nmode: exact\npaths: {work: w}\n")) == "training"
    assert jobs.job_type(_write(tmp_path, "job: inference\n")) == "inference"            # all defaults


def test_unknown_or_contradicting_job_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="must be one of"):
        jobs.job_type(_write(tmp_path, "job: scoring\n"))
    with pytest.raises(SystemExit, match="keys of an inference job"):
        jobs.job_type(_write(tmp_path, "job: training\nlibrary: a.csv\nn_select: 10\n"))
    with pytest.raises(SystemExit, match="keys of a training job"):
        jobs.job_type(_write(tmp_path, "job: inference\nmode: exact\npaths: {work: w}\n"))


def test_a_file_without_job_must_be_clearly_a_training_file(tmp_path):
    assert jobs.job_type(_write(tmp_path, "mode: exact\npaths: {work: w}\n")) == "training"
    with pytest.raises(SystemExit, match="add `job"):
        jobs.job_type(_write(tmp_path, "library: a.csv\nn_select: 20\n"))
    with pytest.raises(SystemExit, match="add `job"):
        jobs.job_type(_write(tmp_path, "output: r.csv\n"))


def test_the_inference_loader_accepts_its_job_key_and_refuses_a_training_file(tmp_path):
    assert settings.load(_write(tmp_path, "job: inference\nn_select: 20\n")).n_select == 20
    with pytest.raises(SystemExit, match="training job"):
        settings.load(_write(tmp_path, "job: training\n"))

import hashlib

import pytest

from pgk2delml.verify import check_sha256


def test_check_sha256_requires_identical_bytes(tmp_path):
    score_file = tmp_path / "scores.csv"
    original = b"CatalogID,Score,Sel_50\nA,0.50,0\n"
    expected = hashlib.sha256(original).hexdigest()
    score_file.write_bytes(original)
    assert check_sha256(score_file, expected.upper()) == expected

    score_file.write_bytes(b"CatalogID,Score,Sel_50\nA,0.5,0\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        check_sha256(score_file, expected)

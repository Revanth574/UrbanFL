"""Legacy archive: byte-identical copies of the committed files of the selected runs, plus provenance."""

import json
import subprocess

from tools import archive_legacy as A


def test_archive_copies_committed_blobs_byte_for_byte(tmp_path):
    # a real committed run (DP calibration, one of the 88a4 runs) at HEAD
    files = A.tracked_files("HEAD", ["results/silo1_dp/clip_calibration"])
    assert files and all(f.startswith("results/silo1_dp/clip_calibration/") for f in files)
    info = A.archive("HEAD", ["results/silo1_dp/clip_calibration"], dest=tmp_path)
    for f in files:
        blob = subprocess.run(["git", "-C", str(A.REPO), "show", f"HEAD:{f}"], capture_output=True, check=True).stdout
        assert (tmp_path / f[len("results/"):]).read_bytes() == blob
    assert info["n_files"] == len(files) and list(info["runs"]) == ["silo1_dp/clip_calibration"]
    assert info["training_commits"]["silo1_dp/clip_calibration"].startswith("570941f")
    text = A.readme(info, "reruns at 62bd411")
    assert "88a4" in text and "62bd411" in text and "570941f" in text


def test_legacy_folder_is_never_archived_again():
    assert not any(f.startswith("results/legacy_") for f in A.tracked_files("HEAD", ["results/"]))

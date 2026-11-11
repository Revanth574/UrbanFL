"""Legacy archive: byte-identical copies of the committed files of the selected runs, plus provenance."""

import json
import subprocess

from tools import archive_legacy as A


REF = "56b18d9"   # the last commit before the reruns replaced the 88a4 runs (fixed, so the test does not drift)


def test_archive_copies_committed_blobs_byte_for_byte(tmp_path):
    # a real committed run: the DP calibration, one of the 88a4 runs, as it was before the reruns
    files = A.tracked_files(REF, ["results/silo1_dp/clip_calibration"])
    assert files and all(f.startswith("results/silo1_dp/clip_calibration/") for f in files)
    info = A.archive(REF, ["results/silo1_dp/clip_calibration"], dest=tmp_path)
    for f in files:
        blob = subprocess.run(["git", "-C", str(A.REPO), "show", f"{REF}:{f}"], capture_output=True, check=True).stdout
        assert (tmp_path / f[len("results/"):]).read_bytes() == blob
    assert info["n_files"] == len(files) and list(info["runs"]) == ["silo1_dp/clip_calibration"]
    assert info["training_commits"]["silo1_dp/clip_calibration"].startswith("570941f")
    text = A.readme(info, "reruns at 62bd411")
    assert "88a4" in text and "62bd411" in text and "570941f" in text


def test_legacy_folder_is_never_archived_again():
    assert not any(f.startswith("results/legacy_") for f in A.tracked_files("HEAD", ["results/"]))


def test_committed_archive_matches_the_pre_rerun_blobs():
    # the archive committed in da07e85 is byte-identical to the originals at REF
    for f in A.tracked_files(REF, ["results/silo1_dp/clip_calibration", "results/silo1_unseen/local_only_seed0"]):
        old = subprocess.run(["git", "-C", str(A.REPO), "show", f"{REF}:{f}"], capture_output=True, check=True).stdout
        arch = "results/legacy_cache88a4/" + f[len("results/"):]
        new = subprocess.run(["git", "-C", str(A.REPO), "show", f"HEAD:{arch}"], capture_output=True, check=True).stdout
        assert old == new, arch

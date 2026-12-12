import json
from hashlib import sha256
import zipfile

import pytest
from lispyn.capsule import create_capsule, verify_capsule, reproduce_capsule
from lispyn.compiler import LispynError
from lispyn.cli import main
from test_capsule import experiment, _rewrite_capsule


def test_extended_capsule(tmp_path):
    source, notebook = experiment(tmp_path)
    data = tmp_path / "secret.csv"
    data.write_bytes(b"private dataset")
    lock = tmp_path / "requirements.lock"
    lock.write_text("numpy==2.0.0\n")
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"opaque checkpoint")
    archive = tmp_path / "extended.zip"
    assert main(["capsule", str(source), str(notebook), "-o", str(archive),
                 "--reproducible", "--lockfile", str(lock),
                 "--dataset", f"training={data}", "--git-commit", "a" * 40,
                 "--checkpoint", str(checkpoint)]) == 0
    report = verify_capsule(archive)
    provenance = report["reproducibility"]
    assert provenance["datasets"] == [{"id": "training", "bytes": len(data.read_bytes()),
                                        "sha256": sha256(data.read_bytes()).hexdigest()}]
    assert provenance["git_commit"] == "a" * 40
    with zipfile.ZipFile(archive) as z:
        assert json.loads(z.read("capsule.json"))["schema_version"] == 2
        assert "ro-crate-metadata.json" in z.namelist()
        assert "secret.csv" not in z.namelist()
        assert z.read("reproducibility/checkpoint.bin") == checkpoint.read_bytes()
    restored = tmp_path / "restored"
    assert main(["reproduce", str(archive), "-o", str(restored)]) == 0
    assert (restored / "source/experiment.hy").read_bytes() == source.read_bytes()
    assert (restored / "reproducibility/requirements.lock").read_bytes() == lock.read_bytes()
    with pytest.raises(LispynError, match="new directory"):
        reproduce_capsule(archive, restored)
    broken = tmp_path / "broken.zip"
    _rewrite_capsule(archive, broken, lambda m: m.__setitem__("reproducibility/requirements.lock", b"changed"))
    with pytest.raises(LispynError, match="integrity mismatch"):
        reproduce_capsule(broken, tmp_path / "must-not-exist")
    assert not (tmp_path / "must-not-exist").exists()


def test_restore_v1_and_reject_bad_dataset_id(tmp_path):
    source, notebook = experiment(tmp_path)
    archive = tmp_path / "legacy.zip"
    create_capsule(source, notebook, archive)
    assert reproduce_capsule(archive, tmp_path / "legacy")["valid"]
    with pytest.raises(LispynError, match="identifiers"):
        create_capsule(source, notebook, tmp_path / "invalid.zip", datasets=[("../bad", source)])


def test_verify_external_datasets(tmp_path, capsys):
    source, notebook = experiment(tmp_path)
    data = tmp_path / "data.csv"
    data.write_bytes(b"a,b")
    archive = tmp_path / "study.zip"
    create_capsule(source, notebook, archive, datasets=[("train", data)])
    assert verify_capsule(archive, datasets=[("train", data)])["datasets_verified"] == 1
    assert main(["verify-capsule", str(archive), "--dataset", f"train={data}", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["datasets_verified"] == 1
    with pytest.raises(LispynError, match="All declared"):
        verify_capsule(archive, datasets=[])
    with pytest.raises(LispynError, match="Unknown or duplicate"):
        verify_capsule(archive, datasets=[("test", data)])
    data.write_bytes(b"c,d")
    with pytest.raises(LispynError, match="Dataset integrity mismatch"):
        verify_capsule(archive, datasets=[("train", data)])

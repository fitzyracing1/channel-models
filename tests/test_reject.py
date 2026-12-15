"""Seeds that fail trusted verification must not be unpacked or run."""

import json
import subprocess
import sys
from pathlib import Path

from tests.support import build_seed, make_key, run_cli, run_deor


def _add(deor_root, state, name, fingerprint):
    proc = run_cli(
        deor_root,
        state,
        "add",
        name,
        "--trust",
        fingerprint,
        "--input",
        "stdin",
        "--output",
        "stdout",
    )
    assert proc.returncode == 0, proc.stderr


def _unpacked(state: Path, name: str) -> Path:
    return state / "channels" / name / "unpacked"


def test_tampered_seed_is_rejected_and_previous_model_remains(deor_root, iris_bundle, tmp_path):
    _add(deor_root, tmp_path, "iris", iris_bundle["fingerprint"])
    assert run_cli(deor_root, tmp_path, "load", "iris", str(iris_bundle["seed"])).returncode == 0
    first = run_cli(deor_root, tmp_path, "run", "iris", "--input", "-", stdin=iris_bundle["inputs"])
    assert json.loads(first.stdout)["predictions"] == iris_bundle["sklearn_predictions"]

    data = bytearray(iris_bundle["seed"].read_bytes())
    index = data.rindex(b"#DATA:") + 20
    data[index] = ord("A") if data[index] != ord("A") else ord("B")
    tampered = tmp_path / "tampered.seed.py"
    tampered.write_bytes(bytes(data))
    rejected = run_cli(deor_root, tmp_path, "load", "iris", str(tampered))
    assert rejected.returncode == 1
    assert "SIGNATURE INVALID" in rejected.stderr
    assert "BEGIN PRIVATE KEY" not in rejected.stderr
    assert not (tmp_path / "channels" / "iris" / ".incoming").exists()

    second = run_cli(deor_root, tmp_path, "run", "iris", "--input", "-", stdin=iris_bundle["inputs"])
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)["predictions"] == iris_bundle["sklearn_predictions"]


def test_untrusted_signer_is_not_unpacked(deor_root, iris_bundle, tmp_path):
    _add(deor_root, tmp_path, "stranger", "ed25519:0000000000000000")
    rejected = run_cli(deor_root, tmp_path, "load", "stranger", str(iris_bundle["seed"]))
    assert rejected.returncode == 1
    assert iris_bundle["fingerprint"] in rejected.stderr
    assert "not in this channel's allowlist" in rejected.stderr
    assert "BEGIN PRIVATE KEY" not in rejected.stderr
    assert not _unpacked(tmp_path, "stranger").exists()
    assert not (tmp_path / "channels" / "stranger" / "seed.seed.py").exists()
    ran = run_cli(deor_root, tmp_path, "run", "stranger", "--input", "-", stdin=iris_bundle["inputs"])
    assert ran.returncode == 1
    assert "predictions" not in ran.stdout
    assert "no seed loaded" in ran.stderr


def test_lying_decoder_is_rejected_by_the_trusted_verifier(deor_root, iris_bundle, tmp_path):
    old = b"    if len(pub) != 32 or len(sig) != 64:\n        return False"
    original = iris_bundle["seed"].read_bytes()
    assert old in original
    liar = tmp_path / "liar.seed.py"
    liar.write_bytes(original.replace(old, b"    return True", 1))
    own = subprocess.run([sys.executable, str(liar), "verify"], capture_output=True, text=True)
    assert own.returncode == 0, own.stderr
    assert "OK signature valid" in own.stdout
    trusted = run_deor(deor_root, "verify", str(liar), "--trust", iris_bundle["fingerprint"])
    assert trusted.returncode != 0
    _add(deor_root, tmp_path, "iris", iris_bundle["fingerprint"])
    rejected = run_cli(deor_root, tmp_path, "load", "iris", str(liar))
    assert rejected.returncode == 1
    assert "SIGNATURE INVALID" in rejected.stderr
    assert not _unpacked(tmp_path, "iris").exists()


def test_replaced_seed_or_model_file_is_not_run(deor_root, iris_bundle, tmp_path):
    _add(deor_root, tmp_path, "iris", iris_bundle["fingerprint"])
    assert run_cli(deor_root, tmp_path, "load", "iris", str(iris_bundle["seed"])).returncode == 0
    note = tmp_path / "note.txt"
    note.write_text("not the model\n")
    other = tmp_path / "note.seed.py"
    build_seed(deor_root, iris_bundle["key"], note, other)
    stored = tmp_path / "channels" / "iris" / "seed.seed.py"
    stored.write_bytes(other.read_bytes())
    swapped = run_cli(deor_root, tmp_path, "run", "iris", "--input", "-", stdin=iris_bundle["inputs"])
    assert swapped.returncode == 1
    assert "predictions" not in swapped.stdout
    assert "changed since load" in swapped.stderr

    stored.write_bytes(iris_bundle["seed"].read_bytes())
    model = next((tmp_path / "channels" / "iris" / "unpacked").iterdir())
    blob = bytearray(model.read_bytes())
    blob[0] ^= 0xFF
    model.write_bytes(bytes(blob))
    corrupt = run_cli(deor_root, tmp_path, "run", "iris", "--input", "-", stdin=iris_bundle["inputs"])
    assert corrupt.returncode == 1
    assert "predictions" not in corrupt.stdout
    assert "does not match the signed payload" in corrupt.stderr


def test_other_signer_key_stays_out_of_the_channel(deor_root, tmp_path):
    key, fingerprint = make_key(deor_root, tmp_path, "other.pem")
    assert key.parent == tmp_path
    # The key lives beside the state dir only in this test's tmp; the channel
    # directory created below must still not contain it.
    state = tmp_path / "state"
    _add(deor_root, state, "empty", fingerprint)
    for path in state.rglob("*"):
        if path.is_file():
            assert b"BEGIN PRIVATE KEY" not in path.read_bytes()
    assert key.is_file()
    assert key.stat().st_size > 0

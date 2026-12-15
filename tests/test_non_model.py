"""A signed payload that is not an ONNX model is unpacked and not executed."""

import json

from tests.support import build_seed, make_key, run_cli


def test_text_payload_is_reported_and_not_run(deor_root, tmp_path):
    key, fingerprint = make_key(deor_root, tmp_path)
    note = tmp_path / "hello.txt"
    note.write_text("this is not a model\n")
    seed = tmp_path / "hello.seed.py"
    build_seed(deor_root, key, note, seed)
    added = run_cli(
        deor_root,
        tmp_path / "state",
        "add",
        "notes",
        "--trust",
        fingerprint,
        "--input",
        "stdin",
        "--output",
        "stdout",
    )
    assert added.returncode == 0, added.stderr
    loaded = run_cli(deor_root, tmp_path / "state", "load", "notes", str(seed))
    assert loaded.returncode == 0, loaded.stderr
    assert "did not execute" in loaded.stdout
    assert "BEGIN PRIVATE KEY" not in loaded.stdout
    unpacked = tmp_path / "state" / "channels" / "notes" / "unpacked" / "hello.txt"
    assert unpacked.read_text() == "this is not a model\n"
    ran = run_cli(
        deor_root,
        tmp_path / "state",
        "run",
        "notes",
        "--input",
        "-",
        stdin='{"inputs":[[0,0,0,0]]}',
    )
    assert ran.returncode == 2
    assert "did not execute" in ran.stderr
    document = json.loads(ran.stdout)
    assert document["ran"] is False
    assert "predictions" not in document
    assert "not a runnable ONNX model" in document["message"]
    assert document["provenance"]["model_sha256"] is None
    assert document["provenance"]["model_format"] is None
    assert document["provenance"]["signer_fingerprint"] == fingerprint
    assert document["provenance"]["payload_name"] == "hello.txt"
    assert document["provenance"]["payload_sha256"]
    listed = run_cli(deor_root, tmp_path / "state", "list")
    assert "not a model (hello.txt)" in listed.stdout

"""End-to-end checks against a real signed ONNX model and real deor seeds."""

import hashlib
import json
import stat
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from tests.support import cli_env, run_cli

FORBIDDEN = b"BEGIN PRIVATE KEY"


def _register(deor_root, state, name, fingerprint, *, extra_trust=()):
    trust_args = []
    for item in (*extra_trust, fingerprint):
        trust_args.extend(["--trust", item])
    proc = run_cli(
        deor_root,
        state,
        "add",
        name,
        *trust_args,
        "--input",
        "file",
        "--input-path",
        "unused.json",
        "--output",
        "stdout",
    )
    assert proc.returncode == 0, proc.stderr
    return proc


def _no_secret(proc) -> None:
    assert "BEGIN PRIVATE KEY" not in proc.stdout
    assert "BEGIN PRIVATE KEY" not in proc.stderr


def _state_has_no_key(state: Path) -> None:
    for path in state.rglob("*"):
        if path.is_file():
            assert FORBIDDEN not in path.read_bytes()


def test_holdout_matches_sklearn_and_records_provenance(deor_root, iris_bundle, tmp_path):
    summary = iris_bundle["summary"]
    assert summary["n_holdout"] >= 30
    assert summary["holdout_accuracy"] > 0.9
    assert summary["dataset"] == "sklearn.datasets.load_iris"
    _register(deor_root, tmp_path, "iris", iris_bundle["fingerprint"])
    loaded = run_cli(deor_root, tmp_path, "load", "iris", str(iris_bundle["seed"]))
    assert loaded.returncode == 0, loaded.stderr
    _no_secret(loaded)
    assert iris_bundle["fingerprint"] in loaded.stdout
    assert "model onnx sha256" in loaded.stdout

    ran = run_cli(
        deor_root,
        tmp_path,
        "run",
        "iris",
        "--input",
        str(iris_bundle["model"].parent / "holdout_inputs.json"),
    )
    assert ran.returncode == 0, ran.stderr
    _no_secret(ran)
    document = json.loads(ran.stdout)
    assert document["ran"] is True
    assert document["channel"] == "iris"
    assert document["predictions"] == iris_bundle["sklearn_predictions"]
    assert set(document["predictions"]) == {0, 1, 2}
    provenance = document["provenance"]
    assert provenance["signer_fingerprint"] == iris_bundle["fingerprint"]
    assert provenance["verifier"] == f"python3 -m deor verify --trust {iris_bundle['fingerprint']}"
    assert provenance["model_format"] == "onnx"
    assert provenance["payload_name"] == "iris_logreg.onnx"
    assert provenance["model_sha256"] == provenance["payload_sha256"]
    assert provenance["model_sha256"] == hashlib.sha256(iris_bundle["model"].read_bytes()).hexdigest()
    assert provenance["seed_sha256"] == hashlib.sha256(iris_bundle["seed"].read_bytes()).hexdigest()
    raw = (iris_bundle["model"].parent / "holdout_inputs.json").read_bytes()
    assert provenance["input_sha256"] == hashlib.sha256(raw).hexdigest()
    _state_has_no_key(tmp_path)
    assert not (tmp_path / "channels" / "iris").joinpath("signer.pem").exists()


def test_stdin_file_output_and_list(deor_root, iris_bundle, tmp_path):
    _register(deor_root, tmp_path, "iris", iris_bundle["fingerprint"])
    assert run_cli(deor_root, tmp_path, "load", "iris", str(iris_bundle["seed"])).returncode == 0
    out = tmp_path / "out.json"
    ran = run_cli(
        deor_root,
        tmp_path,
        "run",
        "iris",
        "--input",
        "-",
        "--output",
        str(out),
        stdin=iris_bundle["inputs"],
    )
    assert ran.returncode == 0, ran.stderr
    assert "predictions" not in ran.stdout
    document = json.loads(out.read_text())
    assert document["predictions"] == iris_bundle["sklearn_predictions"]
    listed = run_cli(deor_root, tmp_path, "list")
    assert listed.returncode == 0
    assert "iris" in listed.stdout
    assert "onnx iris_logreg.onnx" in listed.stdout
    as_json = run_cli(deor_root, tmp_path, "list", "--json")
    records = json.loads(as_json.stdout)
    assert records[0]["trust"] == [iris_bundle["fingerprint"]]
    assert records[0]["loaded"]["runnable"] is True


def test_http_predicts(deor_root, iris_bundle, tmp_path):
    _register(deor_root, tmp_path, "iris", iris_bundle["fingerprint"])
    assert run_cli(deor_root, tmp_path, "load", "iris", str(iris_bundle["seed"])).returncode == 0
    err = tmp_path / "serve.err"
    err_handle = err.open("w")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "channel_models",
            "--state",
            str(tmp_path),
            "--deor-root",
            str(deor_root),
            "serve",
            "iris",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
        ],
        env=cli_env(deor_root),
        stdout=subprocess.PIPE,
        stderr=err_handle,
        text=True,
    )
    try:
        line = proc.stdout.readline()
        assert line.startswith("listening http://127.0.0.1:"), line
        url = line.strip().split()[-1]
        health = json.loads(urllib.request.urlopen(url + "/health", timeout=10).read())
        assert health["runnable"] is True
        assert health["signer_fingerprint"] == iris_bundle["fingerprint"]
        request = urllib.request.Request(
            url + "/predict",
            data=iris_bundle["inputs"].encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read())
            assert response.status == 200
        assert body["predictions"] == iris_bundle["sklearn_predictions"]
        assert body["provenance"]["model_sha256"] == hashlib.sha256(iris_bundle["model"].read_bytes()).hexdigest()
        bad = urllib.request.Request(
            url + "/predict",
            data=b'{"inputs":[[1,2,3]]}',
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with pytest_http_error(bad) as error:
            assert error.code == 400
            payload = json.loads(error.read())
        assert "predictions" not in payload
        assert payload["ran"] is False
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        err_handle.close()
    log = err.read_text()
    assert "BEGIN PRIVATE KEY" not in log


def test_bad_fingerprint_and_feature_count(deor_root, iris_bundle, tmp_path):
    bad = run_cli(
        deor_root,
        tmp_path,
        "add",
        "iris",
        "--trust",
        "not-a-fingerprint",
        "--input",
        "stdin",
        "--output",
        "stdout",
    )
    assert bad.returncode == 1
    assert "ed25519:" in bad.stderr
    _register(deor_root, tmp_path, "iris", iris_bundle["fingerprint"])
    assert run_cli(deor_root, tmp_path, "load", "iris", str(iris_bundle["seed"])).returncode == 0
    ran = run_cli(deor_root, tmp_path, "run", "iris", "--input", "-", stdin='{"inputs":[[1,2,3]]}')
    assert ran.returncode == 1
    assert "predictions" not in ran.stdout
    assert "4 features" in ran.stderr


def test_second_allowlist_entry_is_accepted(deor_root, iris_bundle, tmp_path):
    proc = run_cli(
        deor_root,
        tmp_path,
        "add",
        "iris",
        "--trust",
        "ed25519:0000000000000000",
        "--trust",
        iris_bundle["fingerprint"],
        "--input",
        "stdin",
        "--output",
        "stdout",
    )
    assert proc.returncode == 0, proc.stderr
    loaded = run_cli(deor_root, tmp_path, "load", "iris", str(iris_bundle["seed"]))
    assert loaded.returncode == 0, loaded.stderr
    ran = run_cli(deor_root, tmp_path, "run", "iris", "--input", "-", stdin=iris_bundle["inputs"])
    assert json.loads(ran.stdout)["predictions"] == iris_bundle["sklearn_predictions"]


def test_key_file_is_not_copied_into_channel_state(deor_root, iris_bundle, tmp_path):
    mode = stat.S_IMODE(iris_bundle["key"].stat().st_mode)
    assert mode == 0o600
    _register(deor_root, tmp_path, "iris", iris_bundle["fingerprint"])
    loaded = run_cli(deor_root, tmp_path, "load", "iris", str(iris_bundle["seed"]))
    ran = run_cli(deor_root, tmp_path, "run", "iris", "--input", "-", stdin=iris_bundle["inputs"])
    assert loaded.returncode == 0 and ran.returncode == 0
    _no_secret(loaded)
    _no_secret(ran)
    _state_has_no_key(tmp_path)
    assert iris_bundle["key"].is_file()
    assert not str(iris_bundle["key"]).startswith(str(tmp_path))


class pytest_http_error:
    """Read an HTTP error body without hiding a non-HTTP failure."""

    def __init__(self, request):
        self.request = request
        self.error = None

    def __enter__(self):
        try:
            urllib.request.urlopen(self.request, timeout=30)
        except urllib.error.HTTPError as exc:
            self.error = exc
            return exc
        raise AssertionError("HTTP request succeeded; expected an error status")

    def __exit__(self, exc_type, exc, tb):
        if self.error is not None:
            self.error.close()
        return False

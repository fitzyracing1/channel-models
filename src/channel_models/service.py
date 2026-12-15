"""Load a signed seed into a channel and run the unpacked model."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from channel_models.deor_tool import (
    payload_filename,
    seed_info,
    seed_unpack,
    sha256_bytes,
    sha256_file,
    signed_meta,
    verify_allowlist,
)
from channel_models.errors import ChannelError
from channel_models.jsonio import dumps
from channel_models.onnx_model import OnnxModel, inspect_onnx, parse_rows
from channel_models.store import channel_dir, read_channel, require_loaded, write_channel


def load_seed(state: Path, name: str, seed_path: Path, deor_root: Path | None) -> dict:
    """Verify with deor, unpack into this channel's directory, and record what the payload is.

    A failed load leaves any previously loaded seed in place.
    """
    record = read_channel(state, name)
    source = seed_path.expanduser().resolve()
    if not source.is_file():
        raise ChannelError(f"seed file not found: {source}")
    directory = channel_dir(state, name)
    staging = directory / ".incoming"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(mode=0o700)
    os.chmod(staging, 0o700)
    try:
        loaded = _stage_seed(staging, source, record["trust"], deor_root)
        _publish(directory, staging)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    record["loaded"] = loaded
    write_channel(state, record)
    return loaded


def run_channel(state: Path, name: str, raw_input: bytes, deor_root: Path | None) -> dict:
    """Re-verify the stored seed, check the unpacked bytes, and run the model if it is ONNX."""
    record = read_channel(state, name)
    loaded = require_loaded(record)
    directory = channel_dir(state, name)
    seed_file = directory / "seed.seed.py"
    seed_bytes = seed_file.read_bytes()
    seed_hash = sha256_bytes(seed_bytes)
    if seed_hash != loaded["seed_sha256"]:
        raise ChannelError("stored seed bytes changed since load; load the seed again")
    signer = verify_allowlist(seed_file, list(record["trust"]), deor_root)
    if signer != loaded["signer_fingerprint"]:
        raise ChannelError(
            f"trusted verifier reports signer {signer}, but this channel loaded {loaded['signer_fingerprint']}"
        )
    meta = signed_meta(seed_bytes)
    filename = payload_filename(str(loaded["payload_name"]))
    unpacked = directory / "unpacked" / filename
    if not unpacked.is_file() or unpacked.parent.resolve() != (directory / "unpacked").resolve():
        raise ChannelError("unpacked payload is missing; load the seed again")
    blob = unpacked.read_bytes()
    blob_hash = sha256_bytes(blob)
    if blob_hash != meta["sha256"] or len(blob) != meta["size"] or blob_hash != loaded["payload_sha256"]:
        raise ChannelError("unpacked file does not match the signed payload; load the seed again")
    provenance = _provenance(loaded, seed_hash, signer, sha256_bytes(raw_input))
    if not loaded["runnable"]:
        return {
            "channel": name,
            "message": loaded["message"],
            "provenance": provenance,
            "ran": False,
        }
    rows = parse_rows(raw_input)
    predictions = OnnxModel(unpacked).predict(rows)
    return {
        "channel": name,
        "predictions": predictions,
        "provenance": provenance,
        "ran": True,
    }


def result_text(document: dict) -> str:
    return dumps(document)


def _stage_seed(staging: Path, source: Path, allowlist: list[str], deor_root: Path | None) -> dict:
    staged_seed = staging / "seed.seed.py"
    shutil.copyfile(source, staged_seed)
    os.chmod(staged_seed, 0o644)
    seed_bytes = staged_seed.read_bytes()
    signer = verify_allowlist(staged_seed, allowlist, deor_root)
    meta = signed_meta(seed_bytes)
    filename = payload_filename(str(meta["name"]))
    info = seed_info(staged_seed)
    if info["signer"] != signer:
        raise ChannelError(
            f"seed info reports signer {info['signer']}, but the trusted verifier reports {signer}"
        )
    try:
        info_size = int(info["size"])
    except ValueError as exc:
        raise ChannelError("seed info size is not an integer") from exc
    if info["sha256"] != meta["sha256"] or info["name"] != meta["name"] or info_size != meta["size"]:
        raise ChannelError("seed info does not match the signed #META line; refusing to unpack")
    unpacked_dir = staging / "unpacked"
    unpacked_dir.mkdir(mode=0o700)
    dest = unpacked_dir / filename
    seed_unpack(staged_seed, dest)
    blob = dest.read_bytes()
    blob_hash = sha256_bytes(blob)
    if blob_hash != meta["sha256"] or len(blob) != meta["size"]:
        raise ChannelError(
            "unpacked bytes do not match the signed payload hash; the payload was not kept"
        )
    if sha256_file(dest) != blob_hash:
        raise ChannelError("unpacked file hash changed while it was being checked")
    inspection = inspect_onnx(dest)
    runnable = bool(inspection["runnable"])
    return {
        "message": inspection["message"],
        "model_features": inspection["n_features"],
        "model_format": inspection["model_format"],
        "model_input": inspection["input_name"],
        "model_sha256": blob_hash if runnable else None,
        "payload_kind": inspection["kind"],
        "payload_name": filename,
        "payload_sha256": blob_hash,
        "payload_size": len(blob),
        "runnable": runnable,
        "seed_sha256": sha256_bytes(seed_bytes),
        "signer_fingerprint": signer,
        "verifier": f"python3 -m deor verify --trust {signer}",
    }


def _publish(directory: Path, staging: Path) -> None:
    """Move a staged seed and payload into place only after every check has passed."""
    final_seed = directory / "seed.seed.py"
    final_unpacked = directory / "unpacked"
    previous_seed = directory / "seed.seed.py.previous"
    previous_unpacked = directory / "unpacked.previous"
    for leftover in (previous_seed, previous_unpacked):
        if leftover.is_dir():
            shutil.rmtree(leftover)
        elif leftover.exists():
            leftover.unlink()
    if final_seed.exists():
        final_seed.rename(previous_seed)
    if final_unpacked.exists():
        final_unpacked.rename(previous_unpacked)
    try:
        (staging / "seed.seed.py").rename(final_seed)
        (staging / "unpacked").rename(final_unpacked)
    except Exception:
        if previous_seed.exists() and not final_seed.exists():
            previous_seed.rename(final_seed)
        if previous_unpacked.exists() and not final_unpacked.exists():
            previous_unpacked.rename(final_unpacked)
        raise
    if previous_seed.exists():
        previous_seed.unlink()
    if previous_unpacked.exists():
        shutil.rmtree(previous_unpacked)
    shutil.rmtree(staging, ignore_errors=True)
    os.chmod(final_unpacked, 0o700)


def _provenance(loaded: dict, seed_hash: str, signer: str, input_hash: str) -> dict:
    return {
        "input_sha256": input_hash,
        "model_format": loaded["model_format"],
        "model_sha256": loaded["model_sha256"],
        "payload_name": loaded["payload_name"],
        "payload_sha256": loaded["payload_sha256"],
        "seed_sha256": seed_hash,
        "signer_fingerprint": signer,
        "verifier": loaded["verifier"],
    }

"""Call the trusted deor verifier. Never verify by running the seed's own decoder.

`python3 -m deor verify` (from a deor checkout, PYTHONPATH=src) is the only
signature check. The seed is asked to `info` and `unpack` only after that
check has succeeded, and the unpacked bytes must match the sha256 stored in
the signed #META line.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from channel_models.errors import ChannelError, VerifyError

FINGERPRINT_RE = re.compile(r"^ed25519:[0-9a-f]{16}$")
_SIGNER_RE = re.compile(r"signer (ed25519:[0-9a-f]{16})")
_INFO_KEYS = ("name", "size", "sha256", "signer")


def check_fingerprint(value: str) -> str:
    if not FINGERPRINT_RE.fullmatch(value):
        raise ChannelError(f"trust entry {value!r} is not ed25519:<16 lowercase hex>")
    return value


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_deor_root(explicit: str | None) -> Path | None:
    """Return a deor checkout, or None to use an already-installed `deor` module."""
    if not explicit:
        return None
    root = Path(explicit).expanduser().resolve()
    builder = root / "src" / "deor" / "builder.py"
    if not builder.is_file():
        raise ChannelError(
            f"{root} is not a deor checkout (missing src/deor/builder.py). "
            "Clone https://github.com/fitzyracing1/deor and pass --deor-root or DEOR_ROOT."
        )
    return root


def _env(deor_root: Path | None) -> dict[str, str]:
    env = os.environ.copy()
    if deor_root is None:
        return env
    src = str(deor_root / "src")
    previous = env.get("PYTHONPATH")
    env["PYTHONPATH"] = src if not previous else src + os.pathsep + previous
    return env


def _run(argv: list[str], *, cwd: Path | None, env: dict[str, str], timeout: float) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            argv,
            cwd=str(cwd) if cwd else None,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ChannelError(f"timed out after {timeout:.0f}s: {' '.join(argv[:4])}") from exc


def verify_with_trust(seed: Path, fingerprint: str, deor_root: Path | None, *, timeout: float = 60) -> str:
    """Run `python3 -m deor verify SEED --trust FINGERPRINT`. Return the signer."""
    check_fingerprint(fingerprint)
    proc = _run(
        [sys.executable, "-m", "deor", "verify", str(seed), "--trust", fingerprint],
        cwd=deor_root,
        env=_env(deor_root),
        timeout=timeout,
    )
    if proc.returncode != 0:
        detail = _first_line(proc.stderr) or _first_line(proc.stdout) or f"exit {proc.returncode}"
        if "No module named deor" in proc.stderr:
            detail = (
                "python3 -m deor is not available. Set --deor-root (or DEOR_ROOT) to a "
                "checkout of fitzyracing1/deor and install cryptography."
            )
        raise VerifyError(_clean(detail))
    signer = _signer(proc.stdout)
    if signer != fingerprint:
        raise VerifyError(
            f"trusted verifier reported signer {signer}, which is not the requested pin {fingerprint}"
        )
    return signer


def verify_allowlist(seed: Path, allowlist: list[str], deor_root: Path | None) -> str:
    """Accept the seed only when deor's verifier accepts one allowlisted fingerprint.

    An empty allowlist rejects every seed. A bad signature is reported as a
    verifier failure. A valid signature from someone else is reported as an
    allowlist miss, using one unpinned `deor verify` to name that signer.
    """
    if not allowlist:
        raise VerifyError("channel allowlist is empty; refusing to verify without a trusted signer")
    pins = [check_fingerprint(item) for item in allowlist]
    failures: list[str] = []
    for fingerprint in pins:
        try:
            return verify_with_trust(seed, fingerprint, deor_root)
        except VerifyError as exc:
            failures.append(str(exc))
    unpinned = _run(
        [sys.executable, "-m", "deor", "verify", str(seed)],
        cwd=deor_root,
        env=_env(deor_root),
        timeout=60,
    )
    if unpinned.returncode != 0:
        detail = _first_line(unpinned.stderr) or _first_line(unpinned.stdout) or failures[-1]
        raise VerifyError(f"trusted verifier rejected the seed: {_clean(detail)}")
    signer = _signer(unpinned.stdout)
    raise VerifyError(f"signer {signer} is not in this channel's allowlist")


def seed_info(seed: Path, *, timeout: float = 60) -> dict[str, str]:
    """Run the seed's `info` command. Call this only after trusted verification."""
    proc = _run([sys.executable, str(seed), "info"], cwd=seed.parent, env=os.environ.copy(), timeout=timeout)
    if proc.returncode != 0:
        detail = _first_line(proc.stderr) or _first_line(proc.stdout) or f"exit {proc.returncode}"
        raise ChannelError(f"seed info failed after trusted verification: {detail}")
    fields: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        key, sep, value = line.partition(" ")
        if sep:
            fields[key] = value
    missing = [key for key in _INFO_KEYS if key not in fields]
    if missing:
        raise ChannelError(f"seed info output is missing {', '.join(missing)}")
    return fields


def seed_unpack(seed: Path, dest: Path, *, timeout: float = 120) -> None:
    """Run the seed's `unpack` command into a new file. Call this only after trusted verification."""
    if dest.exists():
        raise ChannelError(f"refusing to unpack over existing file {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = _run(
        [sys.executable, str(seed), "unpack", str(dest)],
        cwd=seed.parent,
        env=os.environ.copy(),
        timeout=timeout,
    )
    if proc.returncode != 0 or not dest.is_file():
        if dest.exists():
            dest.unlink()
        detail = _first_line(proc.stderr) or _first_line(proc.stdout) or f"exit {proc.returncode}"
        raise ChannelError(f"seed unpack failed: {detail}")


def signed_meta(seed_bytes: bytes) -> dict[str, object]:
    """Read the #META object from seed bytes that deor verify has already accepted.

    This does not check the signature. It reads the metadata line that sits
    inside the byte range the trusted verifier signed.
    """
    if not seed_bytes.endswith(b"\n"):
        raise ChannelError("seed is missing its trailing newline")
    newline = seed_bytes.rfind(b"\n", 0, len(seed_bytes) - 1)
    message = seed_bytes[: newline + 1] if newline >= 0 else seed_bytes
    marker = message.rfind(b"\n#META:")
    if marker >= 0:
        line = message[marker + 1 :].split(b"\n", 1)[0]
    elif message.startswith(b"#META:"):
        line = message.split(b"\n", 1)[0]
    else:
        raise ChannelError("signed seed has no #META line")
    try:
        meta = json.loads(line[len(b"#META:") :].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ChannelError("signed #META line is not JSON") from exc
    if not isinstance(meta, dict):
        raise ChannelError("signed #META line is not an object")
    for key in ("name", "sha256", "size"):
        if key not in meta:
            raise ChannelError(f"signed #META line has no {key}")
    if not isinstance(meta["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", meta["sha256"]):
        raise ChannelError("signed #META sha256 is not 64 hex characters")
    if not isinstance(meta["size"], int) or meta["size"] < 0:
        raise ChannelError("signed #META size is not a non-negative integer")
    if not isinstance(meta["name"], str):
        raise ChannelError("signed #META name is not a string")
    return meta


def payload_filename(name: str) -> str:
    if (
        not name
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or name != Path(name).name
    ):
        raise ChannelError(f"payload name {name!r} is not a single file name")
    return name


def _signer(stdout: str) -> str:
    match = _SIGNER_RE.search(stdout)
    if not match:
        raise VerifyError("trusted verifier succeeded but did not report a signer fingerprint")
    return match.group(1)


def _clean(detail: str) -> str:
    prefix = "error: "
    return detail[len(prefix) :] if detail.startswith(prefix) else detail


def _first_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""

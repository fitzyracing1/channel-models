import os
import stat
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def deor_env(deor_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    src = str(deor_root / "src")
    previous = env.get("PYTHONPATH")
    env["PYTHONPATH"] = src if not previous else src + os.pathsep + previous
    return env


def cli_env(deor_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    src = str(REPO / "src")
    previous = env.get("PYTHONPATH")
    env["PYTHONPATH"] = src if not previous else src + os.pathsep + previous
    env["DEOR_ROOT"] = str(deor_root)
    return env


def run_deor(deor_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "deor", *args],
        cwd=deor_root,
        env=deor_env(deor_root),
        capture_output=True,
        text=True,
        check=False,
    )


def run_cli(
    deor_root: Path,
    state: Path,
    *args: str,
    stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "channel_models",
            "--state",
            str(state),
            "--deor-root",
            str(deor_root),
            *args,
        ],
        env=cli_env(deor_root),
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )


def make_key(deor_root: Path, directory: Path, name: str = "signer.pem") -> tuple[Path, str]:
    path = directory / name
    proc = run_deor(deor_root, "keygen", str(path))
    assert proc.returncode == 0, proc.stderr
    fingerprint = proc.stdout.strip()
    assert fingerprint.startswith("ed25519:")
    assert "BEGIN PRIVATE KEY" not in proc.stdout
    assert "BEGIN PRIVATE KEY" not in proc.stderr
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    return path, fingerprint


def build_seed(deor_root: Path, key: Path, payload: Path, dest: Path) -> None:
    proc = run_deor(deor_root, "build", str(payload), "--key", str(key), "-o", str(dest))
    assert proc.returncode == 0, proc.stderr
    assert "BEGIN PRIVATE KEY" not in proc.stdout
    assert "BEGIN PRIVATE KEY" not in proc.stderr
    assert dest.is_file()

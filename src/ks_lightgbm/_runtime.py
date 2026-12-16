"""The managed source environment: the pinned KineticSystems checkout, patched, synced and built.

The source's Rust trial executor is not part of its Python distribution: it is a cargo crate inside the
repository, located relative to the source checkout and loading ``lib_lightgbm.so`` through ``dlopen``.
This module therefore builds the pinned revision once per machine (or shared cache directory):

1. fetch ``SOURCE_REVISION`` from ``SOURCE_REPOSITORY`` and verify the checked-out commit;
2. apply ``_static_codes.patch`` (MEDS static codes, see IMPLEMENTATION_REPORT.md);
3. ``uv sync --frozen`` the source's own committed ``uv.lock`` (its pinned Python 3.12.13 and LightGBM);
4. ``cargo build --release --locked`` the featurizer against its committed ``Cargo.lock``.

``ready.json`` is written last and records the identity every artifact carries. The cache root is
``$KS_LIGHTGBM_RUNTIME_DIR`` or ``~/.cache/ks_lightgbm``; prebuild it on shared storage for offline nodes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

SOURCE_REPOSITORY = "https://github.com/KineticSystems/lightgbm-ehr-baseline"
SOURCE_REVISION = "707acf1b471ec31362e257f959ba6616cc8b08cc"
_PATCH = Path(__file__).with_name("_static_codes.patch")
_DRIVER = Path(__file__).with_name("_driver.py")
_PROJECT = "lightgbm_code"
_BINARY = Path(_PROJECT, "rust_featurizer", "target", "release", "meds-featurizer")
_LOCKS = (Path(_PROJECT, "uv.lock"), Path(_PROJECT, "rust_featurizer", "Cargo.lock"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def _run(
    command: list[str], *, cwd: Path | None = None, env: dict | None = None
) -> str:
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"managed source build step failed ({Path(command[0]).name} exited {completed.returncode}):\n"
            f"{completed.stderr.strip()[-4000:]}"
        )
    return completed.stdout


def _tool(name: str, fallback: Path | None = None) -> str:
    found = os.environ.get(name.upper()) or shutil.which(name)
    if not found and fallback is not None and fallback.is_file():
        found = str(fallback)
    if not found:
        raise RuntimeError(
            f"{name} is required to build the pinned KineticSystems source; install it "
            "(for cargo: https://rustup.rs) or prebuild $KS_LIGHTGBM_RUNTIME_DIR on a machine that has it"
        )
    return found


def _uv() -> str:
    from uv import find_uv_bin

    return find_uv_bin()


@dataclass(frozen=True)
class _SourceRuntime:
    """One built, verified copy of the pinned source; ``identity`` is recorded in every artifact."""

    root: Path

    @classmethod
    def locate(cls) -> _SourceRuntime:
        base = Path(
            os.environ.get("KS_LIGHTGBM_RUNTIME_DIR")
            or Path.home() / ".cache" / "ks_lightgbm"
        )
        name = f"{SOURCE_REVISION[:12]}-{_sha256(_PATCH)[:12]}"
        return cls(base.expanduser().resolve() / name)

    @property
    def python(self) -> Path:
        return self.root / _PROJECT / ".venv" / "bin" / "python"

    @property
    def _ready(self) -> Path:
        return self.root / "ready.json"

    def ensure(self) -> dict:
        """Return the recorded identity, building the runtime first if it is absent or incomplete."""
        if sys.platform == "win32":
            raise RuntimeError(
                "the pinned Rust executor loads LightGBM with dlopen and runs on Linux/macOS only"
            )
        import fcntl  # POSIX only, like the executor itself

        self.root.parent.mkdir(parents=True, exist_ok=True)
        with open(self.root.parent / f"{self.root.name}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not self._ready.is_file():
                self._build()
        identity = json.loads(self._ready.read_text())
        if _sha256(self.root / _BINARY) != identity["binary_sha256"]:
            raise RuntimeError(
                f"managed featurizer binary differs from its recorded build: {self.root}"
            )
        return identity

    def _build(self) -> None:
        if self.root.exists():
            logger.info("Removing incomplete managed source runtime at %s", self.root)
            shutil.rmtree(self.root)
        git = _tool("git")
        cargo = _tool("cargo", Path.home() / ".cargo" / "bin" / "cargo")
        logger.info(
            "Building managed source runtime %s at %s", SOURCE_REVISION, self.root
        )
        self.root.mkdir(parents=True)
        _run([git, "init", "--quiet"], cwd=self.root)
        _run(
            [
                git,
                "fetch",
                "--quiet",
                "--depth",
                "1",
                SOURCE_REPOSITORY,
                SOURCE_REVISION,
            ],
            cwd=self.root,
        )
        _run([git, "checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=self.root)
        head = _run([git, "rev-parse", "HEAD"], cwd=self.root).strip()
        if head != SOURCE_REVISION:
            raise RuntimeError(
                f"fetched source revision {head} is not the pinned {SOURCE_REVISION}"
            )
        _run([git, "apply", str(_PATCH)], cwd=self.root)
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")
        }
        logger.info("Syncing the source's locked Python environment")
        _run(
            [
                _uv(),
                "sync",
                "--frozen",
                "--no-dev",
                "--project",
                str(self.root / _PROJECT),
            ],
            env=env,
        )
        logger.info(
            "Building the pinned Rust featurizer (cargo build --release --locked)"
        )
        _run(
            [
                cargo,
                "build",
                "--release",
                "--locked",
                "--manifest-path",
                str(self.root / _PROJECT / "rust_featurizer" / "Cargo.toml"),
            ],
            env=env,
        )
        library = _run(
            [
                str(self.python),
                "-I",
                "-c",
                "import lightgbm, pathlib; print(pathlib.Path(lightgbm.__file__).parent / 'lib' / 'lib_lightgbm.so')",
            ]
        ).strip()
        identity = {
            "source_repository": SOURCE_REPOSITORY,
            "source_revision": SOURCE_REVISION,
            "patch_sha256": _sha256(_PATCH),
            **{
                f"{path.name.replace('.', '_')}_sha256": _sha256(self.root / path)
                for path in _LOCKS
            },
            "binary_sha256": _sha256(self.root / _BINARY),
            "lib_lightgbm_sha256": _sha256(Path(library)),
            "python": _run(
                [
                    str(self.python),
                    "-I",
                    "-c",
                    "import platform; print(platform.python_version())",
                ]
            ).strip(),
            "platform": platform.platform(),
        }
        self._ready.write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")
        logger.info(
            "Managed source runtime ready (binary sha256 %s)",
            identity["binary_sha256"][:16],
        )

    def run(self, mode: str, config: dict, workdir: Path) -> None:
        """Run the source driver in the managed environment, streaming its aggregate progress lines."""
        workdir.mkdir(parents=True, exist_ok=True)
        config_path = workdir / f"{mode}_config.json"
        config_path.write_text(json.dumps(config, indent=1, sort_keys=True))
        stderr_path = workdir / f"{mode}_driver.stderr"
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in ("VIRTUAL_ENV", "PYTHONPATH")
        }
        env["MXGB_EXECUTOR"] = "rust"
        if config.get("featurizer_threads"):
            env["MXGB_FEATURIZER_THREADS"] = str(config["featurizer_threads"])
        with stderr_path.open("w") as stderr:
            process = subprocess.Popen(
                [str(self.python), "-I", str(_DRIVER), mode, str(config_path)],
                cwd=workdir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=stderr,
                text=True,
            )
            for line in process.stdout:
                logger.info("source: %s", line.rstrip())
            returncode = process.wait()
        if returncode != 0:
            # The source's messages can name codes; keep them in a local file instead of the log.
            kept = (
                Path(os.environ.get("TMPDIR", "/tmp"))
                / f"ks_lightgbm_{mode}_{os.getpid()}.stderr"
            )
            shutil.copyfile(stderr_path, kept)
            raise RuntimeError(
                f"source {mode} driver exited {returncode}; its stderr is kept at {kept}"
            )

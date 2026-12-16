"""Run with the installed wheel's Python using -I; no source checkout on sys.path.

This checks packaging, not scientific correctness. Extend for required algorithm resources.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from importlib.resources import files
from pathlib import Path

from ks_lightgbm import KSLightGBM, KSLightGBMConfig
from ks_lightgbm.ks_lightgbm import create_repository


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orchestration", action="store_true")
    args = parser.parse_args()
    assert KSLightGBM.__module__.startswith("ks_lightgbm.")
    assert KSLightGBMConfig.__module__.startswith("ks_lightgbm.")
    repository = create_repository()
    resources = files("ks_lightgbm") / "resources"
    # The managed source runtime is built from these at first use; the wheel bundles no source or binaries.
    package = files("ks_lightgbm")
    assert (package / "_static_codes.patch").is_file()
    assert (package / "_driver.py").is_file()
    from ks_lightgbm._runtime import SOURCE_REVISION, _SourceRuntime

    assert len(SOURCE_REVISION) == 40
    assert _SourceRuntime.locate().root.name.startswith(SOURCE_REVISION[:12])
    assert (resources / "runs" / "run.yaml").is_file()
    for profile in repository.profiles:
        assert (resources / "algorithms" / profile / "model.yaml").is_file()
    executable = Path(sys.executable).parent / (
        "ks-lightgbm" + (".exe" if sys.platform == "win32" else "")
    )
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result = subprocess.run(
            [str(executable), "profiles"],
            cwd=root,
            check=True,
            text=True,
            capture_output=True,
        )
        assert result.stdout.splitlines() == list(repository.profiles)
        for profile in repository.profiles:
            result = subprocess.run(
                [str(executable), "commands", "--profile", profile],
                cwd=root,
                check=True,
                text=True,
                capture_output=True,
            )
            assert result.stdout.splitlines() == list(
                repository.profile_commands(profile)
            )
        if args.orchestration:
            # A preprocessing-only dry run requires no fitted artifacts or task-specific labels.
            # Algorithms with mandatory configuration fields should add representative overrides here.
            (root / "inputs").mkdir()
            (root / "predicates.yaml").write_text("predicates: {}\n", encoding="utf-8")
            result = subprocess.run(
                [
                    str(executable),
                    "run",
                    "--dry-run",
                    f"profile={next(iter(repository.profiles))}",
                    "stages=[preprocess_data]",
                    f"output_dir={root / 'planned'}",
                    f"inputs.meds_dir={root / 'inputs'}",
                    f"inputs.predicates_file={root / 'predicates.yaml'}",
                ],
                cwd=root,
                check=True,
                text=True,
                capture_output=True,
            )
            plan = json.loads(result.stdout)
            assert [stage["name"] for stage in plan["stages"]] == ["preprocess_data"]
            assert not (root / "planned").exists()
    print(
        "Installed imports, commands, packaged resources and requested dry-run checks passed."
    )


if __name__ == "__main__":
    main()

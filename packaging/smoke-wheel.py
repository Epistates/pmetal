"""Exercise an installed wheel outside the checkout with an empty home.

Run with the venv's Python and -I. The optional argument is the extracted
release CLI directory. When provided, the wheel must ship those exact files.
"""

import filecmp
import json
import os
import subprocess
import sys
import sysconfig
import tempfile
import warnings
from importlib.metadata import version
from pathlib import Path


def rpaths_of(binary: Path) -> list[str]:
    load_cmds = subprocess.check_output(["otool", "-l", binary], text=True)
    rpaths: list[str] = []
    lines = load_cmds.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "cmd LC_RPATH":
            for entry in lines[i + 1 : i + 6]:
                stripped = entry.strip()
                if stripped.startswith("path "):
                    rpaths.append(stripped.split("path ", 1)[1].split(" (offset", 1)[0])
                    break
    return rpaths


def check(release: Path | None) -> None:
    import pmetal
    from pmetal import pmetal as native

    package = Path(pmetal.__file__).resolve().parent
    cli = package / "_bin" / "pmetal"
    library = cli.with_name("mlx.metallib")
    shared_mlx = cli.with_name("libpmetal_mlx.dylib")
    if (package / "mlx.metallib").exists():
        raise SystemExit("wheel ships a second Metal library")
    if (package / "libmlx.dylib").exists() or (package / "libpmetal_mlx.dylib").exists():
        raise SystemExit("wheel ships a second MLX dylib outside _bin")
    if not package.is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit(f"imported pmetal outside the test environment: {package}")
    if sysconfig.get_config_var("Py_GIL_DISABLED") and sys._is_gil_enabled():
        raise SystemExit("free-threaded wheel enabled the GIL")
    if not pmetal.UNWINDS_ON_PANIC:
        raise SystemExit("wheel would abort the interpreter on panic")
    if pmetal.find_cli() != cli:
        raise SystemExit(f"did not resolve the bundled CLI at {cli}")
    if native.configure_metallib(package) != str(library):
        raise SystemExit(f"extension failed to select {library}")
    if release is not None:
        for path in (cli, library):
            if not filecmp.cmp(path, release / path.name, shallow=False):
                raise SystemExit(f"{path} differs from the CLI release")
        if (release / "libpmetal_mlx.dylib").is_file():
            if not filecmp.cmp(
                shared_mlx, release / "libpmetal_mlx.dylib", shallow=False
            ):
                raise SystemExit(f"{shared_mlx} differs from the CLI release")
    binaries: list[tuple[Path, str]] = [
        (cli, "@loader_path"),
        (Path(native.__file__), "@loader_path/_bin"),
    ]
    if shared_mlx.is_file():
        binaries.append((shared_mlx, "@loader_path"))
    for binary, expected_rpath in binaries:
        links = subprocess.check_output(["otool", "-L", binary], text=True)
        # otool -L also lists the binary's own LC_ID_DYLIB install name.
        own_ids = subprocess.check_output(
            ["otool", "-D", binary], text=True
        ).splitlines()[1:]
        rpaths = rpaths_of(binary)
        for line in links.splitlines()[1:]:
            dep = line.strip().split(" (", 1)[0]
            if dep in own_ids or dep.startswith(("/usr/lib/", "/System/Library/")):
                continue
            if dep == "@rpath/libpmetal_mlx.dylib":
                if not shared_mlx.is_file():
                    raise SystemExit(
                        f"{binary} requires {dep}, but {shared_mlx} is missing"
                    )
                if expected_rpath not in rpaths:
                    raise SystemExit(
                        f"{binary} requires {dep}, but lacks rpath {expected_rpath} (got {rpaths})"
                    )
                continue
            raise SystemExit(f"{binary} requires a non-system library: {dep}")
    expected = version("pmetal")
    command = [sys.executable, "-I", "-m", "pmetal"]
    cli_version = subprocess.check_output([*command, "--version"], text=True).split()
    if cli_version[:2] != ["pmetal", expected] or pmetal.__version__ != expected:
        raise SystemExit(
            f"version mismatch: {expected}, {pmetal.__version__}, {cli_version}"
        )
    info = json.loads(subprocess.check_output([*command, "info", "--json"]))
    if info["mlx"]["metallib"] != str(library):
        raise SystemExit(f"CLI selected the wrong Metal library: {info['mlx']}")
    if pmetal.system_info()["version"] != expected:
        raise SystemExit("device information missing or inconsistent")
    print(f"Verified installed PMetal {expected} with Python {sys.version.split()[0]}")


if __name__ == "__main__":
    release_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
    with tempfile.TemporaryDirectory() as home:
        os.chdir(home)
        os.environ.clear()
        os.environ.update(HOME=home, PATH="/usr/bin:/bin")
        warnings.filterwarnings("error", message="skipping unusable mlx.metallib.*")
        check(release_dir)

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


def check(release: Path | None) -> None:
    import pmetal
    from pmetal import pmetal as native

    package = Path(pmetal.__file__).resolve().parent
    cli = package / "_bin" / "pmetal"
    library = cli.with_name("mlx.metallib")
    if (package / "mlx.metallib").exists():
        raise SystemExit("wheel ships a second Metal library")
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
    for binary in (cli, Path(native.__file__)):
        links = subprocess.check_output(["otool", "-L", binary], text=True)
        # otool -L also lists the extension's own LC_ID_DYLIB install name.
        own_ids = subprocess.check_output(
            ["otool", "-D", binary], text=True
        ).splitlines()[1:]
        for line in links.splitlines()[1:]:
            dep = line.strip().split(" (", 1)[0]
            if dep not in own_ids and not dep.startswith(
                ("/usr/lib/", "/System/Library/")
            ):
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

#!/usr/bin/env python3

import os
import subprocess
import sys
import venv
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(ROOT, ".venv")


def venv_python():
    sub = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    return os.path.join(VENV, *sub)


def get_python(use_venv):
    """Python to run the experiments with."""
    in_env = sys.prefix != sys.base_prefix or "CONDA_PREFIX" in os.environ
    if not use_venv or in_env:
        return sys.executable            # already in a venv/conda env, or --no-venv
    if not os.path.exists(venv_python()):
        print(f"[run] creating virtual environment in {VENV}")
        try:
            venv.create(VENV, with_pip=True)
        except Exception as exc:         # e.g. Debian/Ubuntu without the python3-venv package
            print(f"[run] could not create .venv ({exc}); using the current Python instead")
            return sys.executable
    return venv_python()


def prepare_data():
    data = os.path.join(ROOT, "data")
    if os.path.isdir(os.path.join(data, "DiLiGenT", "pmsData")):
        print("[run] DiLiGenT already prepared.")
        return
    zip_path = os.path.join(data, "DiLiGenT.zip")
    if not os.path.isfile(zip_path):
        print("[run] data/DiLiGenT.zip not found: the real-data experiments will be skipped "
              "(see data/README-data.txt).")
        return
    print("[run] unpacking data/DiLiGenT.zip ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data)
    if os.path.isdir(os.path.join(data, "DiLiGenT", "pmsData")):
        print("[run] DiLiGenT ready in data/DiLiGenT/pmsData")


def main():
    args = sys.argv[1:]
    use_venv = "--no-venv" not in args
    args = [a for a in args if a != "--no-venv"]
    os.chdir(ROOT)
    py = get_python(use_venv)
    print("[run] installing requirements ...")
    subprocess.check_call([py, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
    prepare_data()
    sys.exit(subprocess.call([py, os.path.join("code", "main.py")] + args))


if __name__ == "__main__":
    main()

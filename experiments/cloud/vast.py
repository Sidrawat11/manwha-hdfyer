"""Shim: the Vast.ai helpers now live in vastrun (~/vastrun, pip install -e ~/vastrun), shared with HDFyer-Mobile and
HDFyer-Equations. Re-exported here so exp16/cloud_run.py and exp17/cloud_bench.py keep working unchanged.

What stays here is this project's own: BASE_PACKAGES, the packages its jobs add to the image.
"""
from vastrun.vast import *  # noqa: F401,F403  (sh, vast, search, rent, wait_running, wait_ssh, find_python, start_detached, destroy, ...)
from vastrun import vast as _vast

# What this project's jobs add to the image (spandrel and what it needs beyond the image's torch, torchvision and
# numpy; installed with --no-deps, see vastrun.vast.install_packages).
BASE_PACKAGES = ("spandrel==0.4.2", "einops", "safetensors", "typing_extensions", "opencv-python-headless", "tqdm")


def install_packages(ssh, py, torch_ver, packages=BASE_PACKAGES, log="/workspace/m/pip.log", timeout=1800):
    """vastrun.vast.install_packages with this project's defaults (BASE_PACKAGES, logs under /workspace/m)."""
    return _vast.install_packages(ssh, py, torch_ver, packages, log=log, timeout=timeout)

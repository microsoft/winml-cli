# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Python environment utilities for managing isolated Python environments using uv."""

from __future__ import annotations

import hashlib
import logging
import shutil
import subprocess
from pathlib import Path

from filelock import FileLock


logger = logging.getLogger(__name__)


def ensure_uv() -> Path:
    """Ensure uv is installed and return path to executable.

    Returns:
        Path to uv executable

    Raises:
        EnvironmentError: If uv is not installed
    """
    uv_path = shutil.which("uv")
    if uv_path:
        return Path(uv_path)

    raise OSError(
        "uv is not installed.\n\n"
        "Please install uv:\n"
        "  PowerShell: irm https://astral.sh/uv/install.ps1 | iex\n"
        "  Or: pip install uv\n\n"
        "More info: https://docs.astral.sh/uv/getting-started/installation/"
    )


def ensure_venv(
    root_path: str | Path,
    venv_name: str,
    python_version: str,
    requirements: list[str] | None = None,
) -> Path:
    """Ensure a virtual environment exists and its requested packages were installed.

    Args:
        root_path: Parent directory for the virtual environment
        venv_name: Name of the virtual environment directory
        python_version: Python version required by the isolated tool
        requirements: Optional list of package specs to install (e.g., ["numpy>=1.0", "onnx"])

    Returns:
        Path to the Python executable in the virtual environment

    Raises:
        EnvironmentError: If uv is not installed
        RuntimeError: If environment creation or package installation fails
    """
    venv_path = Path(root_path) / venv_name
    # Keep the lock outside the directory that uv venv --clear can remove.
    lock = FileLock(venv_path.with_name(f".{venv_path.name}.lock"))
    recreate = False
    while True:
        with lock:
            interpreter = _ensure_venv_locked(venv_path, python_version, requirements, recreate)
        if interpreter is not None:
            return interpreter

        # Don't hold up other compiles during the prompt. Recheck before clearing
        # in case another process repaired the environment while we waited.
        response = input(
            f"Existing environment at {venv_path} has wrong Python version.\n"
            f"Remove and recreate with Python {python_version}? [y/N]: "
        )
        if response.lower() != "y":
            raise RuntimeError("Cannot use existing environment with wrong Python version")
        recreate = True


def _ensure_venv_locked(
    venv_path: Path, python_version: str, requirements: list[str] | None, recreate: bool
) -> Path | None:
    """Check and update one environment, returning None if replacement needs consent."""
    venv_python = venv_path / "Scripts" / "python.exe"

    reuse = False
    if venv_python.exists():
        try:
            result = subprocess.run(  # noqa: S603
                [str(venv_python), "--version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            # Compare whole version components. A substring can match 3.11 in 3.13.11.
            version = result.stdout.strip().removeprefix("Python ")
            parts = version.split(".")
            reuse = (
                result.returncode == 0
                and len(parts) == 3
                and all(part.isdecimal() for part in parts)
                and python_version in (version, ".".join(parts[:2]))
            )
        except (subprocess.TimeoutExpired, OSError):
            pass

    if reuse:
        logger.info(f"Using existing virtual environment at {venv_path}")
    elif venv_python.exists() and not recreate:
        return None

    marker = venv_path / ".winml-requirements.sha256"
    fingerprint = hashlib.sha256("\0".join(requirements or []).encode()).digest()
    if reuse and (not requirements or (marker.is_file() and marker.read_bytes() == fingerprint)):
        return venv_python

    uv = ensure_uv()
    if not reuse:
        logger.info(f"Creating virtual environment at {venv_path}...")
        try:
            subprocess.run(  # noqa: S603
                [str(uv), "venv", str(venv_path), "--python", python_version, "--clear"],
                check=True,
                capture_output=True,
                timeout=60,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to create virtual environment: {e.stderr.decode()}") from e

    if requirements:
        # An interrupted update can also leave the previous set partially installed.
        marker.unlink(missing_ok=True)
        logger.info(f"Installing {len(requirements)} packages...")
        try:
            subprocess.run(  # noqa: S603
                [str(uv), "pip", "install", "--python", str(venv_python), *requirements],
                check=True,
                capture_output=True,
                timeout=300,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to install requirements: {e.stderr.decode()}") from e
        marker.write_bytes(fingerprint)

    return venv_python

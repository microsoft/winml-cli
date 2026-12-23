# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

r"""Consent decision for WinML CLI telemetry.

A first-run interactive prompt collects user consent (default: accept)
and persists it to ``%USERPROFILE%\.winml\config.json``. This module
owns: CI/CD detection, config-file read/write, and the prompt. There
are **no** environment-variable overrides and **no** ``winml telemetry``
subcommands - to change consent after first run, users edit the config
file directly.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Literal, cast

from .utils import _resolve_user_home


def _default_config_path() -> Path | None:
    home = _resolve_user_home()
    if home is None:
        return None
    return Path(home) / ".winml" / "config.json"


# ``None`` means we couldn't resolve a user home at import time — read /
# write paths below treat that as "no persistence" rather than silently
# falling through to CWD. Tests monkeypatch this to a ``tmp_path``.
_CONFIG_PATH: Path | None = _default_config_path()

# Consent notice version + text are a pair: bump the version whenever
# _PROMPT_TEXT's scope materially changes (new data category, widened
# scope). The prompt always describes the full current scope - it is
# NOT a delta vs. prior versions - so whatever vN's text lists is
# exactly what the user consents to when they answer. On a bump,
# stored records with an older version are treated as unrecorded on
# read so the user sees the updated notice and re-consents. Records
# predating the version field are grandfathered as the current version.
_CONSENT_VERSION: int = 2

_PROMPT_TEXT = """\
WinML CLI can collect unlinked pseudonymized usage data to help improve the product.

What is collected:
  - Command name, duration, success/failure
  - Target device/EP (when the command specifies them)
  - OS, architecture, WinML CLI version
  - Unhandled exception types, code locations, and scrubbed error
    messages (paths trimmed, length capped, PII patterns scrubbed)

What is never collected:
  - File paths, model contents, command arguments, credentials

Enable telemetry? [Y/n]: """

_CI_ENV_VARS = (
    "CI",
    "TF_BUILD",
    "GITHUB_ACTIONS",
    "JENKINS_URL",
    "CODEBUILD_BUILD_ID",
    "BUILDKITE",
    "SYSTEM_TEAMFOUNDATIONCOLLECTIONURI",
)

Consent = Literal["enabled", "disabled"]


def _is_ci_environment() -> bool:
    return any(os.environ.get(v) for v in _CI_ENV_VARS)


def _current_cli_version() -> str:
    """Return the installed WinML CLI version string."""
    from .. import __version__

    return __version__


def _parse_major_minor(value: object) -> tuple[int, int, int] | None:
    """Parse a PEP 440 version string into ``(epoch, major, minor)``.

    Returns ``None`` for non-strings or invalid version strings.
    """
    if not isinstance(value, str) or not value:
        return None
    from packaging.version import InvalidVersion, Version

    try:
        parsed = Version(value)
    except InvalidVersion:
        return None
    return (parsed.epoch, parsed.major, parsed.minor)


def _is_disabled_cli_version_outdated(stored_cli_version: object) -> bool:
    """Return True when a stored ``disabled`` record should be re-prompted.

    Re-prompts when the running CLI is a newer major/minor release than
    *stored_cli_version* (e.g. ``0.5.0 -> 0.6.0`` or ``0.5.0 -> 1.0.0``),
    or when *stored_cli_version* is missing/malformed (so pre-existing
    opted-out configs are re-prompted once on upgrade). Patch releases
    (``0.5.0 -> 0.5.1``) and downgrades (``0.6.0 -> 0.5.0``) do not
    trigger a re-prompt. Fails safe (returns False) if the running CLI
    version itself cannot be parsed.
    """
    current = _parse_major_minor(_current_cli_version())
    if current is None:
        return False
    stored = _parse_major_minor(stored_cli_version)
    if stored is None:
        return True
    return stored < current


def _load_config() -> dict:
    """Read the full config.json. Return ``{}`` if missing or unreadable."""
    if _CONFIG_PATH is None:
        return {}
    try:
        raw = _CONFIG_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _read_stored_consent() -> Consent | None:
    """Return the stored consent value, or ``None`` if not recorded.

    ``None`` is returned for missing / malformed / unknown values, when
    the stored ``consent_version`` is strictly older than the current
    ``_CONSENT_VERSION`` (triggers a re-prompt after a notice update), or
    when consent is ``"disabled"`` and the CLI has upgraded to a newer
    major/minor version (or ``cli_version`` is absent/malformed). Records
    without a ``consent_version`` field are grandfathered as the current
    notice version so introducing ``consent_version`` doesn't re-prompt
    existing ``enabled`` users.
    """
    data = _load_config()
    tele = data.get("telemetry")
    if not isinstance(tele, dict):
        return None
    value = tele.get("consent")
    if value not in ("enabled", "disabled"):
        return None
    stored_version = tele.get("consent_version")
    # `bool` is a subclass of `int` in Python; exclude explicitly so a
    # stray `True` isn't silently interpreted as version 1.
    if (
        isinstance(stored_version, int)
        and not isinstance(stored_version, bool)
        and stored_version < _CONSENT_VERSION
    ):
        return None
    if value == "disabled" and _is_disabled_cli_version_outdated(tele.get("cli_version")):
        return None
    # value was validated against ("enabled", "disabled") above, but it comes
    # from an untyped JSON dict so mypy still sees it as Any.
    return cast("Consent", value)


def _write_stored_consent(value: Consent) -> None:
    """Persist consent to config.json. Atomic: temp file + replace.

    Preserves any unrelated top-level keys the user (or future features)
    may have added. No-op if no user home is resolvable.
    """
    if _CONFIG_PATH is None:
        return
    data = _load_config()
    tele = data.get("telemetry")
    if not isinstance(tele, dict):
        tele = {}
    tele["consent"] = value
    tele["consent_version"] = _CONSENT_VERSION
    tele["cli_version"] = _current_cli_version()
    data["telemetry"] = tele

    _CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp file in the same directory, then atomic replace.
    fd, tmp_name = tempfile.mkstemp(prefix=".config-", suffix=".json.tmp", dir=_CONFIG_PATH.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        tmp_path.replace(_CONFIG_PATH)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            # Best-effort cleanup; temp file may already be gone or on a
            # read-only volume. The real failure is re-raised below.
            pass
        raise


def _prompt_for_consent() -> Consent | None:
    r"""Show the consent prompt and return the user's decision, or ``None`` on EOF/error.

    Default on an explicit blank line (``"\n"``) or unknown input is
    ``'enabled'`` (accept-by-default). An explicit ``n`` / ``no`` declines.
    EOF (``readline() == ""``) or I/O failure returns ``None`` so callers
    fail closed to ``'disabled'`` without persisting an unanswered prompt.
    """
    try:
        sys.stdout.write(_PROMPT_TEXT)
        sys.stdout.flush()
        raw = sys.stdin.readline()
    except (OSError, EOFError):
        # If we can't read the answer, fail closed - silent environments
        # must not default to emission.
        return None
    if raw == "":
        # readline() returns "" on EOF without raising EOFError. Distinguish
        # EOF from pressing Enter ("\n" / "\r\n") so an unanswered prompt
        # never flips an opted-out user to enabled.
        return None
    answer = raw.strip().lower()
    if answer in ("n", "no"):
        return "disabled"
    return "enabled"


def resolve_consent() -> Consent:
    r"""Compute the effective consent decision for this invocation.

    Precedence (first match wins):

    1. CI environment -> ``disabled`` (does not touch stored state)
    2. Non-TTY stdin  -> ``disabled`` (does not touch stored state)
    3. Stored decision -> honored
    4. Interactive prompt -> asks user, persists answer (EOF/I/O error
       fails closed to ``disabled`` without modifying stored state)

    Accept-by-default applies **only** to step 4 when the user submits a
    line (e.g. pressing Enter). Steps 1, 2, and EOF/error in step 4 fail
    closed - silent environments never default to emission even though
    interactive users see an accept-by-default prompt.

    To change a stored decision, users edit ``telemetry.consent`` in
    ``%USERPROFILE%\.winml\config.json`` directly. There are no CLI
    subcommands for this.
    """
    if _is_ci_environment():
        return "disabled"

    if not sys.stdin.isatty():
        return "disabled"

    stored = _read_stored_consent()
    if stored is not None:
        return stored

    answer = _prompt_for_consent()
    if answer is None:
        return "disabled"
    try:
        _write_stored_consent(answer)
    except Exception:
        # Never crash the CLI on storage failure - next run will re-prompt.
        pass
    return answer

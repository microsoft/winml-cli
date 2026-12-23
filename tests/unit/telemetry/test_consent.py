# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

import io
import json

import pytest

from winml.modelkit import __version__
from winml.modelkit.telemetry import consent


# --- CI detection --------------------------------------------------------


@pytest.mark.parametrize(
    "var",
    [
        "CI",
        "TF_BUILD",
        "GITHUB_ACTIONS",
        "JENKINS_URL",
        "CODEBUILD_BUILD_ID",
        "BUILDKITE",
        "SYSTEM_TEAMFOUNDATIONCOLLECTIONURI",
    ],
)
def test_is_ci_environment_detects_known_vars(var, clean_env, monkeypatch):
    monkeypatch.setenv(var, "1")
    assert consent._is_ci_environment() is True


def test_is_ci_environment_empty_env_returns_false(clean_env):
    assert consent._is_ci_environment() is False


# --- config-file read / write -------------------------------------------


def test_read_stored_consent_missing_file_returns_none(isolated_config):
    assert consent._read_stored_consent() is None


def test_write_stored_consent_creates_file_and_roundtrips(isolated_config):
    consent._write_stored_consent("enabled")
    assert consent._read_stored_consent() == "enabled"
    consent._write_stored_consent("disabled")
    assert consent._read_stored_consent() == "disabled"


def test_write_persists_nested_schema(isolated_config):
    consent._write_stored_consent("enabled")
    payload = json.loads(isolated_config.read_text())
    assert payload == {
        "telemetry": {
            "consent": "enabled",
            "consent_version": consent._CONSENT_VERSION,
            "cli_version": __version__,
        }
    }


def test_read_preserves_unrelated_config_on_write(isolated_config):
    # A user may have added unrelated keys; we must not clobber them.
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(
        json.dumps(
            {
                "unrelated": {"foo": 1},
                "telemetry": {"consent": "enabled"},
            }
        )
    )
    consent._write_stored_consent("disabled")
    payload = json.loads(isolated_config.read_text())
    assert payload["unrelated"] == {"foo": 1}
    assert payload["telemetry"]["consent"] == "disabled"


def test_read_unknown_value_returns_none(isolated_config):
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(json.dumps({"telemetry": {"consent": "sometimes"}}))
    assert consent._read_stored_consent() is None


def test_read_missing_telemetry_field_returns_none(isolated_config):
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(json.dumps({"unrelated": {"foo": 1}}))
    assert consent._read_stored_consent() is None


def test_read_malformed_json_returns_none(isolated_config):
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text("{ not valid json")
    assert consent._read_stored_consent() is None


# --- consent_version ----------------------------------------------------


def test_read_without_version_field_is_grandfathered(isolated_config):
    # Records predating the version field must not trigger a re-prompt.
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(json.dumps({"telemetry": {"consent": "enabled"}}))
    assert consent._read_stored_consent() == "enabled"


def test_read_older_version_returns_none(isolated_config, monkeypatch):
    monkeypatch.setattr(consent, "_CONSENT_VERSION", 2)
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(
        json.dumps({"telemetry": {"consent": "enabled", "consent_version": 1}})
    )
    assert consent._read_stored_consent() is None


def test_read_same_version_honored(isolated_config):
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(
        json.dumps(
            {
                "telemetry": {
                    "consent": "disabled",
                    "consent_version": consent._CONSENT_VERSION,
                    "cli_version": __version__,
                }
            }
        )
    )
    assert consent._read_stored_consent() == "disabled"


def test_read_newer_version_honored(isolated_config):
    # A config written by a newer WinML CLI (higher version) must be
    # honored, not silently re-prompted.
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(
        json.dumps(
            {
                "telemetry": {
                    "consent": "enabled",
                    "consent_version": consent._CONSENT_VERSION + 5,
                }
            }
        )
    )
    assert consent._read_stored_consent() == "enabled"


def test_read_malformed_version_is_grandfathered(isolated_config):
    # Non-int version (string, None, bool) is ignored rather than
    # causing a re-prompt.
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(
        json.dumps({"telemetry": {"consent": "enabled", "consent_version": "1"}})
    )
    assert consent._read_stored_consent() == "enabled"


def test_write_stamps_current_version(isolated_config):
    consent._write_stored_consent("enabled")
    payload = json.loads(isolated_config.read_text())
    assert payload["telemetry"]["consent_version"] == consent._CONSENT_VERSION
    assert payload["telemetry"]["cli_version"] == __version__


# --- cli_version (re-prompt on major/minor upgrade when disabled) ---------


@pytest.mark.parametrize(
    ("stored_ver", "current_ver", "expected"),
    [
        # Minor / major upgrades while disabled -> invalidate stored decision
        ("0.5.0", "0.6.0", None),
        ("0.5.2", "0.6.0", None),
        ("0.5.0", "1.0.0", None),
        ("1.2.0", "2.0.0", None),
        # Patch upgrade while disabled -> honored (no re-prompt)
        ("0.5.0", "0.5.1", "disabled"),
        ("0.5.0.dev0", "0.5.0", "disabled"),
        # Same version while disabled -> honored
        ("0.5.0", "0.5.0", "disabled"),
        # Downgrade while disabled -> honored (avoid ping-pong across venvs)
        ("0.6.0", "0.5.0", "disabled"),
        ("1.0.0", "0.5.0", "disabled"),
    ],
)
def test_read_disabled_cli_version_upgrade_rules(
    isolated_config, monkeypatch, stored_ver, current_ver, expected
):
    monkeypatch.setattr(consent, "_current_cli_version", lambda: current_ver)
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(
        json.dumps(
            {
                "telemetry": {
                    "consent": "disabled",
                    "consent_version": consent._CONSENT_VERSION,
                    "cli_version": stored_ver,
                }
            }
        )
    )
    assert consent._read_stored_consent() == expected


@pytest.mark.parametrize("bad_cli_version", [None, "", "not-a-version", 123, True])
def test_read_disabled_missing_or_malformed_cli_version_triggers_reprompt(
    isolated_config, monkeypatch, bad_cli_version
):
    monkeypatch.setattr(consent, "_current_cli_version", lambda: "0.6.0")
    tele: dict = {"consent": "disabled", "consent_version": consent._CONSENT_VERSION}
    if bad_cli_version is not None:
        tele["cli_version"] = bad_cli_version
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(json.dumps({"telemetry": tele}))
    assert consent._read_stored_consent() is None


def test_read_enabled_is_not_invalidated_by_cli_version_upgrade_or_missing(
    isolated_config, monkeypatch
):
    monkeypatch.setattr(consent, "_current_cli_version", lambda: "2.0.0")
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(
        json.dumps(
            {
                "telemetry": {
                    "consent": "enabled",
                    "consent_version": consent._CONSENT_VERSION,
                    "cli_version": "0.5.0",
                }
            }
        )
    )
    assert consent._read_stored_consent() == "enabled"

    # Also honored when cli_version is absent (legacy enabled record).
    isolated_config.write_text(
        json.dumps(
            {"telemetry": {"consent": "enabled", "consent_version": consent._CONSENT_VERSION}}
        )
    )
    assert consent._read_stored_consent() == "enabled"


def test_read_disabled_unparsable_current_cli_version_fails_safe(isolated_config, monkeypatch):
    """If the running CLI version cannot be parsed, do not loop-prompt."""
    monkeypatch.setattr(consent, "_current_cli_version", lambda: "invalid-dev-build")
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(
        json.dumps(
            {
                "telemetry": {
                    "consent": "disabled",
                    "consent_version": consent._CONSENT_VERSION,
                    "cli_version": "0.5.0",
                }
            }
        )
    )
    assert consent._read_stored_consent() == "disabled"


# --- first-run prompt ----------------------------------------------------


def test_prompt_accept_returns_enabled(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert consent._prompt_for_consent() == "enabled"
    captured = capsys.readouterr()
    assert "Enable telemetry?" in captured.out
    assert "[Y/n]" in captured.out


def test_prompt_decline_returns_disabled(monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("n\n"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert consent._prompt_for_consent() == "disabled"


def test_prompt_empty_defaults_to_enabled(monkeypatch):
    # Default is [Y/n] - empty input = Y (accept).
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert consent._prompt_for_consent() == "enabled"


def test_prompt_case_insensitive_decline(monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("N\n"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert consent._prompt_for_consent() == "disabled"


def test_prompt_garbage_input_defaults_to_enabled(monkeypatch):
    # Unknown input falls through to the default (accept). Only explicit
    # 'n' / 'no' declines.
    monkeypatch.setattr("sys.stdin", io.StringIO("banana\n"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert consent._prompt_for_consent() == "enabled"


def test_prompt_eof_returns_none(monkeypatch):
    """EOF (``readline() == ""``) must be distinguished from pressing Enter
    (``"\\n"``) and fail closed rather than defaulting to enabled."""
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert consent._prompt_for_consent() is None


def test_prompt_oserror_returns_none(monkeypatch):
    class _BrokenStdin:
        def isatty(self) -> bool:
            return True

        def readline(self) -> str:
            raise OSError("stdin closed")

    monkeypatch.setattr("sys.stdin", _BrokenStdin())
    assert consent._prompt_for_consent() is None


# --- resolve_consent -----------------------------------------------------


def test_resolve_consent_ci_defaults_to_disabled_no_prompt(clean_env, isolated_config, monkeypatch):
    monkeypatch.setenv("CI", "1")
    assert consent.resolve_consent() == "disabled"
    # Must NOT have touched the config file (CI is per-invocation).
    assert not isolated_config.exists()


def test_resolve_consent_non_tty_defaults_to_disabled_no_prompt(
    clean_env, isolated_config, monkeypatch
):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert consent.resolve_consent() == "disabled"
    assert not isolated_config.exists()


def test_resolve_consent_stored_decision_honored(clean_env, isolated_config, monkeypatch):
    consent._write_stored_consent("enabled")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert consent.resolve_consent() == "enabled"


def test_resolve_consent_first_run_empty_input_accepts_and_persists(
    clean_env, isolated_config, monkeypatch
):
    # Accept-by-default: pressing Enter enables telemetry.
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert consent.resolve_consent() == "enabled"
    assert consent._read_stored_consent() == "enabled"


def test_resolve_consent_reprompts_when_notice_version_bumped(
    clean_env, isolated_config, monkeypatch
):
    # Simulate an older stored decision + a newer notice version. The
    # user should see the prompt again and the decision should be re-stamped.
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(
        json.dumps({"telemetry": {"consent": "enabled", "consent_version": 1}})
    )
    monkeypatch.setattr(consent, "_CONSENT_VERSION", 2)
    monkeypatch.setattr("sys.stdin", io.StringIO("n\n"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    assert consent.resolve_consent() == "disabled"
    payload = json.loads(isolated_config.read_text())
    assert payload["telemetry"] == {
        "consent": "disabled",
        "consent_version": 2,
        "cli_version": __version__,
    }


def test_resolve_consent_reprompts_disabled_on_minor_upgrade_and_accepts(
    clean_env, isolated_config, monkeypatch
):
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(
        json.dumps(
            {
                "telemetry": {
                    "consent": "disabled",
                    "consent_version": consent._CONSENT_VERSION,
                    "cli_version": "0.5.0",
                }
            }
        )
    )
    monkeypatch.setattr(consent, "_current_cli_version", lambda: "0.6.0")
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    assert consent.resolve_consent() == "enabled"
    payload = json.loads(isolated_config.read_text())
    assert payload["telemetry"] == {
        "consent": "enabled",
        "consent_version": consent._CONSENT_VERSION,
        "cli_version": "0.6.0",
    }


def test_resolve_consent_reprompts_disabled_once_on_minor_upgrade_when_declined_again(
    clean_env, isolated_config, monkeypatch
):
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(
        json.dumps(
            {
                "telemetry": {
                    "consent": "disabled",
                    "consent_version": consent._CONSENT_VERSION,
                    "cli_version": "0.5.0",
                }
            }
        )
    )
    monkeypatch.setattr(consent, "_current_cli_version", lambda: "0.6.0")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    prompt_calls: list[int] = []

    def fake_prompt() -> consent.Consent:
        prompt_calls.append(1)
        return "disabled"

    monkeypatch.setattr(consent, "_prompt_for_consent", fake_prompt)

    # First run on 0.6.0 re-prompts and stamps cli_version = "0.6.0".
    assert consent.resolve_consent() == "disabled"
    assert prompt_calls == [1]
    payload = json.loads(isolated_config.read_text())
    assert payload["telemetry"]["cli_version"] == "0.6.0"

    # Second run on 0.6.0 (and patch 0.6.1) does NOT prompt again.
    assert consent.resolve_consent() == "disabled"
    monkeypatch.setattr(consent, "_current_cli_version", lambda: "0.6.1")
    assert consent.resolve_consent() == "disabled"
    assert prompt_calls == [1]


def test_resolve_consent_ci_does_not_reprompt_or_touch_config_on_upgrade(
    clean_env, isolated_config, monkeypatch
):
    original = {
        "telemetry": {
            "consent": "disabled",
            "consent_version": consent._CONSENT_VERSION,
            "cli_version": "0.5.0",
        }
    }
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(json.dumps(original))
    monkeypatch.setenv("CI", "1")
    monkeypatch.setattr(consent, "_current_cli_version", lambda: "0.6.0")

    assert consent.resolve_consent() == "disabled"
    assert json.loads(isolated_config.read_text()) == original


@pytest.mark.parametrize(
    "stored_telemetry",
    [
        # Upgraded disabled record (0.5.0 -> 0.6.0)
        {
            "consent": "disabled",
            "consent_version": consent._CONSENT_VERSION,
            "cli_version": "0.5.0",
        },
        # Legacy disabled record without cli_version
        {
            "consent": "disabled",
            "consent_version": consent._CONSENT_VERSION,
        },
    ],
)
def test_resolve_consent_eof_on_upgrade_prompt_preserves_disabled_consent(
    clean_env, isolated_config, monkeypatch, stored_telemetry
):
    """Regression for PR #1592 review: if stdin hits EOF during the upgrade
    re-prompt, an opted-out user must stay disabled and their stored config
    must not be flipped to enabled."""
    original = {"telemetry": stored_telemetry}
    isolated_config.parent.mkdir(parents=True, exist_ok=True)
    isolated_config.write_text(json.dumps(original))
    monkeypatch.setattr(consent, "_current_cli_version", lambda: "0.6.0")
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    assert consent.resolve_consent() == "disabled"
    assert json.loads(isolated_config.read_text()) == original


def test_resolve_consent_first_run_eof_fails_closed_without_writing_config(
    clean_env, isolated_config, monkeypatch
):
    """First run receiving EOF on a TTY-like stdin must fail closed to disabled
    and leave config.json untouched so the user is prompted on the next real run."""
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    assert consent.resolve_consent() == "disabled"
    assert not isolated_config.exists()

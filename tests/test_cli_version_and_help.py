"""Verify `awnode --version` / `-V` / `--help` exit 0 cleanly without license-gate noise."""
from __future__ import annotations

import sys
import types

import pytest

from awnode import __version__, cli


def _forbid_gate_startup(monkeypatch):
    """Ensure adk.license_startup.gate_startup is never called on --version / --help."""
    fake_mod = types.ModuleType("adk.license_startup")

    def _boom(*args, **kwargs):
        raise AssertionError("gate_startup must not run for --version or --help")

    fake_mod.gate_startup = _boom
    monkeypatch.setitem(sys.modules, "adk.license_startup", fake_mod)


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_version_flag_exits_cleanly_without_license_gate(monkeypatch, capsys, flag):
    _forbid_gate_startup(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["awnode", flag])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert f"awnode {__version__}" in captured.out
    assert "License envelope missing" not in captured.err
    assert "License envelope missing" not in captured.out


def test_help_flag_exits_cleanly_without_license_gate(monkeypatch, capsys):
    _forbid_gate_startup(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["awnode", "--help"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "--version" in captured.out
    assert "License envelope missing" not in captured.err
    assert "License envelope missing" not in captured.out

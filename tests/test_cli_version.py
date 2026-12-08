"""Unit tests for the `awnode --version` / `-V` CLI flag."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
from pathlib import Path

import pytest

from awnode import __version__
from awnode.cli import main


def test_version_matches_pyproject_and_metadata() -> None:
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert f'version = "{__version__}"' in pyproject
    assert importlib.metadata.version("awnode") == __version__


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_cli_version_flag_prints_version_and_exits_zero(
    flag: str, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(sys, "argv", ["awnode", flag])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert f"awnode {__version__}" in captured.out


def test_python_m_awnode_version_subprocess() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "awnode", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == f"awnode {__version__}"

"""The fugu CLI: offline subcommands + flags drive both coordinators with zero
network. (route/conduct without --mock are exercised only for their error path.)"""
from __future__ import annotations

from open_fugu.cli import main


def test_self_test_passes_offline(capsys):
    assert main(["--self-test"]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out and "trinity" in out and "conductor" in out


def test_demo_runs_offline(capsys):
    assert main(["--demo"]) == 0
    out = capsys.readouterr().out
    assert "mock answer" in out          # TRINITY mock solver
    assert "mock output from model 1" in out  # Conductor last-step output


def test_route_mock(capsys):
    assert main(["route", "What is 2+2?", "--mock"]) == 0
    assert "mock answer" in capsys.readouterr().out


def test_route_mock_conductor(capsys):
    assert main(["route", "x", "--coordinator", "conductor", "--mock"]) == 0
    assert "mock output from model 1" in capsys.readouterr().out


def test_conduct_mock(capsys):
    assert main(["conduct", "decompose this", "--mock"]) == 0
    assert "mock output from model 1" in capsys.readouterr().out


def test_route_real_without_checkpoint_errors_cleanly(capsys, monkeypatch):
    # No mock, no checkpoint -> a clean actionable error and non-zero exit (no crash).
    monkeypatch.delenv("FUGU_MOCK", raising=False)
    monkeypatch.delenv("FUGU_TRINITY_CKPT", raising=False)
    monkeypatch.delenv("FUGU_CKPT", raising=False)
    assert main(["route", "x"]) == 1
    out = capsys.readouterr().out.lower()
    assert "error:" in out and ("fugu_mock" in out or "checkpoint" in out or "[train]" in out)


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    assert "usage" in capsys.readouterr().out.lower()

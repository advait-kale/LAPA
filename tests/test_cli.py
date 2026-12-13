# the lapa command: banner, /help, /health and unknown commands

import pytest

from LAPA import cli, health
from LAPA.graph import orchestrator as o
from conftest import scripted


def test_banner_shows_name_and_version(capsys):
    cli.show_banner()
    out = capsys.readouterr().out
    assert "▓▓▓▓▓ ▓   ▓ ▓     ▓   ▓" in out
    assert "v0.1.0" in out


def test_version_flag(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert "lapa 0.1.0" in capsys.readouterr().out


def test_health_flag_exit_code(monkeypatch, capsys):
    monkeypatch.setattr(health, "CHECKS", {"LLM": lambda: "model answered"})
    assert cli.main(["--health"]) == 0
    monkeypatch.setattr(health, "CHECKS", {"LLM": lambda: 1 / 0})
    assert cli.main(["--health"]) == 1
    assert "FAIL  LLM" in capsys.readouterr().out


def test_help_command(llm, graph, capsys):
    o.chat(read=scripted("/help", "/quit"), graph=graph, thread_id="t", sender="")
    out = capsys.readouterr().out
    assert "/health" in out
    assert llm.calls == []


def test_health_command(llm, graph, capsys, monkeypatch):
    monkeypatch.setattr(health, "CHECKS", {"Gmail": lambda: "signed in as me@x.com"})
    o.chat(read=scripted("/health", "/quit"), graph=graph, thread_id="t", sender="")
    assert "ok    Gmail     signed in as me@x.com" in capsys.readouterr().out


def test_unknown_command_skips_the_model(llm, graph, capsys):
    o.chat(read=scripted("/weather", "/quit"), graph=graph, thread_id="t", sender="")
    assert "Unknown command /weather" in capsys.readouterr().out
    assert llm.calls == []


def test_first_run_hint_when_no_env(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.config, "HOME", tmp_path)
    cli.show_banner()
    assert "First run?" in capsys.readouterr().out

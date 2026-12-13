# .env loading, LAPA home folder and the LLM provider switch

import pytest

from LAPA import config
from LAPA.graph import orchestrator


def test_load_env_reads_keys_and_skips_comments(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nLAPA_TEST_A = "one"\nexport LAPA_TEST_B=two\n\nnot a setting\n', encoding="utf-8")
    monkeypatch.delenv("LAPA_TEST_A", raising=False)
    monkeypatch.delenv("LAPA_TEST_B", raising=False)
    config.load_env(env)
    assert config.setting("LAPA_TEST_A") == "one"
    assert config.setting("LAPA_TEST_B") == "two"


def test_shell_wins_over_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("LAPA_TEST_C=file\n", encoding="utf-8")
    monkeypatch.setenv("LAPA_TEST_C", "shell")
    config.load_env(env)
    assert config.setting("LAPA_TEST_C") == "shell"


def test_home_from_lapa_home(tmp_path, monkeypatch):
    monkeypatch.setenv("LAPA_HOME", str(tmp_path))
    assert config.find_home() == tmp_path.resolve()


def test_home_is_current_folder_with_env(tmp_path, monkeypatch):
    monkeypatch.delenv("LAPA_HOME", raising=False)
    (tmp_path / ".env").write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert config.find_home() == tmp_path.resolve()


def test_home_falls_back_to_dot_lapa(tmp_path, monkeypatch):
    monkeypatch.delenv("LAPA_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config.Path, "home", lambda: tmp_path / "user")
    assert config.find_home() == tmp_path / "user" / ".lapa"


def test_relative_paths_live_in_home(monkeypatch):
    monkeypatch.setenv("LAPA_TEST_PATH", "data/memory.sqlite")
    assert config.home_path("LAPA_TEST_PATH", "x") == config.HOME / "data" / "memory.sqlite"


def test_groq_needs_a_key(monkeypatch):
    monkeypatch.setattr(config, "PROVIDER", "groq")
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        orchestrator.make_llm()


def test_ollama_provider(monkeypatch):
    monkeypatch.setattr(config, "PROVIDER", "ollama")
    monkeypatch.setattr(config, "MODEL", "llama3.1")
    llm = orchestrator.make_llm()
    assert type(llm).__name__ == "ChatOllama"
    assert llm.model == "llama3.1"


def test_unknown_provider(monkeypatch):
    monkeypatch.setattr(config, "PROVIDER", "openai")
    with pytest.raises(RuntimeError, match="groq or ollama"):
        orchestrator.make_llm()

# /health checks offline with fakes, plus live checks against the real services.
# Live ones are skipped by default: uv run pytest -m live

import pytest

from LAPA import health
from LAPA.graph import orchestrator
from skills import google_auth


# Offline


def test_run_checks_reports_pass_and_fail():
    def broken():
        raise RuntimeError("no key")

    results = health.run_checks({"Good": lambda: "fine", "Bad": broken})
    assert results == [("Good", True, "fine"), ("Bad", False, "no key")]


def test_error_without_message_shows_its_type():
    def broken():
        raise TimeoutError()

    assert health.run_checks({"Slow": broken}) == [("Slow", False, "TimeoutError")]


def test_llm_check_uses_the_model(llm):
    llm.reply("OK")
    assert health.check_llm() == "model answered"


def test_llm_check_fails_on_empty_reply(llm):
    llm.reply("  ")
    with pytest.raises(RuntimeError):
        health.check_llm()


def test_memory_check_opens_sqlite(tmp_path, monkeypatch):
    path = tmp_path / "memory.sqlite"
    monkeypatch.setattr(orchestrator, "MEMORY_PATH", path)
    assert health.check_memory() == str(path)


def test_memory_check_creates_missing_folder(tmp_path, monkeypatch):
    path = tmp_path / "new" / "memory.sqlite"
    monkeypatch.setattr(orchestrator, "MEMORY_PATH", path)
    health.check_memory()
    assert path.exists()


def test_credentials_never_open_browser_when_not_interactive(tmp_path, monkeypatch):
    monkeypatch.setattr(google_auth, "TOKEN_PATH", tmp_path / "token.json")
    monkeypatch.setattr(google_auth, "run_consent_flow", lambda: pytest.fail("opened the browser"))
    with pytest.raises(RuntimeError, match="Not signed in"):
        google_auth.get_credentials(interactive=False)


def test_missing_credentials_file_has_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(google_auth, "TOKEN_PATH", tmp_path / "token.json")
    monkeypatch.setattr(google_auth, "CREDENTIALS_PATH", tmp_path / "credentials.json")
    with pytest.raises(FileNotFoundError, match="credentials.json"):
        google_auth.get_credentials()


# Live, read-only


@pytest.mark.live
@pytest.mark.parametrize("name", list(health.CHECKS))
def test_live_service_is_healthy(name):
    detail = health.CHECKS[name]()
    assert detail

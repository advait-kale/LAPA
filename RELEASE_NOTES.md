# LAPA v0.1.0

The first release of LAPA, my terminal assistant for Gmail and Google Calendar. You ask in plain English, and it reads your mail, drafts and sends emails, and creates, lists, moves and cancels calendar events. Anything that sends or changes something is shown to you first and only happens after you say `y`.

## Install

```bash
uv tool install git+https://github.com/advait-kale/LAPA@v0.1.0
```

Or download `lapa-v0.1.0.zip` below, unzip it, and run `uv tool install .` inside it. Then follow the Setup section of the README to add your Groq key and Google OAuth file.

## What's in it

- A `lapa` command with a startup banner, `/help`, `/health`, `/new` and `/quit`.
- `lapa --health` checks the model, Gmail, Calendar and the memory file, and exits with 1 if any of them fail.
- Inbox reading: summaries, searches across all your mail, and questions about a single email, like dates or links in it.
- Emails drafted from a sentence and sent only after you confirm. The From address defaults to your signed-in Gmail account.
- Calendar create, list, update and delete, with follow-ups like "move that to 4pm".
- Memory that survives restarts, kept in a local SQLite file.
- Groq by default, or a local Ollama model with `LAPA_PROVIDER=ollama`.
- All settings in `.env`, with `.env.example` listing every option.
- 88 offline tests, plus live read-only checks with `uv run pytest -m live`.

## Good to know

- LAPA keeps its `.env`, Google sign-in and memory in `~/.lapa`, unless you run it from a folder with its own `.env` or set `LAPA_HOME`.
- Your Google account needs to be a test user on your OAuth consent screen. The first mail or calendar request opens a browser to sign in.
- It needs Python 3.14. uv downloads it for you if needed.

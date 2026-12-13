# LAPA

Local Agent Personal Assistant: a terminal chat that reads my Gmail and runs my Google Calendar from plain-English requests, and always asks before it changes anything.

I built it because I kept switching between my inbox and calendar to do small things, like finding the date in an email and then adding it as an event. I wanted to type "any dates in that mail? put it on my calendar" and have it done. It was also my way of learning LangGraph properly: state, routing, human-in-the-loop steps and memory, on a project I actually use.

**Stack:** Python 3.14, LangGraph, Groq (`openai/gpt-oss-120b`) or a local Ollama model, Gmail API, Google Calendar API, SQLite checkpointer, uv, pytest.

## What it does

```
LAPA is ready. Type /help to see what it can do, /quit to leave.

You: add lunch with Sam tomorrow at 1pm

--- New event ---
Title:     Lunch with Sam
Start:     2026-12-14T13:00:00
End:       (one hour after start)
-----------------
Create this event? [y/N] y
Event created: Lunch with Sam.

You: move that to 2pm

--- Update event ---
Event: Lunch with Sam, Mon 14 Dec 13:00
  start: Mon 14 Dec 14:00
-----------------
Update this event? [y/N] y
Event updated: Lunch with Sam, Mon 14 Dec 14:00.

You: what's my last mail?
It's from the internship portal, confirming your application. The online test is on 18 Dec, and you need to finish the profile form before then.

You: any links in it?
Yes, one link to the profile form.
```

It can:

- Draft an email from a sentence, show it to you, and send it only when you say `y`.
- Summarize your inbox, search all your mail by topic or sender, and answer questions about one email, like dates, deadlines or what you need to do.
- Create, list, move and cancel calendar events.
- Answer general questions, using the conversation so far as context.

## Highlights

- **Human in the loop.** Every action that sends or changes something stops at a LangGraph `interrupt()`. The terminal shows exactly what will happen, and the graph only continues once you answer. Saying no, or leaving a field blank, cancels cleanly.
- **Memory that survives restarts.** The graph state is saved with a SQLite checkpointer, so follow-ups like "move that meeting" or "summarize this" work across turns and after closing the app.
- **Structured output with a fallback.** Intent and field extraction use Pydantic schemas. If the first call fails to parse, it retries with Groq's JSON schema mode, and if that fails too it tells you to rephrase instead of crashing.
- **Real email parsing.** It walks nested multipart messages, including forwarded ones, prefers plain text, falls back to stripping HTML, and splits a fixed text budget across emails so the prompt stays small.
- **Tested offline.** 86 pytest tests run against a fake LLM, fake Gmail and fake Calendar. They cover every path in the graph, the confirm steps, memory across restarts, the chat loop, the settings and the Google wrappers, in a few seconds. A separate set of live checks talks to the real services, read-only.

## Install

You need [uv](https://docs.astral.sh/uv/). It fetches Python 3.14 for you if you don't have it.

From GitHub:

```bash
uv tool install git+https://github.com/advait-kale/LAPA@v0.1.0
```

Or from the release zip: unzip it, open a terminal in that folder and run `uv tool install .`

Either way you get a `lapa` command. To upgrade later, run the same install command with `--force`, and `uv tool uninstall lapa-local-agent-personal-assistant` removes it.

If you'd rather run it from a clone, `uv sync` and then `uv run lapa` works too.

## Setup

LAPA keeps its settings, your Google sign-in and its memory in one folder. It's `~/.lapa` (on Windows, `C:\Users\<you>\.lapa`), unless you run it from a folder that has its own `.env`, or point `LAPA_HOME` at somewhere else. The startup banner shows which folder it's using.

1. Copy `.env.example` into that folder as `.env` and put your Groq key in it. You can get a free key from the Groq console.
2. In Google Cloud Console, turn on the Gmail API and the Google Calendar API, add your account as a test user on the OAuth consent screen, and create a Desktop app OAuth client. Download it and save it as `credentials.json` in the same folder.
3. Run `lapa`. The first mail or calendar request opens a browser to sign in, and the token is saved as `token.json` after that.

None of these files should ever be committed. `.env`, `credentials.json`, `token.json` and the memory file are all in `.gitignore`.

## Usage

```bash
lapa
```

Then just ask, for example "check my unread mail", "any dates in that mail?", "what's on my calendar this week?" or "email sam@example.com that the build passed". Anything that sends an email or changes your calendar shows you exactly what will happen and waits for `y`.

Commands inside the chat:

- `/help` shows example requests and the commands.
- `/health` checks the model, Gmail, Calendar and the memory file.
- `/new` starts a fresh conversation.
- `/quit` leaves. Ctrl+C stops the current request without closing the chat.

From the shell, `lapa --health` runs the same checks and exits with 1 if any fail, and `lapa --version` prints the version.

## Configuration

Everything lives in `.env`, and anything set in the shell wins over the file. Only `GROQ_API_KEY` is required.

- `LAPA_PROVIDER`: `groq` (default) or `ollama` to run on a local model.
- `GROQ_API_KEY`: your Groq key.
- `LAPA_MODEL`: the model name. Defaults to `openai/gpt-oss-120b` on Groq and `llama3.1` on Ollama.
- `LAPA_TEMPERATURE`: defaults to 0.7.
- `OLLAMA_BASE_URL`: defaults to `http://localhost:11434`.
- `GMAIL_SENDER`: the From address. Leave it empty to send from the signed-in account.
- `LAPA_CALENDAR_ID`: defaults to `primary`.
- `GOOGLE_CREDENTIALS_PATH` and `GOOGLE_TOKEN_PATH`: where the OAuth files are. Relative paths are read from the LAPA folder.
- `LAPA_MEMORY_PATH`: the SQLite memory file, `lapa_memory.sqlite` by default.
- `LAPA_THREAD_ID`: the conversation name, `lapa` by default.
- `LAPA_HOME`: the LAPA folder itself. This one only works from the shell, not from `.env`.

## Tests

```bash
uv sync
uv run pytest
```

These run offline against fakes, so they need no keys and never touch a real account.

The live checks call the real Groq, Gmail and Calendar, read-only, using your own `.env` and sign-in:

```bash
uv run pytest -m live
```

## Troubleshooting

- **"No Groq API key"**: the `.env` isn't in the folder LAPA is using. Check the Folder line in the banner.
- **"No credentials.json at ..."**: save the OAuth client file at that exact path.
- **"Not signed in to Google yet"** from `/health`: ask LAPA anything about your mail or calendar once, so it can open the sign-in page.
- **Sign-in keeps failing, or Google says access is blocked**: make sure your account is a test user on the consent screen. If the scopes changed, delete `token.json` and sign in again.
- **Ollama errors**: check that `ollama serve` is running and that you've pulled the model in `LAPA_MODEL`.
- **"I couldn't work out that request"**: the model didn't return what LAPA expected. Rephrasing usually fixes it.
- **Strange characters instead of the banner**: use Windows Terminal or another UTF-8 terminal.
- **Starting over**: delete `lapa_memory.sqlite` to wipe the memory, or type `/new` to keep it but start a fresh conversation.

## Project layout

- `LAPA/cli.py` is the `lapa` command, with the banner and the flags. `main.py` runs the same thing.
- `LAPA/graph/orchestrator.py` has the graph, the memory setup and the terminal chat.
- `LAPA/config.py` reads `.env`, and `LAPA/health.py` has the `/health` checks.
- `skills/gmail.py`, `skills/calendar.py` and `skills/google_auth.py` wrap the Google APIs.
- `tests/` has the test suite, with the fakes in `tests/conftest.py`.
- `Baseline arch and frameworks design.ipynb` has my early LangGraph experiments. `Gmail.py` lists your Gmail labels, which was my first sign-in check. `LAPA/graph/orchestrator_test.py`, `calander.py` and `skills/calender.py` are older versions I've kept for reference.

## Roadmap

- Search the calendar for a named event, instead of listing everything coming up.
- Look back at past events, not just future ones.
- Warn before creating an event in the past.
- Reply to a specific email from the inbox.

## License

MIT, see `LICENSE`.

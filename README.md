# LAPA

Local Agent Personal Assistant: a terminal chat that reads my Gmail and runs my Google Calendar from plain-English requests, and always asks before it changes anything.

I built it because I kept switching between my inbox and calendar to do small things, like finding the date in an email and then adding it as an event. I wanted to type "any dates in that mail? put it on my calendar" and have it done. It was also my way of learning LangGraph properly: state, routing, human-in-the-loop steps and memory, on a project I actually use.

**Stack:** Python 3.14, LangGraph, Groq (`openai/gpt-oss-120b`), Gmail API, Google Calendar API, SQLite checkpointer, uv, pytest.

## What it does

```
LAPA is ready. Type quit to leave, new to start a fresh conversation.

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
- **Tested offline.** 60 pytest tests run against a fake LLM, fake Gmail and fake Calendar. They cover every path in the graph, the confirm steps, memory across restarts, the chat loop and the Google wrappers, in about a second.

## Setup

You need Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/advait-kale/LAPA.git
cd LAPA
uv sync
```

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_key_here
GMAIL_SENDER=you@gmail.com
```

`GMAIL_SENDER` is optional. Without it, you'll be asked for the From address each time.

For Google access, turn on the Gmail API and Google Calendar API in Google Cloud Console, add your account as a test user on the OAuth consent screen, then create a Desktop app OAuth client and save it as `credentials.json` in the project root. The first Gmail or Calendar request opens a browser to sign in, and the token is saved to `token.json` after that.

`.env`, `credentials.json`, `token.json` and the memory file are all gitignored.

## Running it

```bash
uv run python main.py
```

Type `new` to start a fresh conversation and `quit` to leave. Ctrl+C stops the current request without closing the chat. To wipe the memory, delete `lapa_memory.sqlite`.

To check Google sign-in on its own, run `uv run python Gmail.py`, which just lists your Gmail labels.

## Tests

```bash
uv run pytest
```

Nothing here touches a real account or calls the LLM.

## Project layout

- `main.py` starts the chat.
- `LAPA/graph/orchestrator.py` has the graph, the memory setup and the terminal chat.
- `skills/gmail.py`, `skills/calendar.py` and `skills/google_auth.py` wrap the Google APIs.
- `tests/` has the test suite, with the fakes in `tests/conftest.py`.
- `Baseline arch adn frameworls design.ipynb` has my early LangGraph experiments. `LAPA/graph/orchestrator_test.py`, `calander.py` and `skills/calender.py` are older versions I've kept for reference.

## Roadmap

- Search the calendar for a named event, instead of listing everything coming up.
- Look back at past events, not just future ones.
- Warn before creating an event in the past.
- Print replies as plain text, so Markdown like `**` doesn't show up raw in the terminal.
- Reply to a specific email from the inbox.
- Run fully local on Ollama.

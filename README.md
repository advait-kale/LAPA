# LAPA

Local Agent Personal Assistant. A small LangGraph app I'm building to handle my email and calendar from plain-text requests. You type something like "add lunch with Sam tomorrow at 1pm" and it figures out what you mean and does it, after checking with you first.

It runs as a chat in the terminal and remembers the conversation, so you can say "move that meeting to 4pm" right after creating it, even after restarting.

## Setup

You need Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/advait-kale/LAPA.git
cd LAPA
uv sync
```

Add a `.env` file in the project root with your Groq key:

```
GROQ_API_KEY=your_groq_key_here
GMAIL_SENDER=you@gmail.com
```

`GMAIL_SENDER` is optional. It's the From address for emails, and without it you'll be asked every time.

For Google access:

1. In Google Cloud Console, turn on the Gmail API and the Google Calendar API.
2. Set up the OAuth consent screen and add your own Google account as a test user. Without this, Google blocks the sign-in.
3. Create an OAuth client of type Desktop app, download it, and save it as `credentials.json` in the project root.

The first Gmail or Calendar action opens a browser to sign in. After that the token is saved to `token.json` and reused. Gmail and Calendar share the same token through `skills/google_auth.py`, and if an old token is missing a permission it just asks you to sign in again.

Don't commit `.env`, `credentials.json` or `token.json`. They're already in `.gitignore`.

## Running it

```bash
uv run python main.py
```

It opens a chat. Type requests one after another, `new` to start a fresh conversation, and `quit` or `exit` to leave. Before sending an email or creating, moving or deleting an event it shows you what it's about to do and waits for `y`. Anything else cancels.

`uv run python -m LAPA.graph.orchestrator` starts the same chat.

The conversation picks up where you left off next time. To forget everything, delete `lapa_memory.sqlite`. To keep separate conversations, set `LAPA_THREAD_ID` in `.env` or your shell.

To check that Google sign-in works on its own, run `uv run python Gmail.py`. It just lists your Gmail labels.

## Try it

A few prompts to check each path:

- "What's on my calendar this week?" should list your upcoming events.
- "Add lunch with Sam tomorrow at 1pm" should show the event, then create it when you say `y`. Check Google Calendar to confirm.
- Right after that, "move that to 2pm" should find the lunch and ask before moving it. Then "cancel it" should ask before deleting it.
- "Summarize my unread email from today" should give a line per email.
- "Send an email to me@example.com saying the build passed" should show the draft, then send it on `y`. Use your own address so you can see it arrive.
- "What's the capital of Japan?" should just answer, and "how many people live there?" should know you mean Tokyo.

Say `n` at any confirm prompt and nothing should be sent, created, changed or deleted.

## Tests

```bash
uv run pytest
```

The tests in `tests/` swap in a fake LLM and fake Gmail and Calendar, so they run offline in about a second and never touch your account. They cover every path in the graph, the confirm steps, memory across turns and restarts, the chat loop, and the skills themselves.

## Files

- `main.py` starts the chat.
- `LAPA/graph/orchestrator.py` is the main graph, the memory setup and the terminal chat.
- `LAPA/graph/orchestrator_test.py` is an older scratch version.
- `skills/gmail.py` sends mail and reads the inbox. `skills/calendar.py` creates, lists, updates and deletes events. `skills/google_auth.py` handles sign-in for both.
- `skills/calender.py` and `calander.py` are older versions I'm keeping around.
- `tests/` has the pytest suite. `tests/conftest.py` has the fakes.
- `Gmail.py` is the quick sign-in check.
- `Baseline arch adn frameworls design.ipynb` has the early LangGraph experiments.

## What works

Working: intent routing with chat history, email drafts and sending, inbox summaries, calendar create, list, update and delete, the chat loop in `main.py`, memory across turns and restarts, general answers, shared Google sign-in, and the offline tests.

Not done yet: replying to a specific email from the inbox, and running the whole thing locally on Ollama.

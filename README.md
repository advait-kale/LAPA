# LAPA

Local Agent Personal Assistant. A small LangGraph app I'm building to handle my email and calendar from plain-text requests. You type something like "add lunch with Sam tomorrow at 1pm" and it figures out what you mean and does it, after checking with you first.

Still early. Email and calendar basics work, the rest is in progress.

## How it works

Everything lives in `LAPA/graph/orchestrator.py`.

```mermaid
flowchart TD
    A[classify_intent] -->|email| B[email_details]
    B --> C[confirm_email]
    C -->|approved| D[send_email]
    C -->|cancelled| E([END])
    D --> E
    A -->|calendar| F[calendar_details]
    F -->|create| H[confirm_event]
    H -->|approved| I[create_event]
    H -->|cancelled| E
    I --> E
    F -->|list| J[list_events]
    J --> E
    A -->|general| G[general_response]
    G --> E
```

The first step asks the LLM whether the request is about email, calendar, or something else, and the graph branches from there.

Email: the LLM writes a draft, then the graph pauses and shows it to you. Nothing gets sent until you say yes. It won't make up email addresses, so if one is missing you'll be asked for it.

Calendar: the LLM decides if you want to add an event or see what's coming up. New events need your yes before they're created, and default to one hour if you don't give an end time. Listing events is read-only, so it just runs.

Anything else gets a normal LLM answer.

The graph uses Groq (`openai/gpt-oss-120b`). The notebook has some older experiments on Ollama (`qwen3:8b`).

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
```

For Google access:

1. In Google Cloud Console, turn on the Gmail API and the Google Calendar API.
2. Set up the OAuth consent screen and add your own Google account as a test user. Without this, Google blocks the sign-in.
3. Create an OAuth client of type Desktop app, download it, and save it as `credentials.json` in the project root.

The first Gmail or Calendar action opens a browser to sign in. After that the token is saved to `token.json` and reused. Gmail and Calendar share the same token through `skills/google_auth.py`, and if an old token is missing a permission it just asks you to sign in again.

Don't commit `.env`, `credentials.json` or `token.json`. They're already in `.gitignore`.

## Running it

```bash
uv run python -m LAPA.graph.orchestrator
```

It asks "What can I do for you?", handles one request, and exits. Before sending an email or creating an event it shows you what it's about to do and waits for `y`.

If you don't want to type your sender address every time, set `GMAIL_SENDER` in your shell first (PowerShell: `$env:GMAIL_SENDER="you@gmail.com"`).

To check that Google sign-in works on its own, run `uv run python Gmail.py`. It just lists your Gmail labels.

## Try it

A few prompts to check each path:

- "What's on my calendar this week?" should list your upcoming events.
- "Add lunch with Sam tomorrow at 1pm" should show the event, then create it when you say `y`. Check Google Calendar to confirm.
- "Send an email to me@example.com saying the build passed" should show the draft, then send it on `y`. Use your own address so you can see it arrive.
- "What's the capital of Japan?" should just answer.

Say `n` at any confirm prompt and nothing should be sent or created.

## Files

- `LAPA/graph/orchestrator.py` is the main graph and the terminal runner.
- `LAPA/graph/orchestrator_test.py` is an older scratch version.
- `skills/gmail.py` sends mail. `skills/calendar.py` creates and lists events. `skills/google_auth.py` handles sign-in for both.
- `Gmail.py` is the quick sign-in check.
- `main.py` is a stub for now.
- `Baseline arch adn frameworls design.ipynb` has the early LangGraph experiments.

## What works

Working: intent routing, email drafts and sending, calendar create and list, general answers, shared Google sign-in.

Not done yet: updating or cancelling calendar events, a real entry point in `main.py`, and running the whole thing locally on Ollama.

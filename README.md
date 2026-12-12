# LAPA: Local Agent Personal Assistant

LAPA is a personal assistant built on [LangGraph](https://github.com/langchain-ai/langgraph). You give it a plain-language request, it works out what kind of request it is, and it routes it to the right step: email, calendar, or a general answer.

It is an early, work-in-progress project. See [Status](#status) for what works today.

## How it works

The graph is in `LAPA/graph/orchestrator.py` and is exported as `chain`.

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

A request first goes to `classify_intent`, which asks the LLM to label it as `email`, `calendar` or `general`. The graph then branches on that label.

For email, `email_details` writes a draft (sender, recipient, subject, plain-text and HTML body). It leaves the addresses empty instead of guessing them. `confirm_email` then pauses the graph and shows you the draft. If you approve it, `send_email` sends it through Gmail. If you say no, or an address is still missing, nothing is sent.

For calendar, `calendar_details` asks the LLM whether you want to create an event or look at existing ones, and pulls out the details. It is given the current date and time so that phrases like "tomorrow at 3" resolve correctly. Creating works like email: `confirm_event` shows you the event and waits. If you approve, `create_event` adds it to your primary Google Calendar. If you decline, or the title or start time is still missing, nothing is created. An event with no end time lasts one hour. Listing only reads your calendar, so `list_events` runs straight away without asking.

General questions are answered directly by the LLM.

The orchestrator runs on Groq (`openai/gpt-oss-120b`). The design notebook uses Ollama (`qwen3:8b`) for local experiments.

## Setup

### 1. Python and dependencies

LAPA uses Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/advait-kale/LAPA.git
cd LAPA
uv sync
```

Without uv, create a virtual environment and install the packages listed in `pyproject.toml` with pip.

### 2. Groq API key

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_key_here
```

The orchestrator reads this file on import and stops with a clear error if the key is missing.

### 3. Google OAuth (Gmail and Calendar)

1. In Google Cloud Console, enable the Gmail API and the Google Calendar API, and create an OAuth client of type **Desktop app**.
2. Download the client file and save it as `credentials.json` in the project root.
3. The first time a Gmail or Calendar action runs, a browser window opens for sign-in. The resulting token is saved as `token.json` in the project root and reused after that.

Gmail and Calendar share one sign-in through `skills/google_auth.py`. If your `token.json` was created before Calendar was added, you will be asked to sign in once more so the token can include calendar access.

`credentials.json`, `token.json` and `.env` are in `.gitignore`. Do not commit them.

### 4. Ollama (optional, notebook only)

Install [Ollama](https://ollama.com) and pull the model:

```bash
ollama pull qwen3:8b
```

## Running

Run the interactive runner from the project root:

```bash
uv run python -m LAPA.graph.orchestrator
```

It asks what you want, shows any email draft or new event, and waits for your yes before sending or creating anything. Set `GMAIL_SENDER` in your environment to fill in the sender address for emails.

Try requests like "Add lunch with Sam tomorrow at 1pm" or "What's on my calendar this week?". The final result always holds `response`. A created event also has `event_id` and `event_link`, and a listing has `events`.

Other entry points:

- `Gmail.py` signs in through the shared helper and lists your Gmail labels, which is a quick way to check that OAuth works.
- `Baseline arch adn frameworls design.ipynb` holds the LangGraph learning experiments on Ollama.

## Project layout

- `LAPA/graph/orchestrator.py`: the main graph (intent routing, email and calendar flows, each with a confirm step).
- `LAPA/graph/orchestrator_test.py`: an earlier scratch version of the graph.
- `skills/gmail.py`: the `Mail` class that sends email through Gmail.
- `skills/calendar.py`: the `Calendar` class that creates and lists Google Calendar events.
- `skills/google_auth.py`: shared Google sign-in used by Gmail and Calendar.
- `Gmail.py`: quick OAuth check that lists your Gmail labels.
- `main.py`: stub entry point.
- `Baseline arch adn frameworls design.ipynb`: LangGraph experiments on Ollama.
- `.env`, `credentials.json`, `token.json`: local secrets, git-ignored.

## Status

| Area | State |
| --- | --- |
| Intent routing | Working |
| Email drafting | Working: produces a structured draft |
| Email sending | Working: sends through Gmail after you approve the draft |
| Shared Google sign-in | Working: Gmail and Calendar use one token |
| Calendar: create events | Working: asks for approval before creating |
| Calendar: list events | Working: read-only, no approval needed |
| Calendar: update and cancel | Not started |
| General answers | Working |
| CLI / `main.py` | Stub only |

## Roadmap

- Calendar: update and cancel existing events.
- A proper entry point in `main.py`.
- Local-only mode on Ollama for the whole graph.

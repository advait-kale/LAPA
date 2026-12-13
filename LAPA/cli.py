# The lapa command
import argparse
import sys

from LAPA import __version__, config

BANNER = """
▓      ▓▓▓  ▓▓▓▓   ▓▓▓
▓     ▓   ▓ ▓   ▓ ▓   ▓
▓     ▓▓▓▓▓ ▓▓▓▓  ▓▓▓▓▓
▓     ▓   ▓ ▓     ▓   ▓
▓▓▓▓▓ ▓   ▓ ▓     ▓   ▓
"""


def show_banner():
    print(BANNER)
    print(f"Local Agent Personal Assistant v{__version__}")
    print(f"Model: {config.MODEL} on {config.PROVIDER}")
    print(f"Folder: {config.HOME}\n")
    if not (config.HOME / ".env").is_file():
        print(f"First run? Copy .env.example to {config.HOME / '.env'} and add your Groq key.\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lapa", description="Terminal assistant for Gmail and Google Calendar.")
    parser.add_argument("--version", action="version", version=f"lapa {__version__}")
    parser.add_argument("--health", action="store_true", help="check the model, Gmail, Calendar and memory, then exit")
    args = parser.parse_args(argv)

    # Windows consoles aren't always UTF-8, and the banner needs it
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    config.HOME.mkdir(parents=True, exist_ok=True)
    from LAPA.graph.orchestrator import chat, show_health

    show_banner()
    if args.health:
        return 0 if show_health() else 1
    chat()
    return 0


if __name__ == "__main__":
    sys.exit(main())

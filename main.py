# uv run python main.py
import sys

from LAPA.graph.orchestrator import chat


def main():
    # Windows console isn't always UTF-8
    sys.stdout.reconfigure(errors="replace")
    chat()


if __name__ == "__main__":
    main()

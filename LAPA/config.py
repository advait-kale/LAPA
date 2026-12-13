# Settings, read from .env in the LAPA folder. Shell environment wins over .env.
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def find_home() -> Path:
    # LAPA_HOME, else the current folder or the repo if they hold a .env, else ~/.lapa
    if os.getenv("LAPA_HOME"):
        return Path(os.environ["LAPA_HOME"]).expanduser().resolve()
    for folder in (Path.cwd(), REPO_ROOT):
        if (folder / ".env").is_file():
            return folder.resolve()
    return Path.home() / ".lapa"


def load_env(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        if separator and key:
            os.environ.setdefault(key, value.strip().strip("\"'"))


def setting(name: str, default: str = "") -> str:
    return os.getenv(name, "").strip() or default


def home_path(name: str, default: str) -> Path:
    path = Path(setting(name, default)).expanduser()
    return path if path.is_absolute() else HOME / path


HOME = find_home()
load_env(HOME / ".env")

DEFAULT_MODELS = {"groq": "openai/gpt-oss-120b", "ollama": "llama3.1"}

PROVIDER = setting("LAPA_PROVIDER", "groq").lower()
MODEL = setting("LAPA_MODEL", DEFAULT_MODELS.get(PROVIDER, ""))
TEMPERATURE = float(setting("LAPA_TEMPERATURE", "0.7"))
GROQ_API_KEY = setting("GROQ_API_KEY")
OLLAMA_BASE_URL = setting("OLLAMA_BASE_URL", "http://localhost:11434")

GMAIL_SENDER = setting("GMAIL_SENDER")
CALENDAR_ID = setting("LAPA_CALENDAR_ID", "primary")
THREAD_ID = setting("LAPA_THREAD_ID", "lapa")

CREDENTIALS_PATH = home_path("GOOGLE_CREDENTIALS_PATH", "credentials.json")
TOKEN_PATH = home_path("GOOGLE_TOKEN_PATH", "token.json")
MEMORY_PATH = home_path("LAPA_MEMORY_PATH", "lapa_memory.sqlite")

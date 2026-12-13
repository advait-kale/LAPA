# Releasing LAPA

This is how I cut a release. Everything runs from the repo root in PowerShell.

## 1. Bump the version

The version lives in two places, so change both:

- `version` in `pyproject.toml`
- `__version__` in `LAPA/__init__.py`

Then run `uv sync` so `uv.lock` picks it up.

## 2. Check it

```powershell
uv run pytest
uv run pytest -m live
uv run lapa --health
```

The first run is offline. The live tests and `--health` talk to the real Groq, Gmail and Calendar, read-only, so they need my `.env` and a Google sign-in. All three should pass before tagging.

Then have a short chat with `uv run lapa`: check the inbox, list the calendar, and try one email and one event, answering `n` at the confirm.

## 3. Build

```powershell
Remove-Item -Recurse -Force dist -ErrorAction SilentlyContinue
uv build
```

This makes the wheel and the source package in `dist/`.

## 4. Make the zip

The zip is what people download from the release page. It holds the source, the wheel, `README.md`, `LICENSE`, `.env.example` and `uv.lock`, and never `.env`, `credentials.json`, `token.json` or the memory file.

```powershell
$v = "0.1.0"
$out = "dist\lapa-v$v"
New-Item -ItemType Directory -Force "$out\wheel" | Out-Null
Copy-Item -Recurse LAPA, skills $out
Copy-Item main.py, pyproject.toml, uv.lock, .python-version, README.md, LICENSE, .env.example $out
Copy-Item dist\*.whl "$out\wheel"
Get-ChildItem $out -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
Remove-Item "$out\LAPA\graph\orchestrator_test.py", "$out\skills\calender.py"
Remove-Item "dist\lapa-v$v.zip" -ErrorAction SilentlyContinue
tar -a -cf "dist\lapa-v$v.zip" -C dist "lapa-v$v"
Remove-Item -Recurse -Force $out
```

I use `tar` instead of `Compress-Archive` because Windows PowerShell's version drops dotfiles like `.python-version` and writes backslash paths that break unzipping on Mac and Linux.

## 5. Smoke test like a new user

Unzip it somewhere new, install it, and run it:

```powershell
uv tool install .\lapa-v0.1.0
lapa --version
lapa --health
```

With no `.env` yet it should print the "First run?" hint. Uninstall afterwards with `uv tool uninstall lapa-local-agent-personal-assistant` if I don't want it kept.

## 6. Commit, tag, push, publish

```powershell
git add -A
git status
git commit -m "Release v0.1.0"
git tag -a v0.1.0 -m "LAPA v0.1.0"
git push origin main
git push origin v0.1.0
gh release create v0.1.0 dist\lapa-v0.1.0.zip dist\*.whl dist\*.tar.gz --title "LAPA v0.1.0" --notes-file RELEASE_NOTES.md
```

Before committing, read `git status` and make sure no secrets are staged.

After that, `uv tool install git+https://github.com/advait-kale/LAPA@v0.1.0` should work for anyone.

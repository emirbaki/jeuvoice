@echo off
rem Make engine\.venv with uv and install the locked reference environment.
rem The tools in tools\reference run with it. The folder keeps the name engine\.venv,
rem so the tool commands stay the same. Git ignores it.
rem The lock file pins versions, hashes, git commits and wheel URLs.
rem --override is necessary here too: the install resolves again, and OmniVoice's own
rem pins fight the lock without it. No --require-hashes: uv cannot hash git URLs.
setlocal
cd /d "%~dp0.."

if not exist engine\.venv (
    uv venv engine\.venv --python 3.12
    if errorlevel 1 exit /b 1
)

uv pip install --python engine\.venv\Scripts\python.exe ^
    --override tools\reference\env\overrides.txt ^
    -r tools\reference\env\requirements-win-cu126.txt
if errorlevel 1 exit /b 1

echo Done. Run a tool, for example: engine\.venv\Scripts\python.exe -I tools\reference\parts_reference.py

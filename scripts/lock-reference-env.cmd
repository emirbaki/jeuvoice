@echo off
rem Lock the reference environment per platform. Needs network:
rem git refs are cloned to resolve their hashes.
setlocal
cd /d "%~dp0.."

rem Windows lock. The torch wheels come by URL from requirements.in. The rest
rem comes from PyPI, so no index flags are necessary.
uv pip compile tools/reference/env/requirements.in ^
    --override tools/reference/env/overrides.txt ^
    --python-version 3.12 ^
    --python-platform x86_64-pc-windows-msvc ^
    --generate-hashes ^
    -o tools/reference/env/requirements-win-cu126.txt
if errorlevel 1 exit /b 1

rem macOS: everything from PyPI (CPU torch).
uv pip compile tools/reference/env/requirements.in ^
    --override tools/reference/env/overrides.txt ^
    --python-version 3.12 ^
    --python-platform aarch64-apple-darwin ^
    --generate-hashes ^
    -o tools/reference/env/requirements-macos.txt
if errorlevel 1 exit /b 1

echo Done. Check the diff, then make the venv again: scripts\reference-env.cmd

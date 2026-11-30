# Windows release bundle

`collect.ps1` makes `dist\windows\JeuVoice`. The folder holds the app, the CUDA
runtime and the engine source. The voice runs in the app since Phase 5, so the
bundle ships no Python, no uv and no lock file. On the first start the app only
checks the free space and the graphics card. This takes a few seconds.

## Make the bundle

1. Install Visual Studio with the "Desktop development with C++" workload.
2. Install the CUDA 13.4 toolkit.
3. Run `powershell -ExecutionPolicy Bypass -File packaging\windows\collect.ps1`.
4. Wait for the message `Bundle ready`.

The script builds `target\release\jeuvoice-app.exe` with the cuda-oxide backend (the Rust
GPU kernels) and the `cuda-kernels` feature. The PTX of the kernels is inside the exe, so no
file goes next to it. CUDA archs 75, 86 and 89. Use `-SkipBuild` to keep an exe that is
already built. Use `-CudaPath` when the toolkit is not in the default folder.

The exe transcribes with the Rust kernels on the graphics card by default. Set
`JEUVOICE_CUDA_WHISPER=0` to force whisper.cpp on the CPU. When the GPU model does not load,
the app runs whisper.cpp on the CPU and the transcription still works.

## What the bundle contains

| Item | Purpose |
|---|---|
| `jeuvoice-app.exe` | The app. |
| `cublas64_13.dll`, `cublasLt64_13.dll` | The CUDA libraries that the voice and the Rust Whisper load at run time. |
| `msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll` | The Visual C++ runtime. |
| `engine\` | The engine source and `overrides.txt`. No venv and no tests. The Python engine is only a fallback. |
| `assets\` | Presets, recipes and the Kaggle template. |

The app finds these files next to the exe. Do not move them into a `resources`
subfolder. `runtime_paths.rs` reads the layout from the exe folder.

## CUDA DLLs

`dumpbin /dependents target\release\jeuvoice-app.exe` shows `cublas64_13.dll`.
That DLL imports `cublasLt64_13.dll`. No other CUDA DLL is in the import table.
`collect.ps1` copies these two files from `bin\x64` of the CUDA 13.4 toolkit.
CUDA 13 keeps the x64 DLLs in `bin\x64`. Older toolkits use `bin`.

The CUDA EULA, Attachment A ("Redistributable Software"), lists `cublas.dll`
and `cublasLt.dll` for the CUDA Toolkit. The versioned files in this bundle are
the same libraries. Read the list before you ship a new CUDA version:
<https://docs.nvidia.com/cuda/eula/index.html>

## Pinned downloads

The bundle downloads nothing. The earlier versions pinned a Python archive and
uv; Phase 5 removed both.

## Test the bundle

1. Copy `dist\windows\JeuVoice` to a folder with a space and Turkish letters,
   for example `C:\Users\Çağrı Öz\Desktop\JeuVoice Test`.
2. Start `jeuvoice-app.exe`.
3. Make sure the Voice tab shows "Setting up the voice engine" and the two
   steps, then "Ready" after a few seconds.
4. Open the Transcribe tab while the check runs. It must work.
5. Make a short render on the Voice tab.

Setup writes only to the app data folder (`%APPDATA%\Jeu\JeuVoice\data` by
default). It never deletes presets or projects in `Documents\JeuVoice`.

## App icon

`make-icon.py` draws the icon as SVG: a black tile, white "JEU" with an orange
3D layer stack, and an orange soundwave. It writes `icon.svg` (the source),
`icon.png` (1024 px) and `icon.ico` (16 to 256 px) in this folder.

```cmd
engine\.venv\Scripts\pip install resvg-py
engine\.venv\Scripts\python packaging\windows\make-icon.py
```

The letter paths, layer colors and wave heights are the constants at the top
of the script. The script uses `resvg-py` to render the SVG and Pillow to write
the ICO.

`crates\jeuvoice-app\build.rs` embeds `icon.ico` in the exe, so Explorer, the
taskbar and the window use it. `cargo-packager` reads the same file from
`[package.metadata.packager] icons` and `nsis.installerIcon` for the installer.

## Make the installer

1. Run `scripts\make-installer.cmd` from any folder.
2. The script makes the bundle, then runs `cargo packager -p jeuvoice-app
   --release` with `[package.metadata.packager]` from
   `crates\jeuvoice-app\Cargo.toml`.
3. Find `dist\windows\jeuvoice-app_<version>_x64-setup.exe`.

The installer needs `cargo-packager` 0.11.8 or newer
(`cargo install cargo-packager --locked`). It also needs NSIS; the packager
downloads its own copy when NSIS is not installed.

The installer is per user and needs no admin rights. It installs to
`%LOCALAPPDATA%\Programs\JeuVoice` and makes a Start menu shortcut. The
template `packaging\windows\installer.nsi` is the stock cargo-packager 0.11.8
template with two changes: the install folder above, and the uninstall
checkbox text.

The uninstaller removes the program folder and shows one checkbox:
"Also remove the voice engine and downloaded models (about 8 GB)?". It is
unchecked by default, so the engine, models and app settings stay. It deletes
`%APPDATA%\Jeu\JeuVoice` only when the user ticks the box. It never touches
`Documents\JeuVoice`.

## Sign the installer

The user runs these commands with their own certificate. Sign the app before
packaging and the setup exe after. Use the real installer name from
`dist\windows`.

```cmd
signtool sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 /a ^
  dist\windows\JeuVoice\jeuvoice-app.exe

scripts\make-installer.cmd

signtool sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 /a ^
  dist\windows\jeuvoice-app_0.0.1_x64-setup.exe
```

`signtool` is in the Windows SDK. `/a` picks the best certificate in the
store; replace it with `/sha1 <thumbprint>` to select one. Check the result
with `signtool verify /pa /v <file>`.

## Installer test record

Run these on a fresh Windows user account. Write the result of each step here.

| Step | Date | Result |
|---|---|---|
| Install with no admin prompt; Start menu shortcut works. | | |
| First start shows the setup screen; setup reaches "Ready". | | |
| Transcribe one file. | | |
| Voice tab makes a render with the local adapter or the HF token. | | |
| Uninstall keeps `%APPDATA%\Jeu\JeuVoice` with the box unticked. | | |
| Uninstall removes it with the box ticked, and keeps `Documents\JeuVoice`. | | |

### Smoke test on the dev account (2026-11-11)

This test does not replace the fresh-account test above.

| Step | Result |
|---|---|
| Silent install (`/S /D=%TEMP%\JV test Çağrı`), no admin prompt | PASS. Exit 0, 31 files, about 780 MB. |
| Start menu shortcut `JeuVoice\JeuVoice.lnk` | PASS. Made. |
| Uninstall registry key under HKCU | PASS. Made by install, removed by uninstall. |
| Silent uninstall (box unticked) | PASS. Program files and shortcut removed. `%APPDATA%\Jeu\JeuVoice` stays. |

## Size

The bundle is about 1 GB. Most of it is `cublasLt64_13.dll` (about 500 MB). The
engine environment in the app data folder is about 5 GB after setup, and models
are extra.

# Logs and video export handoff (2026-12-07)

## Branch and worktree

- Branch: `emirbaki/logs-export`
- Worktree: `C:\Users\emir-\orca\workspaces\jeuvoice\logs-export`
- Base: `main` at `12cd342`
- Code commits:
  - `cab5214` (`Add the log file, the report button and video export options`)
  - `e75941b` (`Send the core and voice eprintln lines through the log`)

## What was added

### Part 1: a log file and Report problem

- A rolling log at `<app data>/logs/jeuvoice.log`. `JEUVOICE_DATA_DIR` moves the app data folder for a test or a portable run.
- Each line has the UTC time, the level, the module and the text, for example:
  `2026-12-06 19:13:22.144 INFO  jeuvoice_app::logging: JeuVoice 0.0.1`
- The file rotates at 5 MB and the app keeps three files: `jeuvoice.log`, `jeuvoice.log.1`, `jeuvoice.log.2`.
- The old production `eprintln!` calls now use the `log` macros, so they reach the file and stderr. This covers the app crate, the burst detector in `jeuvoice-core` and the weight cache in `jeuvoice-omnivoice`; only test code still calls `eprintln!` directly. The debug build still shows the lines on the console.
- The start lines hold the app version, the OS and architecture, the GPU name, VRAM and driver, the Whisper model file, the voice model, the adapter and the settings that matter (`use_gpu`, language, UI language). They never read the Hugging Face token or the Kaggle key.
- A panic hook writes the panic message, the place and the backtrace to the log, then prints the usual panic text.
- Settings has a new **Help** tile with **Report problem**. It copies the start lines and the newest 200 log lines to the clipboard, opens the log folder in Explorer (Finder on macOS, `xdg-open` elsewhere) and shows a plain sentence about what happened. Both languages use `tr!`.

### Part 2: export for video work

The Voice tab has an **Export options** panel next to the audio and subtitle buttons.

- **Format**: WAV or MP3. MP3 is 192 kbps at the timeline sample rate.
- **Loudness**: Off, -16 LUFS (the default) or -14 LUFS. The true-peak ceiling is -1 dBTP.
- **Subtitles next to the audio**: when on, the audio export also writes an SRT with the same file stem.
- **Export WAV/MP3**: the main audio export. It uses the chosen format, loudness and subtitle sidecar.
- **Export SRT** and **Export VTT**: subtitles from the timeline word times, with the script's own spelling where a word matches. A changed or added word keeps the Whisper text.
- **Each paragraph**: one WAV per paragraph, `<project>_p01.wav`, `<project>_p02.wav`, in the chosen folder. It uses the same loudness option.
- Cue rules live in `crates/jeuvoice-core/src/subtitles.rs`: 42 characters per line, 2 lines, 6 s per cue, a new cue at a sentence end or a pause of 0.6 s, and a 0.8 s minimum for every cue except the last.
- The normalization works on a copy of the timeline audio. It never changes the takes, the timeline or `project.json`.
- The last format, loudness and subtitle choice are saved in `settings.json` as `export`.

## Crates added and why

| Crate | Version | Why |
|---|---|---|
| `log` | 0.4 | The small facade the app already needed. The app has one file writer and stderr writer behind it. |
| `mp3lame-encoder` | 0.3 | MP3 at 192 kbps. It builds the bundled LAME source with `cc` (MSVC on Windows), so it needs no system library and no CMake step. It builds and passes its test with the pinned toolchain. `mp3lame-encoder` is LGPL-3.0; the app ships the encoder statically through the crate. |

The loudness measure is our own code (`crates/jeuvoice-core/src/loudness.rs`), so no audio analysis crate was added. It follows ITU-R BS.1770 with K-weighting, 400 ms blocks, a 100 ms step and the absolute and relative gates. The true peak is a 4x Catmull-Rom estimate.

## Tests added

Core tests:

- `crates/jeuvoice-core/tests/subtitles.rs`: cue grouping by pause and sentence end, the 6 s cap, the 0.8 s minimum, the SRT comma and VTT dot time formats, the script spelling, a changed word that keeps the Whisper text, and the empty transcript.
- `crates/jeuvoice-core/tests/splice.rs`: the timeline words follow a splice, so the second paragraph and its words move with the final audio.
- `crates/jeuvoice-core/src/loudness.rs`: a known -23 LUFS sine measures within 0.1 LU, the normalized output reaches -16 and -14 LUFS within 0.5 LU, the true peak stays under -1 dBTP, and silence stays silent.
- `crates/jeuvoice-core/tests/video_export.rs`: one WAV per paragraph with the right sample counts and names, a safe prefix, and a WAV round trip.

App tests:

- `crates/jeuvoice-app/src/logging.rs`: the line format, rotation at the size limit with three files kept, the report holds exactly the newest 200 lines, the start lines hold no token or key, and the GPU line holds the name, VRAM and driver.
- `crates/jeuvoice-app/src/export.rs`: the MP3 encoder writes a file with an MP3 frame sync.
- `crates/jeuvoice-app/src/voice/tests.rs`: the export choices survive a settings reload; the existing WAV export still matches the timeline.
- `crates/jeuvoice-app/src/settings_tab_tests.rs`: the Settings page shows the Report problem button.

## Gates

- `scripts\check-all.cmd`: all stages passed (fmt, clippy with `-D warnings`, plain tests, the oxide app build and both GPU test suites).
- Final release build after the last code commit `e75941b`:
  `scripts\cargo.cmd oxide build -- -p jeuvoice-app --release --features cuda-kernels`
  exited 0 in **3 min 36 s** (incremental; the clean build before this took 17 min 57 s).
- Exe: `C:\Users\emir-\orca\workspaces\jeuvoice\logs-export\target\release\jeuvoice-app.exe`
  (43,639,296 bytes, written 2026-12-06 23:33:37).

The release exe was started with a fresh `JEUVOICE_DATA_DIR`. It wrote the log and the start lines, including `GPU: NVIDIA GeForce RTX 3050 Ti Laptop GPU (4.0 GB), driver 621.14`.

## Test list for the user

1. **Export SRT and open it in a video editor.** Open a Voice project with a timeline, click **Export SRT**, save it next to the project, then import the SRT in your video editor. Check that the words keep the script's capitals and sentence marks and that the cues follow the final timeline after a splice.
2. **Export at -16 LUFS and check the level.** Click **Export options**, pick WAV, pick `-16 LUFS`, turn the subtitle sidecar off, then click **Export WAV**. Put the file on a loudness meter (or a video editor's meter) and check that it reads about -16 LUFS and the true peak stays under -1 dBTP. Try `-14 LUFS` too.
3. **Report problem.** Open Settings, scroll to **Help**, click **Report problem**, paste the clipboard into a text file, and check that it starts with the app version and GPU line and ends with recent log lines. Explorer should open on the `logs` folder.
4. **MP3 and per-paragraph export.** Pick MP3 and export; play the file in a media player. Then click **Each paragraph** and check that `deneme_p01.wav`, `deneme_p02.wav` and so on appear, one per paragraph, at the same lengths as the timeline paragraphs.
5. **Panic log (optional).** A crash writes `panic at ...` and `backtrace:` lines to `jeuvoice.log` before the app exits.

## Limits to know

- Loudness normalization first sets the target gain, then turns the whole file down if the true peak would pass -1 dBTP. A signal with a large crest factor can therefore measure below the target, but the peak ceiling always holds.
- The true peak is a 4x oversampled estimate, not the full ITU-R BS.1770-4 filter bank. It is accurate enough for the -1 dBTP gate in these tests.
- The MP3 encoder is LAME through `mp3lame-encoder` (LGPL-3.0). If the project license policy needs a different encoder, replacing `crates/jeuvoice-app/src/export.rs` is the only change.
- The log level is Info, so dependency debug lines do not fill the file.

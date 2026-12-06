# Render pipeline and Voice state enum, handoff

Date: 2026-12-06.
Branch: `render-pipeline`, made from `main` at `29a7b6f`.
The branch is local. Nothing was pushed and nothing was merged.

## What moved where

One render pipeline lives in `crates/jeuvoice-app/src/voice/pipeline.rs`. The module has one
`TakeBuilder` with these steps:

| Step | What it does |
|---|---|
| `prepare` | Releases the clone encoder, resolves the adapter, loads the voice model and waits. Returns the load time. |
| `wire` / `render_request` | Builds the wire preset with the reference audio and prompt, the render settings and the project terms. A broken preset is an error, not a default. |
| `render` | Runs one render job, reports the job id, waits and returns the result. A stop is `Stop::Cancelled`. |
| `inpaint` | Runs one inpaint job the same way. |
| `build` | Joins the parts, writes the take WAV, saves the part manifest and the token files. |
| `transcribe_all` | Runs one transcription pass for many takes. A rebuilt inpaint part uses `merge_words` with the old words, the part span and the length change. |
| `activate` / `add` | Puts the takes in the project. `activate` makes the take the paragraph take and sets its words. |
| `finish` | Saves the project and removes the engine `.parts` folder. |

The four workers are now policy:

- `run_generate` in `voice/state/workers.rs` renders the whole script once, builds one take for
  each paragraph, transcribes all takes, then activates them.
- `run_retakes` renders `count` takes for each region, then transcribes all of them. A stop
  transcribes the takes that finished and sends `TakesDone` before `Stopped`.
- `run_inpaint_takes` renders `count` inpaint candidates from the part tokens, rebuilds each
  take with the old parts, then transcribes every new part. A stop keeps the finished
  candidates.
- `autofix::run` keeps the two phases: render every candidate, free the voice, run Whisper and
  the detector. It keeps the band-0 ranking, the 3 dB rule and the pick log.

`services::jobs` now holds the one job wait loop: `wait_job` for the voice flows and
`wait_status_with` for the train tab and the checkpoint test. The copies in `voice/state`,
`voice/autofix`, `voice/preset_editor`, `voices/state`, `train/state`, `train/run` and
`train/checkpoints` are gone.

`voice/state.rs` is a folder now:

| File | Content |
|---|---|
| `voice/state/mod.rs` | State types, `VoiceTab`, events, `new`, setup, preload, helpers |
| `voice/state/project.rs` | New, open, save worker, timeline, diff, recent list, export |
| `voice/state/actions.rs` | Generate, retakes, word fixes, burst actions and the autofix bridge |
| `voice/state/fields.rs` | Advanced fields, pronunciation dictionary, undo and redo |
| `voice/state/playback.rs` | Play bar, playhead and transport |
| `voice/state/poll.rs` | Worker events, `is_busy`, progress text |
| `voice/state/workers.rs` | Generate, retake and inpaint workers |

## State enum

`VoiceState` in `voice/state/mod.rs` is the one state of the tab:

`Idle | Ready | Starting(PendingAction) | Rendering { kind, progress } | Autofixing { progress } | PickingBurst | Failed(String)`

`is_busy` is one `match`. `Starting`, `Rendering` and `Autofixing` are busy. `Idle`, `Ready`,
`PickingBurst` and `Failed` are not. A waiting action lives in `Starting` and replays as
itself. The post-render burst request is `auto_fix_after_render`, which is not a busy flag. The
stretch session, the burst walk and the full-take flag stay as data. The view reads the state
for the status line and the Cancel button.

## The three C9 fixes

1. Undo and redo call `refresh_from_project`: the pronunciation list, `sync_advanced_fields`
   and the paragraph override fields reload from the project. A dictionary edit also pushes the
   project to the history, so it can be undone.
2. Generate writes the current preset name and `render_from_preset` to `project.preset` and
   `project.render` on every run, not only when it makes a new project.
3. `pron_save_form` keeps the edited entry when the lowercased word is a duplicate and drops
   the other row. `new_project` takes its terms from `Settings.terms`.

## New tests

Voice tests (`crates/jeuvoice-app/src/voice/tests.rs`):

- `generate_renders_every_paragraph_before_whisper_runs`
- `retakes_render_every_take_before_whisper_runs`
- `word_fixes_render_every_candidate_before_whisper_runs`
- `autofix_renders_every_candidate_before_whisper_runs`
- `is_busy_matches_the_state_enum`
- `undo_after_a_pronunciation_edit_keeps_the_edit_undone_on_retake`
- `generate_writes_the_current_preset_and_render_settings`
- `a_renamed_dictionary_entry_keeps_the_edit_not_the_first_duplicate`
- `a_new_project_takes_the_terms_from_the_settings`

The four order tests use `Ordered`, a fake engine that logs every render, inpaint and unload
call, and `OrderEar`, a fake transcriber that logs every call. Each test asserts that the last
render call comes before the first transcription call. The autofix test also asserts that the
voice unloads between the last candidate and the first Whisper call.

## Commits

| Commit | Step |
|---|---|
| `5b309ec` | `services::jobs::wait_job` |
| `88f82d3` | Pipeline module and Generate |
| `f15260c` | Retakes |
| `bfeecb9` | Word fixes |
| `bfdad98` | Autofix |
| `81418ed` | State enum |
| `c88c94e` | File split |
| `21e70d9` | C9 fixes and their tests |
| `2268624` | Test-only imports for the cuda-kernels build |

## Tests and build

| Command | Result |
|---|---|
| `scripts\cargo.cmd test` | 820 passed, 0 failed, 43 ignored |
| `scripts\cargo.cmd test -p jeuvoice-app` | 316 passed, 0 failed, 21 ignored |
| `scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels local_engine` | 24 passed, 0 failed, 3 ignored |
| `scripts\cargo.cmd oxide build -- -p jeuvoice-app --release --features cuda-kernels` | exit 0, 2 min 07 s |

The release build time is the incremental build after the last code commit. The exe is
`target\release\jeuvoice-app.exe`.

## Line counts before and after

| File | Before | After |
|---|---:|---:|
| `voice/state.rs` | 3070 | 0 |
| `voice/state/mod.rs` | 0 | 744 |
| `voice/state/actions.rs` | 0 | 993 |
| `voice/state/project.rs` | 0 | 218 |
| `voice/state/fields.rs` | 0 | 218 |
| `voice/state/playback.rs` | 0 | 145 |
| `voice/state/poll.rs` | 0 | 185 |
| `voice/state/workers.rs` | 0 | 388 |
| `voice/pipeline.rs` | 0 | 313 |
| `voice/autofix.rs` | 1568 | 1510 |
| `voice/tests.rs` | 1775 | 2024 |
| `services/jobs.rs` | 0 | 82 |
| `src/state.rs` | 516 | 528 |
| `train/state.rs` | 1328 | 1322 |
| `train/run.rs` | 526 | 520 |
| `train/checkpoints.rs` | 191 | 185 |
| `voice/view.rs` | 1183 | 1184 |
| `voices/state.rs` | 511 | 511 |
| `voice/preset_editor.rs` | 618 | 618 |

No file over 1,200 lines. The largest is `voice/state/actions.rs` at 993.

## Manual check list

Do this once on the release exe with a real voice and a two-paragraph script.

1. **Generate**: paste a script, press Generate. The timeline shows and the takes list has one
   take per paragraph. The status shows the audio length and the render time.
2. **Retake region**: drag a region on the wave, press Retake region. Three takes arrive.
3. **Try 3 more**: press + Try 3 more. Three more takes arrive on the same region.
4. **Use this take**: pick one retake, press Use this take. The timeline changes and the old
   take stays in the list.
5. **Undo / Redo**: press Undo, then Redo. The timeline goes back and forward.
6. **Retake word**: click a word, press Retake word. The paragraph renders again with the
   respell and the word is fixed.
7. **Fix stretch**: click a word, press Fix stretch. The inpaint path runs and the shortest
   take is picked.
8. **Redo word**: click a word, press Redo word. Four inpaint takes arrive, and the take keeps
   its other parts.
9. **Fix bursts**: press Fix bursts. The candidates render, the voice frees, Whisper and the
   detector run, and the picker shows the first word. Press Use this take, Skip and Try 3 more
   in the picker once each. Close the picker. The pick log gets one line per decision when the
   setting is on.
10. **Stop during a render**: press Generate on a long script and press Cancel while it runs.
    The finished parts stay and the status says the render stopped. Do the same with Fix bursts
    and check that the words fixed before the stop stay.
11. **Player bar**: Play, Pause, Resume, Stop, back 5 s, forward 5 s, and the playhead seek.
    The bar follows the sound and a seek while playing keeps playing.

Also check the three C9 fixes:

1. Add a pronunciation entry, press Undo, then Retake word. The entry stays removed and the
   render does not hear it.
2. Pick another preset and press Generate on the same project. `project.json` has the new
   preset name and its guidance and seed.
3. Rename a dictionary entry so its lowercase form matches another row. The edited row stays
   and the other duplicate goes. Press New with a Settings profile that has English terms and
   check that the new project has those terms.

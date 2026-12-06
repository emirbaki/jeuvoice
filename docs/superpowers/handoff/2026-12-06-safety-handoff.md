# Safety fixes from the architecture review: handoff (2026-12-06)

Branch `integration`, worktree `D:\MLProjelerim\jeuvoice-review`. Base `60f8292`. No push, no merge
into `main`. One commit per item, in review order.

## Commits

| Commit | Item |
|---|---|
| `9ee4071` | `docs: add the architecture review of integration` |
| `39735e6` | `fix(pron): keep quote terms out of the pronunciation layer and apply only approved open rows` (S7) |
| `61dc741` | `fix(voice): guard every voice action and queue one pending action as itself` (C1, C3) |
| `5cfda3a` | `fix(project): one save worker per project, an atomic write and a backup on load` (C2) |
| `e223241` | `fix(gpu): catch a panic per worker command and return a model error for a missing tensor` (C4, G1, E4) |

## 1. The red test (S7)

- `plan_parts_pron` now protects the quote terms and the English terms before the pronunciation
  layer. `pronounce::apply_protected` skips every token inside those spans, so the open-list row
  `Last of Us -> last of as` no longer rewrites the text and the quote rule still matches.
  A user dictionary row is protected inside the term too and applies outside it.
- The pronunciation layer applies only approved rows: the user dictionary, `pron_builtin.tsv`,
  the circumflex restore, and rows of `pron_foreign_open.tsv` whose source is `user-review`.
  Rows from ahenk, seslen, chatterbox and the converter are suggestions in the panel
  (`confirmed: false`, the UI already says "Accept").
- Tests: the `mixed` sentence in `crates/jeuvoice-omnivoice/src/parts.rs`, the approved and
  unapproved rows in `crates/jeuvoice-core/src/pronounce.rs`. `crates/jeuvoice-core/data/README.md`
  says which rows apply.

## 2. One voice job at a time (C1, C3)

- One guard, `VoiceTab::is_busy`, also covers `autofixing` and a queued action. Every action
  checks it first: Generate, Retake, Try 3 more, Retake word, Fix stretch, Redo word, Fix burst,
  Fix all bursts, picker Try 3 more. Every Voice button is disabled while a job runs
  (`!s.voices.is_busy() && !s.voice.is_busy()`). A checkpoint/preset test in the Train tab
  refuses while the voice engine is busy.
- `pending_generate` and `pending_autofix` are gone. One `PendingAction` enum holds
  `Generate`, `Retakes`, `Inpaint`, `Autofix` and `AutofixAfterRender`; `App::poll` replays the
  stored action as itself, never as Generate.
- Tests: `a_second_voice_action_while_busy_does_nothing` (two calls, one render) and
  `a_queued_retake_runs_as_a_retake` (the queued action sends one render with
  `paragraphs: Some([0])`).

## 3. Safe project save (C2)

- `jeuvoice_core::project::save` writes a unique temp file in the project folder
  (`.project.json.tmp-<pid>-<n>`), flushes, calls `sync_all`, copies the previous good
  `project.json` to `project.json.bak`, then renames the temp over `project.json`.
- `SaveWorker<T>` in `jeuvoice-core` is one writer thread per project. The newest snapshot wins:
  pending older snapshots are dropped. The Voice tab and the Train tab each own one.
- `load_with_backup` reads `project.json.bak` when `project.json` does not parse and reports it.
  The Voice tab shows "The project file was damaged. JeuVoice opened the backup." The Train tab
  shows the same sentence for `train_project.json`.
- Tests: two quick saves keep the newest and leave the previous file as the backup; the worker
  coalesces three snapshots; a damaged `project.json` opens the backup; the same for
  `train_project.json`; the Voice tab shows the backup notice.

## 4. Panic guard in the GPU workers (C4, G1, E4)

- `local_engine.rs::worker_loop` wraps Load, Render and Inpaint in `catch_unwind`. A panic marks
  the job `Failed` with "The voice engine failed on the graphics card. The card is free; try
  again.", drops the model, clears `holds`, releases the card and keeps the worker alive. Unload
  is guarded the same way.
- `audio_encode.rs::encoder_worker` wraps each encode. A panic drops the encoder model, clears
  `HOLDS` and answers with a plain error. The next message loads the encoder again.
- The three weight getters (`OmniVoiceWeights`, `AudioWeights`, `EncoderWeights`) return
  `Result<&Tensor, TtsError>` with a model error instead of panicking on a name the checkpoint
  lacks.
- Test: `a_panicking_command_fails_the_job_and_frees_the_card` (fake voice panics on part 1; the
  job ends Failed, the card holder is `None`, health says not loaded, and the next load works).

## Tests

- `scripts\cargo.cmd test`: 798 passed, 0 failed. Every default member is green, including
  `jeuvoice-omnivoice --test parts`.
- `scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels local_engine`:
  24 passed, 3 ignored (the real-model tests). The new panic test passes on a fake voice, no GPU
  memory used.
- `scripts\cargo.cmd oxide build -- -p jeuvoice-omnivoice --features cuda-kernels`: clean, so the
  `Result` weight getters compile through the GPU path.

## Release build

```
scripts\cargo.cmd oxide build -- -p jeuvoice-app --release --features cuda-kernels
```

Exe: `D:\MLProjelerim\jeuvoice-review\target\release\jeuvoice-app.exe`.

The first build in this worktree took 12 m 49 s (`Finished release profile`), exit 0. The exe is
43,274,240 bytes, written 2026-12-06 13:21.

## How the user checks it in 4 steps

1. Open the release exe above. In Voice, paste `Joel sabah tünele giriyor. The Last of Us'ta bu
   sahne herkesin aklında kaldı.`, add `The Last of Us` to the English terms, and Generate.
   The spoken part must keep the quoted title.
2. Click Generate twice quickly, then Retake during the first render. Only one job runs; the
   second click does nothing. A Retake queued while the engine starts runs as a retake.
3. In the Pronunciation panel, a word from the open list that is not `user-review` (for example
   `Google`) shows "Accept" and does not change the sound until accepted. An approved row (for
   example `San Francisco`) applies at once.
4. Open a project folder, replace `project.json` with `broken`, and open the project again. The
   app opens the backup and says so in one sentence. `project.json.bak` sits next to the file.

## Left open

- The review items not in this task (S1-S6, C5-C10, G2-G8, E1-E3, E5, E6, D1-D6, P1-P6, T1-T4,
  B1-B6, L1-L5) are untouched.

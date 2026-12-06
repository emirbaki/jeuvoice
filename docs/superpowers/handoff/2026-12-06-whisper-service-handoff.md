# One Whisper service: handoff (2026-12-06)

Branch `whisper-service`, worktree `D:\MLProjelerim\jeuvoice-review`. Base `main` at `060434c`.
No push, no merge, branch unchanged. This fixes C5 of
`docs/architecture-review-2026-12-06.md`.

## What moved

- `services/speech.rs` now holds `WhisperService`: one worker thread, one job queue, one job at
  a time. The cache key is the device and the model path. A request for another device drops the
  old model and loads again. A CPU model no longer serves a GPU request, and the reverse.
- The service owns the model loader. `main.rs` keeps the device choice: the Rust `CudaWhisper`,
  then whisper.cpp on the CPU when the CUDA load fails. `JEUVOICE_CUDA_WHISPER` still works.
- `Deps.whisper` is the one `Arc<WhisperService>`. The Transcribe and Train tabs submit jobs and
  read their own update channels. The Voice tab, the Voices tab and autofix keep
  `Arc<dyn Transcriber>`: that is now a thin client of the service, so the batch shape stayed
  the same (all takes render first, then one transcription pass).
- The two extra `SpeechService` workers are gone, and the direct `transcriber.transcribe` calls
  now wait on the one queue.
- The service is the `Whisper` card family. `CardFamily::busy`, `CardOwner::try_acquire`,
  `CardOwner::others_busy` and `CardOwner::acquire_waiting` let a card switch wait instead of
  fail. A voice load that needs the card pauses the queue, drops the cached model and waits for
  the running job to end. The voice job shows "Waiting for the transcription to finish…".
  A transcription that needs the card during a render retries and shows "Waiting for the voice
  render to finish…" in its file row. A cancelled job drops the model and gives the card back.
- `generate_voice` no longer drops a model under a running transcription. The card owner does the
  handover.
- Progress and cancel work per job. The Transcribe tab still shows the progress and the download
  line.

## Tests

New tests in `services/speech.rs`:

1. `a_gpu_request_after_a_cpu_load_reloads_on_the_gpu`: the loader records the device; two CPU
   jobs load once, a GPU request loads again.
2. `two_callers_run_one_after_the_other`: two threads submit together; the fake transcriber
   records a peak of one call inside.
3. `a_voice_load_during_a_long_transcription_waits_then_loads`: the voice acquire waits at least
   250 ms and then takes the card; the job finishes.
4. `a_gpu_job_waits_for_a_voice_render_then_runs`: the reverse order, with a fake voice family.
5. `a_cancelled_transcription_frees_the_card`: a cancel stops the fake, the model drops and a
   voice acquire succeeds.

Commands on this machine:

- `scripts\cargo.cmd test`: 811 passed, 0 failed, 70 test binaries (all default members).
- `scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels local_engine`:
  24 passed, 0 failed, 3 ignored.
- `scripts\cargo.cmd oxide build -- -p jeuvoice-app --release --features cuda-kernels`:
  exits 0 in 148.3 s with the warm dependency cache. `target\release\jeuvoice-app.exe` is 41.3 MB.

## Check by hand

1. Open Transcribe, drop a long file (five to ten minutes) and let it transcribe.
2. While it runs, open Voice and press Generate. The status says "Waiting for the transcription
   to finish…". It waits, then loads and renders. There is no "did not free the graphics card"
   error after five seconds.
3. Reverse it. Press Generate first, then start a file in Transcribe. The file row says "Waiting
   for the voice render to finish…", then it transcribes.
4. Turn the GPU switch in Settings off and transcribe a file (CPU). Turn it on and transcribe
   again. Settings shows the model loaded on the GPU, so the device change reloaded it.

## Not done

- No push and no merge into `main`. A later task refactors the voice render pipeline; this change
  keeps its calls at the `Transcriber` boundary.

# CI, rustfmt and clippy cleanup: handoff

Date: 2026-12-06
Branch: `ci-clippy`, from `main` at `6db3ae4`. Nothing was pushed or merged.

## Commits

| Commit | What it does |
|---|---|
| `3a3a6be` | Add `rustfmt.toml` and run `cargo fmt --all` once. Format only. |
| `a50102e` | Fix the clippy and dead-code warnings in the default members. |
| `3d1111a` | Type-check the `cuda-kernels` app path and fix its warnings. |
| `234bf56` | Replace the short sleeps in the card and engine timing tests. |
| `1af22e0` | Add `scripts\check-all.cmd`, the one local gate. |
| `71e3a70` | Add `.github/workflows/ci.yml` for the plain crates. |
| `edcbcff` | Fix the README test commands and add the merge checklist. |

Every commit ends with:

```
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
```

## Warning counts

| Stage | Warnings |
|---|---|
| `cargo clippy --all-targets` before, default members | 140 warning messages in the run: 117 in the library builds and 23 more in the test targets. `jeuvoice-omnivoice` had 70, `jeuvoice-app` 31, `jeuvoice-whisper` 9, `jeuvoice-core` 4, `jeuvoice-kaggle` 3. |
| `cargo clippy --all-targets -- -D warnings` after | 0. Exit code 0. |
| `oxide build -- -p jeuvoice-app --features cuda-kernels` before | 5 errors and 5 warnings. |
| The same build after | 0 warnings. Exit code 0. |

The main groups before the fix: 43 needless borrows, 14 `chunks_exact` with a constant size, 9 borrows that the compiler dereferenced at once, 7 collapsible `if`s, 5 complex types, 5 manual `is_multiple_of`, 4 large enum variants, 4 identical `if` blocks, and the rest were dead helpers, unused imports, `too_many_arguments` and small style lints.

## rustfmt

`rustfmt.toml` sets:

```toml
max_width = 140
use_small_heuristics = "Max"
```

I measured the diff for widths 120, 125, 130, 135, 140, 145, 150, 160, 180, 200, 220, 230, 250 and 300, with and without the `Max` small-item setting. With `Max`, 140 changed the fewest lines of the existing tree.

One `cargo fmt --all` at width 140/Max changed **205 files, 4,104 insertions and 3,800 deletions: 7,904 lines**. It is a format-only commit; no logic changed. `cargo fmt --all -- --check` passes.

## Every `#[allow]` added

The tree has 10 new `#[allow]` attributes. Each one has a one-line reason comment in the code.

| Location | Attribute | Reason |
|---|---|---|
| `crates/jeuvoice-app/src/train/run.rs`, `build_bundle_flow` | `clippy::too_many_arguments` | The worker entry point takes its fixed inputs; a struct would only move the argument list. |
| `crates/jeuvoice-app/src/train/target_step.rs`, `card` | `clippy::too_many_arguments` | Eight short display inputs; a struct would only move the argument list. |
| `crates/jeuvoice-app/src/waveform.rs`, `waveform` | `clippy::too_many_arguments` | The view inputs are all display values; grouping them would not shorten the call. |
| `crates/jeuvoice-app/src/voice/autofix.rs`, `AutofixEvent` | `clippy::large_enum_variant` | The `Done` payload is one event per run; boxing would touch every constructor. |
| `crates/jeuvoice-app/src/voice/state/mod.rs`, `VoiceEvent` | `clippy::large_enum_variant` | The large `Preload`/`Done` payloads cross one channel per event; boxing buys nothing. |
| `crates/jeuvoice-app/src/voice/state/mod.rs`, `VoiceState` | `clippy::large_enum_variant` | The `Starting`/`Autofixing` payloads are one-shot state; boxing would complicate every match. |
| `crates/jeuvoice-app/src/voice/state/mod.rs`, `PendingAction` | `clippy::large_enum_variant` | Each variant is one queued action; boxing adds an allocation on every dequeue. |
| `crates/jeuvoice-app/src/services/local_engine.rs`, `LocalEngine::worker` | `dead_code` | The handle detaches the worker on drop; the GPU build never reads it. |
| `crates/jeuvoice-app/src/services/local_engine.rs`, `LocalEngine::holds` | `dead_code` | The flag is shared with the worker; the GPU build reads the worker's copy. |
| `crates/jeuvoice-app/src/services/local_engine.rs`, `LocalEngine::warm_up` | `dead_code` | The flag is shared with the worker; the GPU build reads the worker's copy. |

No behavior changed. Where a fix could have changed behavior, the code keeps the old behavior:

- `model_download.rs` now writes `.truncate(false)`, which is what the old `create(true).write(true)` did. The file is truncated only when the server restarts the body.
- `manifest.rs` `round_half_even` is the same rule, written as one condition.
- `datasets.rs` turns the outer `match` into `if let`; a failed call still waits and polls again.

Dead helpers that only tests used are now `#[cfg(test)]` or `#[cfg(any(feature = "cuda-kernels", test))]`:

- `CardOwner::acquire` (`cfg(any(feature = "cuda-kernels", test))`; the GPU engine and the card tests use it).
- `free_ram_gb` (the GPU engine and the tests use it).
- `Player::gain`, `TranscribeTab::player`.
- `decode::guided_peak`, `decode::sample_row`.
- `decode::Rng`, `rng_for` (the GPU decode and the tests use them).
- `Downloads::with_hub`, `LocalEngine::set_warm_up`, `LocalEngine::load_now`.
- `no_voice_engine` (the plain build and the tests use it).

`lang::count` had no caller at all and was removed.

## The GPU path (B2)

`cargo oxide` in this pin has no `clippy` and no `check` subcommand. The exact command that works is:

```
scripts\cargo.cmd oxide build -- -p jeuvoice-app --features cuda-kernels
```

It builds the app and the `cuda-kernels` code through the cuda-oxide backend, so it type-checks the release-only path. Before the fix it failed on five `CardOwner::acquire` calls in `clone_prompt.rs` and `local_engine.rs`, because the method was hidden behind `#[cfg(test)]`. The method is now `#[cfg(any(feature = "cuda-kernels", test))]`. It also found 5 warnings: a dead `sample_row`, a dead assignment to `loaded_with`, an unused `no_voice_engine`, an unused `Downloads::with_hub`, and unused test-only methods and fields. All are fixed or gated, and the build now prints no warnings.

The release gate also passes:

```
scripts\cargo.cmd oxide build -- -p jeuvoice-app --release --features cuda-kernels
```

Last run: exit code 0, `Finished release profile in 3m 33s`, 3.7 minutes of wall time.

## Flaky timing tests (T4)

The review names tests in `services/card.rs` and a `SlowDrop` test in `main.rs`. This tree has no `SlowDrop` test. The matching tests are:

- `services/card.rs` `holder_answers_while_an_acquire_waits_for_an_unload`: the unload now blocks on a channel. The test waits for the "unload started" signal, runs `holder()` in its own thread, and waits on a done channel with a 5 second limit. No 50 ms sleep and no 100 ms assert.
- `services/card.rs` `a_family_registers_while_an_acquire_waits`: the same channel and barrier shape.
- `services/local_engine.rs` `a_busy_voice_refuses_to_unload_at_once`: the fake voice sends a "render started" signal, so the test does not poll every 2 ms. The 1 second limit on `acquire` stays; this is the non-blocking check.
- `services/local_engine.rs` `a_dropped_engine_frees_its_card_slot` (the closest test to the old `SlowDrop`): the limit is now 10 seconds instead of 2.
- `services/card.rs` `the_owner_waits_for_a_slow_family` stays as the one wait-loop timing test. The family frees the card after 150 ms and the assert needs at least 120 ms, so the old 5 ms slack is now 30 ms.

The timing subset passed 9 of 9 tests with `--test-threads=1`.

## The local gate

```
scripts\check-all.cmd
```

Stages, in order, each one printed by name:

1. `rustfmt check`: `scripts\cargo.cmd fmt --all -- --check`.
2. `clippy, default members, warnings are errors`: `scripts\cargo.cmd clippy --all-targets -- -D warnings`.
3. `plain tests, default members`: `scripts\cargo.cmd test`.
4. `oxide build, jeuvoice-app with cuda-kernels`: `scripts\cargo.cmd oxide build -- -p jeuvoice-app --features cuda-kernels`.
5. `oxide test, jeuvoice-gpu`: `scripts\cargo.cmd oxide test -- -p jeuvoice-gpu`.
6. `oxide test, jeuvoice-whisper with cuda-kernels`: `scripts\cargo.cmd oxide test -- -p jeuvoice-whisper --features cuda-kernels`.

The script stops at the first failure with exit code 1. It looks for the same GPU tools as `scripts\cargo.cmd oxide`: `cargo-oxide`, CUDA 13, `libclang.dll` and the vcpkg `ffi.lib`. If one is missing, stages 4 to 6 print `SKIP` and the script still passes.

Last full run: all six stages passed, exit code 0, 9.75 minutes of wall time.

## GitHub Actions

`.github/workflows/ci.yml` runs on `windows-latest` on every push to `main` and on every pull request.

What it installs and why:

| Step | Why |
|---|---|
| `actions/checkout@v4` | Get the branch. |
| `ilammy/msvc-dev-cmd@v1` (x64) | Put `cl.exe` and the MSVC `INCLUDE` folders in the environment. `whisper-rs-sys` builds whisper.cpp with CMake and MSVC, and bindgen needs the MSVC headers. |
| `actions-rust-lang/setup-rust-toolchain@v1` | Read the channel and the components from `rust-toolchain.toml` (1.99.1). `rustflags: ""` stops the action from adding its own `-D warnings` to the test build. |
| `lukka/get-cmake@latest` | Install CMake and Ninja for the whisper.cpp build. The runner image has CMake, but this pins a known pair. |
| `KyleMayes/install-llvm-action@v2`, version 18.1.8 | Install a known `libclang.dll` for bindgen, so a runner image change cannot move it. |
| The `pwsh` step | Set `LIBCLANG_PATH` and `BINDGEN_EXTRA_CLANG_ARGS=--target=x86_64-pc-windows-msvc -isystem <each INCLUDE folder>`. This mirrors `scripts\cargo.cmd`. Without it, a local plain `cargo` picks the MinGW headers; I reproduced that failure on this machine. |
| `Swatinem/rust-cache@v2` | Cache the cargo registry and `target`. |

The gates are `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings` and `cargo test`. `cargo test` uses the default members and does not add `--workspace`, because `--workspace` pulls in `jeuvoice-gpu`, which needs the cuda-oxide backend.

I could not run the workflow. I parsed the YAML with PyYAML, checked every cargo command against the local tools through `scripts\check-all.cmd`, and ran `cargo fmt --all -- --check`. The hosted runner itself was not tested.

## README (B4)

The README now gives:

- `scripts\cargo.cmd test` for the plain crates.
- `scripts\cargo.cmd oxide test -- -p jeuvoice-gpu` and `scripts\cargo.cmd oxide test -- -p jeuvoice-whisper --features cuda-kernels` for the GPU tests.
- `scripts\check-all.cmd` for everything.
- A short "Before you merge" checklist.
- The toolchain line points at the pin in `rust-toolchain.toml`, not "stable".

## Not covered

There is no GPU job in GitHub Actions. A hosted runner has no CUDA card, so the `cuda-kernels` build, the 149 `jeuvoice-gpu` kernel tests and the whisper CUDA tests are only in `scripts\check-all.cmd`.

A self-hosted runner job would look like this. It is not in the workflow.

```yaml
  gpu:
    name: GPU (self-hosted, CUDA)
    runs-on: [self-hosted, windows, cuda]
    needs: plain
    steps:
      - uses: actions/checkout@v4
      - uses: Swatinem/rust-cache@v2
      - name: Build the app with cuda-kernels
        run: scripts\cargo.cmd oxide build -- -p jeuvoice-app --release --features cuda-kernels
      - name: Run the kernel tests
        run: scripts\cargo.cmd oxide test -- -p jeuvoice-gpu
      - name: Run the Whisper CUDA tests
        run: scripts\cargo.cmd oxide test -- -p jeuvoice-whisper --features cuda-kernels
```

That machine needs Windows, an NVIDIA card with a driver and at least 4 GB of video memory, CUDA 13, LLVM, vcpkg with libffi, `cargo-oxide` and the pinned Rust 1.99.1. Run one GPU suite at a time: two at once can run out of the 4 GB.

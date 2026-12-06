//! App services: one Whisper worker, one sound player and the voice engine.
//!
//! The Transcribe tab (Plan 1) and the Voice tab (Plan 2) share these instead of
//! each owning a worker, a player and an engine client.

pub mod card;
pub mod clone_prompt;
pub mod engine;
pub mod engine_api;
pub mod gpu;
pub mod jobs;
#[cfg(feature = "cuda-kernels")]
pub mod local_engine;
pub mod mem;
pub mod models;
pub mod player;
pub mod prep_jobs;
pub mod speech;

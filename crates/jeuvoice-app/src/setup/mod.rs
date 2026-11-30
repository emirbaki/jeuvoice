//! First-start check: the free space, the graphics card and the base voice model, on a
//! worker.
//!
//! The voice runs in the app since Phase 5, so setup installs nothing. It writes the model
//! into the Hugging Face cache. A build without the GPU kernels says that it has no voice
//! engine. The Transcribe tab stays usable throughout; Voice and Train wait.
//! `steps::run` takes a [`state::CommandRunner`] and a [`state::ModelSetup`] so tests use a
//! fake; the app passes [`state::OsRunner`] and the HTTPS hub.

pub mod state;
pub mod steps;
pub mod view;

#[cfg(test)]
mod tests;

pub use state::{SetupDriver, SetupState, SetupStep};

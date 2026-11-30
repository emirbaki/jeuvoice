//! First-start check: the free space and the graphics card, on a worker.
//!
//! The voice runs in the app since Phase 5, so setup installs nothing. A build
//! without the GPU kernels says that it has no voice engine. The Transcribe tab
//! stays usable throughout; Voice and Train wait.
//! `steps::run` takes a [`state::CommandRunner`] so tests use a fake; the app
//! passes [`state::OsRunner`].

pub mod state;
pub mod steps;
pub mod view;

#[cfg(test)]
mod tests;

pub use state::{SetupDriver, SetupState, SetupStep};

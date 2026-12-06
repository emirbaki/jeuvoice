//! One wait loop for engine jobs.
//!
//! The voice flows, the preset editor, the Voices tab and the train tab all wait for an
//! engine job the same way: poll the job table, ignore a truncated read, stop at the first
//! terminal state, and give up on a timeout. They differ only in the timeout and in the plain
//! message of a failure, so the loop lives here once.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::services::engine_api::{EngineApi, JobId, JobState, JobStatus};

/// How a waited engine job ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JobEnd {
    Done,
    Cancelled,
    Failed,
}

/// Why the loop stopped without a terminal job state.
enum WaitEnd {
    /// Five job reads in a row failed.
    ReadError,
    Timeout,
}

/// Poll `job` until it ends, the timeout passes, or the job table cannot be read.
///
/// A truncated read must not fail a minutes-long job, so the loop counts read errors and
/// gives up after five. `timeout` of `None` waits until the job ends.
fn wait_for(api: &Arc<dyn EngineApi>, job: &JobId, timeout: Option<Duration>) -> Result<JobStatus, WaitEnd> {
    let start = Instant::now();
    let mut read_errors = 0;
    loop {
        match api.job(job) {
            Ok(s) => {
                read_errors = 0;
                if matches!(s.state, JobState::Done | JobState::Cancelled | JobState::Failed) {
                    return Ok(s);
                }
            }
            Err(_) => {
                read_errors += 1;
                if read_errors >= 5 {
                    return Err(WaitEnd::ReadError);
                }
            }
        }
        if let Some(limit) = timeout
            && start.elapsed() >= limit
        {
            return Err(WaitEnd::Timeout);
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// Wait for an engine job and say how it ended.
pub(crate) fn wait_job(api: &Arc<dyn EngineApi>, job: &JobId, timeout: Duration) -> JobEnd {
    match wait_for(api, job, Some(timeout)) {
        Ok(s) => match s.state {
            JobState::Done => JobEnd::Done,
            JobState::Cancelled => JobEnd::Cancelled,
            _ => JobEnd::Failed,
        },
        Err(_) => JobEnd::Failed,
    }
}

/// Wait for an engine job with the plain messages the caller shows. The engine's own error
/// text wins when it has one; `failed` is the fallback for a failure, a timeout or a read
/// error, and `stopped` is the text of a cancelled job.
pub(crate) fn wait_status_with(
    api: &Arc<dyn EngineApi>,
    job: &JobId,
    failed: String,
    stopped: String,
) -> Result<JobStatus, String> {
    match wait_for(api, job, None) {
        Ok(s) => match s.state {
            JobState::Done => Ok(s),
            JobState::Cancelled => Err(stopped),
            _ => Err(s.error.unwrap_or(failed)),
        },
        Err(WaitEnd::ReadError) => Err(failed),
        Err(WaitEnd::Timeout) => Err(failed),
    }
}

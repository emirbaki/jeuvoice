//! The free physical memory of the machine, for the host copy of the voice weights.
//!
//! The host copy is about 1.3 GB. The app keeps it only when the machine has room: a low-memory
//! laptop must not swap or fail a render to save a reload.

/// The free physical memory in gigabytes, or `None` when the platform cannot say.
#[cfg(any(feature = "cuda-kernels", test))]
#[cfg(windows)]
pub fn free_ram_gb() -> Option<f64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: the struct is plain old data, its length is set as the API wants, and the call
    // writes only inside it.
    unsafe {
        let mut status: MEMORYSTATUSEX = std::mem::zeroed();
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut status) == 0 {
            return None;
        }
        Some(status.ullAvailPhys as f64 / (1024.0 * 1024.0 * 1024.0))
    }
}

#[cfg(any(feature = "cuda-kernels", test))]
#[cfg(not(windows))]
pub fn free_ram_gb() -> Option<f64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_free_memory_reads_a_sane_value() {
        if let Some(gb) = free_ram_gb() {
            assert!((0.0..10_000.0).contains(&gb), "free RAM {gb} GB");
        }
    }
}

//! Process identity (`pid` + process start time) on macOS.
//!
//! A PID alone can be recycled by the kernel; pairing it with the process
//! creation timestamp from Darwin's `proc_pidinfo(PROC_PIDTBSDINFO)` pins a
//! specific process instance for Private-mode capture and Accessibility reads.
//! On non-macOS hosts, the FFI lookup cleanly returns `UnsupportedOnPlatform`.

use std::fmt;

use freefall_client_core::privacy::{ProcessProbe, TargetBinding};
use serde::{Deserialize, Serialize};

/// Errors returned when querying OS process identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProcError {
    /// Darwin `proc_pidinfo` is only available on macOS.
    UnsupportedOnPlatform,
    /// Process with the given PID was not found or has exited.
    NotFound(u32),
    /// System call failed with an unexpected return code.
    SystemError(i32),
}

impl fmt::Display for ProcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProcError::UnsupportedOnPlatform => write!(f, "Darwin proc_pidinfo is unsupported on this platform"),
            ProcError::NotFound(pid) => write!(f, "process {pid} not found"),
            ProcError::SystemError(code) => write!(f, "proc_pidinfo failed with code {code}"),
        }
    }
}

impl std::error::Error for ProcError {}

/// Verified process identity (`pid` + microsecond start timestamp).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProcessIdentity {
    pub pid: u32,
    /// Process start time in microseconds since the Unix epoch.
    pub start_time: u64,
}

impl ProcessIdentity {
    pub fn to_binding(self) -> TargetBinding {
        TargetBinding {
            pid: self.pid,
            start_time: self.start_time,
        }
    }

    pub fn from_binding(binding: TargetBinding) -> Self {
        Self {
            pid: binding.pid,
            start_time: binding.start_time,
        }
    }
}

/// Combine Darwin `pbi_start_tvsec` and `pbi_start_tvusec` into a monotonic
/// microsecond start timestamp.
pub fn combine_start_time(tvsec: u64, tvusec: u64) -> u64 {
    tvsec.saturating_mul(1_000_000).saturating_add(tvusec)
}

#[cfg(target_os = "macos")]
mod darwin {
    use super::{ProcError, combine_start_time};
    use std::ffi::c_void;

    const PROC_PIDTBSDINFO: i32 = 3;
    const MAXCOMLEN: usize = 16;

    /// Layout of `struct proc_bsdinfo` from `<sys/proc_info.h>` on Darwin.
    #[repr(C)]
    struct ProcBsdInfo {
        pbi_flags: u32,
        pbi_status: u32,
        pbi_xstatus: u32,
        pbi_pid: u32,
        pbi_ppid: u32,
        pbi_uid: u32,
        pbi_gid: u32,
        pbi_ruid: u32,
        pbi_rgid: u32,
        pbi_svuid: u32,
        pbi_svgid: u32,
        rfu_1: u32,
        pbi_comm: [u8; MAXCOMLEN],
        pbi_name: [u8; 2 * MAXCOMLEN],
        pbi_nfiles: u32,
        pbi_pgid: u32,
        pbi_pjobc: u32,
        e_tdev: u32,
        e_tpgid: u32,
        pbi_nice: i32,
        pbi_start_tvsec: u64,
        pbi_start_tvusec: u64,
    }

    unsafe extern "C" {
        fn proc_pidinfo(pid: i32, flavor: i32, arg: u64, buffer: *mut c_void, buffersize: i32) -> i32;
    }

    pub fn start_time(pid: u32) -> Result<u64, ProcError> {
        let mut info = std::mem::MaybeUninit::<ProcBsdInfo>::zeroed();
        let size = std::mem::size_of::<ProcBsdInfo>() as i32;
        let ret = unsafe {
            proc_pidinfo(
                pid as i32,
                PROC_PIDTBSDINFO,
                0,
                info.as_mut_ptr().cast::<c_void>(),
                size,
            )
        };
        if ret == 0 {
            return Err(ProcError::NotFound(pid));
        }
        if ret < size {
            return Err(ProcError::SystemError(ret));
        }
        let info = unsafe { info.assume_init() };
        Ok(combine_start_time(info.pbi_start_tvsec, info.pbi_start_tvusec))
    }
}

/// Query the OS for the process start time of `pid`.
///
/// On macOS this invokes Darwin's `proc_pidinfo(PROC_PIDTBSDINFO)`.
/// On non-macOS targets it returns `Err(ProcError::UnsupportedOnPlatform)`.
pub fn query_start_time(pid: u32) -> Result<u64, ProcError> {
    #[cfg(target_os = "macos")]
    {
        darwin::start_time(pid)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = pid;
        Err(ProcError::UnsupportedOnPlatform)
    }
}

/// Query full `ProcessIdentity` (`pid` + start time) for `pid`.
pub fn query_identity(pid: u32) -> Result<ProcessIdentity, ProcError> {
    let start_time = query_start_time(pid)?;
    Ok(ProcessIdentity { pid, start_time })
}

/// `freefall_client_core::privacy::ProcessProbe` backed by Darwin `proc_pidinfo`.
#[derive(Debug, Default, Clone, Copy)]
pub struct DarwinProcessProbe;

impl ProcessProbe for DarwinProcessProbe {
    fn start_time(&self, pid: u32) -> Option<u64> {
        query_start_time(pid).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combines_seconds_and_microseconds_without_overflow() {
        assert_eq!(combine_start_time(1_700_000_000, 123_456), 1_700_000_000_123_456);
        assert_eq!(combine_start_time(u64::MAX, 999), u64::MAX);
    }

    #[test]
    fn identity_roundtrips_with_target_binding() {
        let id = ProcessIdentity {
            pid: 4242,
            start_time: 99_001,
        };
        let binding = id.to_binding();
        assert_eq!(binding, TargetBinding { pid: 4242, start_time: 99_001 });
        assert_eq!(ProcessIdentity::from_binding(binding), id);
    }

    #[test]
    fn non_macos_stub_returns_unsupported_on_platform() {
        #[cfg(not(target_os = "macos"))]
        {
            assert_eq!(query_start_time(1), Err(ProcError::UnsupportedOnPlatform));
            assert_eq!(query_identity(1), Err(ProcError::UnsupportedOnPlatform));
            assert_eq!(DarwinProcessProbe.start_time(1), None);
        }
    }
}

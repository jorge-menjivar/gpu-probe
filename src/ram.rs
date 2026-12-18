// SPDX-License-Identifier: Apache-2.0
//! One process's ordinary memory, from `/proc/<pid>/status` on Linux,
//! the footprint on macOS, and the private working set on Windows. The
//! counterpart of the GPU figure, and deliberately free of it: see
//! [`process_ram`](crate::process_ram) for how the two relate.

/// Private memory in a `/proc/<pid>/status` file: anonymous pages in RAM plus
/// those swapped out.
///
/// File-backed pages are left out. They are mostly program code and mapped
/// files, which the kernel can drop and read back. `None` when either line is
/// missing, as for a kernel thread or a process that has exited but not been
/// reaped.
#[allow(dead_code)] // used on Linux + in tests; unused on other targets
fn parse_private(status: &str) -> Option<u64> {
    let field = |name: &str| -> Option<u64> {
        let (_, value) = status
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(key, _)| *key == name)?;
        let kib: u64 = value.trim().strip_suffix("kB")?.trim().parse().ok()?;
        kib.checked_mul(1024)
    };
    field("RssAnon")?.checked_add(field("VmSwap")?)
}

#[cfg(target_os = "linux")]
pub(crate) fn process_ram(pid: u32) -> Option<u64> {
    match std::fs::read_to_string(format!("/proc/{pid}/status")) {
        Ok(status) => parse_private(&status),
        // Not running, so it holds nothing: the same answer the GPU call gives.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Some(0),
        Err(_) => None,
    }
}

/// The footprint less its graphics part, so the two calls never overlap.
#[cfg(target_os = "macos")]
pub(crate) fn process_ram(pid: u32) -> Option<u64> {
    crate::darwin::task_memory(pid).map(|memory| memory.ram)
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;

    /// `PROCESS_MEMORY_COUNTERS_EX2`.
    #[repr(C)]
    #[derive(Default)]
    pub struct MemoryCounters {
        pub size: u32,
        pub page_faults: u32,
        pub working_set_and_quotas: [usize; 8],
        pub private_usage: usize,
        pub private_working_set: usize,
        pub shared_commit: u64,
    }

    pub const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    /// What `OpenProcess` reports when no process has the ID.
    pub const ERROR_INVALID_PARAMETER: i32 = 87;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        pub fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut MemoryCounters,
            size: u32,
        ) -> i32;
        pub fn CloseHandle(handle: *mut c_void) -> i32;
    }
}

/// The private working set. Not the larger `PrivateUsage`: that is commit
/// charge, which grows with GPU allocations too and so would overlap the GPU
/// figure.
#[cfg(windows)]
pub(crate) fn process_ram(pid: u32) -> Option<u64> {
    // The idle process can't be opened, and fails as if it didn't exist.
    if pid == 0 {
        return None;
    }
    // SAFETY: takes no pointers; a failure is a null handle.
    let process = unsafe { sys::OpenProcess(sys::PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if process.is_null() {
        let gone = std::io::Error::last_os_error().raw_os_error();
        return (gone == Some(sys::ERROR_INVALID_PARAMETER)).then_some(0);
    }
    let size = u32::try_from(size_of::<sys::MemoryCounters>()).ok()?;
    let mut counters = sys::MemoryCounters {
        size,
        ..Default::default()
    };
    // SAFETY: `process` is an open handle, closed exactly once, and `counters`
    // is writable for `size` bytes. A Windows too old for this struct rejects
    // its size and the call fails.
    let read = unsafe {
        let read = sys::K32GetProcessMemoryInfo(process, &raw mut counters, size);
        sys::CloseHandle(process);
        read
    };
    (read != 0).then_some(counters.private_working_set as u64)
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
pub(crate) fn process_ram(_pid: u32) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_private_and_swapped_but_not_file_pages() {
        let status = "Name:\tqasr\nState:\tS (sleeping)\nVmRSS:\t  410364 kB\n\
            RssAnon:\t  318968 kB\nRssFile:\t   91396 kB\nRssShmem:\t       0 kB\n\
            VmSwap:\t    1024 kB\n";
        assert_eq!(parse_private(status), Some((318_968 + 1024) * 1024));
    }

    #[test]
    fn missing_or_malformed_lines_are_unknown() {
        let kernel_thread = "Name:\tkthreadd\nState:\tS (sleeping)\n";
        assert_eq!(parse_private(kernel_thread), None);
        assert_eq!(parse_private("RssAnon:\t12 kB\n"), None, "no swap line");
        assert_eq!(parse_private("RssAnon:\t12\nVmSwap:\t0 kB\n"), None);
        assert_eq!(parse_private("RssAnon:\tx kB\nVmSwap:\t0 kB\n"), None);
        assert_eq!(parse_private(""), None);
    }
}

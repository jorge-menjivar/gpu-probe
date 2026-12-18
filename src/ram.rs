// SPDX-License-Identifier: Apache-2.0
//! One process's ordinary memory, from `/proc/<pid>/status` on Linux and
//! the process's footprint on macOS. The counterpart of the GPU figure, and deliberately free of it: see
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

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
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

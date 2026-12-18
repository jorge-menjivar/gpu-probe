// SPDX-License-Identifier: Apache-2.0
//! One process's memory on macOS, from the kernel's own accounting:
//! `task_info(TASK_VM_INFO)`, declared in the SDK's `mach/task_info.h`.
//!
//! The kernel keeps a *footprint* per process, the figure Activity Monitor
//! shows as "Memory", and tags the part of it that belongs to graphics. On
//! Apple Silicon both come out of one pool, so the footprint splits cleanly:
//! the tagged part is GPU memory and the rest is RAM. One reading supplies both
//! figures, and added together they give the footprint back.

/// A process's footprint, split by what it is for.
#[allow(dead_code)] // used on macOS + in tests; unused on other targets
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TaskMemory {
    /// Graphics memory, including pages the kernel has compressed.
    pub graphics: u64,
    /// Everything else in the footprint.
    pub ram: u64,
}

/// Split a footprint. The kernel's balances are signed; a negative one, or a
/// graphics part larger than the whole, is not a usable reading.
#[allow(dead_code)] // used on macOS + in tests; unused on other targets
fn split(footprint: u64, graphics: i64, graphics_compressed: i64) -> Option<TaskMemory> {
    let graphics = u64::try_from(graphics)
        .ok()?
        .checked_add(u64::try_from(graphics_compressed).ok()?)?;
    Some(TaskMemory {
        graphics,
        ram: footprint.checked_sub(graphics)?,
    })
}

#[cfg(target_os = "macos")]
mod sys {
    use std::ffi::{c_char, c_int, c_void};

    pub const KERN_SUCCESS: c_int = 0;
    pub const TASK_VM_INFO: u32 = 22;

    /// `task_vm_info` up to revision 3, which added the per-tag ledgers. The
    /// kernel fills whole revisions up to the size it is given, so later fields
    /// are simply not asked for.
    #[repr(C)]
    #[derive(Default)]
    pub struct TaskVmInfo {
        pub virtual_size: u64,
        pub region_count: i32,
        pub page_size: i32,
        pub resident_to_compressed: [u64; 16],
        pub phys_footprint: u64,
        pub address_range: [u64; 2],
        pub peak_purgeable_network_media: [i64; 13],
        pub graphics_footprint: i64,
        pub graphics_footprint_compressed: i64,
        pub graphics_nofootprint: [i64; 2],
        pub neural: [i64; 4],
    }

    /// `TASK_VM_INFO_REV3_COUNT`: the struct's size in 32-bit words.
    pub const TASK_VM_INFO_REV3_COUNT: u32 = 84;
    const _: () = assert!(size_of::<TaskVmInfo>() == TASK_VM_INFO_REV3_COUNT as usize * 4);

    unsafe extern "C" {
        pub static mach_task_self_: u32;
        pub fn task_name_for_pid(target: u32, pid: c_int, name: *mut u32) -> c_int;
        pub fn task_info(task: u32, flavor: u32, info: *mut i32, count: *mut u32) -> c_int;
        pub fn mach_port_deallocate(task: u32, name: u32) -> c_int;
        pub fn kill(pid: c_int, signal: c_int) -> c_int;
        pub fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
    }
}

/// True when no process has this ID. A process that exists but belongs to
/// someone else fails with a permission error instead.
#[cfg(target_os = "macos")]
fn is_gone(pid: i32) -> bool {
    const ESRCH: i32 = 3;
    // SAFETY: signal 0 sends nothing; it only checks that the target exists.
    let result = unsafe { sys::kill(pid, 0) };
    result == -1 && std::io::Error::last_os_error().raw_os_error() == Some(ESRCH)
}

/// Read a process's memory. `None` when the kernel refuses, normally because
/// the process belongs to another user. One that isn't running holds nothing.
#[cfg(target_os = "macos")]
pub(crate) fn task_memory(pid: u32) -> Option<TaskMemory> {
    const NOTHING: TaskMemory = TaskMemory {
        graphics: 0,
        ram: 0,
    };
    // Zero and negative IDs address process groups in `kill`, and 0 is the
    // kernel itself, which can't be read.
    let Some(pid) = i32::try_from(pid).ok() else {
        return Some(NOTHING);
    };
    if pid == 0 {
        return None;
    }

    let mut task = 0;
    // SAFETY: `task` is a valid out-pointer, and `mach_task_self_` is this
    // process's own port, set up before `main`.
    let found = unsafe { sys::task_name_for_pid(sys::mach_task_self_, pid, &raw mut task) };
    if found != sys::KERN_SUCCESS {
        return is_gone(pid).then_some(NOTHING);
    }

    let mut info = sys::TaskVmInfo::default();
    let mut count = sys::TASK_VM_INFO_REV3_COUNT;
    // SAFETY: `info` is `count` 32-bit words long, checked at compile time, and
    // every bit pattern is valid for its integer fields. The port was just
    // returned to us, and is released exactly once; without that, a caller on a
    // timer would pile up references to it.
    let read = unsafe {
        let read = sys::task_info(
            task,
            sys::TASK_VM_INFO,
            (&raw mut info).cast(),
            &raw mut count,
        );
        sys::mach_port_deallocate(sys::mach_task_self_, task);
        read
    };
    // A kernel too old for the graphics ledgers reports a smaller count and
    // leaves them at zero, which must not pass for "no GPU memory".
    if read != sys::KERN_SUCCESS || count < sys::TASK_VM_INFO_REV3_COUNT {
        return None;
    }
    split(
        info.phys_footprint,
        info.graphics_footprint,
        info.graphics_footprint_compressed,
    )
}

/// The chip's name, e.g. `Apple M2`, or `None` on an Intel Mac.
#[cfg(target_os = "macos")]
fn apple_chip() -> Option<String> {
    let mut buffer = [0u8; 128];
    let mut len = buffer.len();
    // SAFETY: `buffer` is writable for `len` bytes, the name is NUL-terminated,
    // and a null `new` with length 0 makes this a read.
    let result = unsafe {
        sys::sysctlbyname(
            c"machdep.cpu.brand_string".as_ptr(),
            buffer.as_mut_ptr().cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if result != 0 {
        return None;
    }
    let name = std::ffi::CStr::from_bytes_until_nul(buffer.get(..len)?).ok()?;
    let name = name.to_str().ok()?.trim();
    name.starts_with("Apple").then(|| name.to_string())
}

/// Memory process `pid` holds on an Apple GPU. Empty on an Intel Mac, where
/// graphics memory may be on a separate card the footprint knows nothing about.
#[cfg(target_os = "macos")]
pub(crate) fn process_gpu_memory(pid: u32) -> Vec<crate::GpuMemoryUse> {
    let Some(name) = apple_chip() else {
        return Vec::new();
    };
    vec![crate::GpuMemoryUse {
        name,
        vendor: crate::Vendor::Apple,
        pci_bus_id: None,
        used_bytes: task_memory(pid).map(|memory| memory.graphics),
    }]
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn process_gpu_memory(_pid: u32) -> Vec<crate::GpuMemoryUse> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footprint_splits_into_graphics_and_the_rest() {
        let memory = split(1000, 600, 50);
        assert_eq!(
            memory,
            Some(TaskMemory {
                graphics: 650,
                ram: 350,
            }),
        );
        assert_eq!(
            split(1000, 0, 0).map(|m| (m.graphics, m.ram)),
            Some((0, 1000))
        );
    }

    #[test]
    fn unusable_balances_are_unknown() {
        assert_eq!(split(1000, -1, 0), None);
        assert_eq!(split(1000, 0, -1), None);
        assert_eq!(split(1000, 900, 200), None, "more graphics than footprint");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn reads_this_process_and_refuses_others() {
        let own = task_memory(std::process::id()).expect("a process can read itself");
        assert!(own.ram > 0);
        let gone = task_memory(u32::MAX).expect("a process that isn't running");
        assert_eq!((gone.graphics, gone.ram), (0, 0));
        // launchd is root's: unknown unless the tests themselves run as root.
        assert!(task_memory(1).is_none_or(|memory| memory.ram > 0));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn polling_does_not_pile_up_port_references() {
        // A port holds at most 65,535 references, so leaking one per call makes
        // the read fail before this loop ends.
        for call in 0..70_000 {
            assert!(task_memory(std::process::id()).is_some(), "call {call}");
        }
    }
}

// SPDX-License-Identifier: Apache-2.0
//! NVIDIA detection via NVML (`libnvidia-ml`), loaded at runtime from the
//! installed driver. The CUDA toolkit is **not** required and nothing links at
//! build time — `nvml-wrapper` `dlopen`s the library lazily, so a host without
//! an NVIDIA driver simply yields no GPUs.
//!
//! Gated behind the default `nvidia` feature; build with
//! `default-features = false` to drop the `nvml-wrapper` dependency entirely.

#[cfg(feature = "nvidia")]
use crate::{
    ArchTarget, ComputeCapability, CudaHost, CudaVersion, GpuInfo, GpuProcessMemory, Vendor,
};
#[cfg(feature = "nvidia")]
use nvml_wrapper::{
    Nvml, enums::device::UsedGpuMemory, error::NvmlError, struct_wrappers::device::ProcessInfo,
};
#[cfg(feature = "nvidia")]
use std::sync::OnceLock;

/// The process-wide NVML handle.
///
/// NVML is initialized at most once and **never shut down**. This is
/// deliberate, not an oversight: cycling `nvmlInit`/`nvmlShutdown` permanently
/// costs one file descriptor per cycle (an `eventfd` that shutdown does not
/// return), so a caller polling [`detect`](crate::detect) on a timer exhausts
/// its fd table and can no longer `accept()` connections. Holding one handle is
/// flat across calls, and queries against it still return live values — so
/// `memory_info()` readouts stay current.
///
/// Do not add a shutdown or make this handle droppable.
#[cfg(feature = "nvidia")]
static NVML: OnceLock<Nvml> = OnceLock::new();

/// The shared NVML handle, initializing it on first use.
///
/// Only *success* is cached. A failed init allocates no file descriptors, so
/// retrying costs nothing but a failed `dlopen`; caching the failure instead
/// would mean a host whose driver loads after the first call — or a daemon that
/// starts before the driver is up — reports "no NVIDIA GPU" until it restarts.
#[cfg(feature = "nvidia")]
fn nvml() -> Option<&'static Nvml> {
    if let Some(nvml) = NVML.get() {
        return Some(nvml);
    }
    let nvml = Nvml::init().ok()?;
    // A concurrent first call may have won the race, in which case our handle
    // is dropped here and theirs is returned. `nvmlInit`/`nvmlShutdown` are
    // reference counted, so the winner's handle stays valid. This costs one fd,
    // once, and only when two threads make the very first call simultaneously.
    Some(NVML.get_or_init(|| nvml))
}

/// Read a device's compute capability, rejecting values NVML shouldn't produce.
///
/// NVML reports these as signed and a misbehaving driver can return negatives.
/// Reject them here rather than casting them into huge unsigned values and
/// making every caller re-derive the check.
#[cfg(feature = "nvidia")]
fn device_compute_capability(device: &nvml_wrapper::Device<'_>) -> Option<ComputeCapability> {
    let capability = device.cuda_compute_capability().ok()?;
    Some(ComputeCapability {
        major: u32::try_from(capability.major).ok()?,
        minor: u32::try_from(capability.minor).ok()?,
    })
}

#[cfg(feature = "nvidia")]
pub(crate) fn detect() -> Vec<GpuInfo> {
    let Some(nvml) = nvml() else {
        return Vec::new();
    };
    let Ok(count) = nvml.device_count() else {
        return Vec::new();
    };
    let mut gpus = Vec::new();
    for index in 0..count {
        let Ok(device) = nvml.device_by_index(index) else {
            continue;
        };
        let Ok(memory) = device.memory_info() else {
            continue;
        };
        gpus.push(GpuInfo {
            name: device.name().unwrap_or_else(|_| "NVIDIA GPU".to_string()),
            vendor: Vendor::Nvidia,
            total_bytes: memory.total,
            free_bytes: Some(memory.free),
            used_bytes: Some(memory.used),
            arch_target: device_compute_capability(&device).map(ArchTarget::Sm),
        });
    }
    gpus
}

/// Host-wide CUDA properties, read from the same shared NVML handle as
/// [`detect`] so the process keeps exactly one NVML owner.
#[cfg(feature = "nvidia")]
pub(crate) fn cuda_host() -> Option<CudaHost> {
    let nvml = nvml()?;

    // Compute capability is per-device — and is also reported that way on
    // `GpuInfo` — but consumers use this struct to choose one build target for
    // the host, so device 0 is the meaningful answer here.
    let compute_capability = device_compute_capability(&nvml.device_by_index(0).ok()?)?;

    let packed = nvml.sys_cuda_driver_version().ok()?;
    if packed <= 0 {
        return None;
    }
    // NVML packs this as `major * 1000 + minor * 10`; let the binding unpack it
    // rather than open-coding the arithmetic.
    let driver_version = CudaVersion {
        major: u32::try_from(nvml_wrapper::cuda_driver_version_major(packed)).ok()?,
        minor: u32::try_from(nvml_wrapper::cuda_driver_version_minor(packed)).ok()?,
    };

    Some(CudaHost {
        compute_capability,
        driver_version,
    })
}

/// Memory process `pid` holds according to one device's process lists, where a
/// list NVML could not produce is `None`.
///
/// A process using both CUDA and Vulkan is in the compute *and* the graphics
/// list, and each entry carries the process's whole usage rather than that
/// API's share — so entries for one process are merged, never added. Only
/// separate MIG instances, which have separate memory, add up.
///
/// `None` means NVML can't say: it listed the process without a figure (always
/// the case under Windows' WDDM), or the process is missing while a list is
/// too. Missing from a complete set of lists is a real `Some(0)`.
#[cfg(feature = "nvidia")]
fn listed_memory(pid: u32, lists: &[Option<Vec<ProcessInfo>>]) -> Option<u64> {
    let mut instances = Vec::new();
    for process in lists.iter().flatten().flatten().filter(|p| p.pid == pid) {
        let instance = (process.gpu_instance_id, process.compute_instance_id);
        let used = match process.used_gpu_memory {
            UsedGpuMemory::Used(bytes) => Some(bytes),
            UsedGpuMemory::Unavailable => None,
        };
        match instances.iter_mut().find(|(seen, _)| *seen == instance) {
            // `None` orders below any figure, so a known one wins. The lists
            // are read moments apart, so two known ones can differ slightly.
            Some((_, merged)) => *merged = used.max(*merged),
            None => instances.push((instance, used)),
        }
    }
    if instances.is_empty() && lists.iter().any(Option::is_none) {
        return None;
    }
    instances
        .into_iter()
        .try_fold(0, |sum: u64, (_, used)| Some(sum.saturating_add(used?)))
}

/// Read a device's process lists: compute, graphics, and MPS clients.
///
/// MPS is the exception to "a failed list is unknown": a driver or GPU without
/// MPS support has no MPS clients, so that list is empty rather than missing.
#[cfg(feature = "nvidia")]
fn process_lists(device: &nvml_wrapper::Device<'_>) -> [Option<Vec<ProcessInfo>>; 3] {
    let mps = match device.mps_running_compute_processes() {
        Ok(processes) => Some(processes),
        Err(
            NvmlError::NotSupported
            | NvmlError::FunctionNotFound
            | NvmlError::FailedToLoadSymbol(_),
        ) => Some(Vec::new()),
        Err(_) => None,
    };
    [
        device.running_compute_processes().ok(),
        device.running_graphics_processes().ok(),
        mps,
    ]
}

/// Rewrite NVML's PCI address (`00000000:0A:00.0`) the way Linux spells it in
/// sysfs (`0000:0a:00.0`), so one format covers every vendor.
#[cfg(feature = "nvidia")]
fn sysfs_bus_id(nvml: &str) -> Option<String> {
    let (domain, rest) = nvml.split_once(':')?;
    let domain = u32::from_str_radix(domain, 16).ok()?;
    Some(format!("{domain:04x}:{}", rest.to_ascii_lowercase()))
}

/// Memory process `pid` holds on each NVIDIA GPU. Empty when NVML itself is
/// unavailable; a GPU NVML lists but can't read is present, as unknown.
#[cfg(feature = "nvidia")]
pub(crate) fn process_memory(pid: u32) -> Vec<GpuProcessMemory> {
    let Some(nvml) = nvml() else {
        return Vec::new();
    };
    let Ok(count) = nvml.device_count() else {
        return Vec::new();
    };
    (0..count)
        .map(|index| {
            let device = nvml.device_by_index(index).ok();
            GpuProcessMemory {
                name: device
                    .as_ref()
                    .and_then(|device| device.name().ok())
                    .unwrap_or_else(|| "NVIDIA GPU".to_string()),
                vendor: Vendor::Nvidia,
                pci_bus_id: device
                    .as_ref()
                    .and_then(|device| sysfs_bus_id(&device.pci_info().ok()?.bus_id)),
                used_bytes: device
                    .as_ref()
                    .and_then(|device| listed_memory(pid, &process_lists(device))),
            }
        })
        .collect()
}

#[cfg(not(feature = "nvidia"))]
pub(crate) fn process_memory(_pid: u32) -> Vec<crate::GpuProcessMemory> {
    Vec::new()
}

#[cfg(not(feature = "nvidia"))]
pub(crate) fn detect() -> Vec<crate::GpuInfo> {
    Vec::new()
}

#[cfg(not(feature = "nvidia"))]
pub(crate) fn cuda_host() -> Option<crate::CudaHost> {
    None
}

#[cfg(all(test, feature = "nvidia"))]
mod tests {
    use super::*;

    fn entry(pid: u32, used: Option<u64>) -> ProcessInfo {
        ProcessInfo {
            pid,
            used_gpu_memory: used.map_or(UsedGpuMemory::Unavailable, UsedGpuMemory::Used),
            gpu_instance_id: None,
            compute_instance_id: None,
        }
    }

    fn on_instance(instance: u32, process: ProcessInfo) -> ProcessInfo {
        ProcessInfo {
            gpu_instance_id: Some(instance),
            compute_instance_id: Some(0),
            ..process
        }
    }

    #[test]
    fn process_in_both_lists_counts_once() {
        let compute = Some(vec![entry(1, Some(10)), entry(2, Some(700))]);
        let graphics = Some(vec![entry(2, Some(700)), entry(3, Some(30))]);
        let lists = [compute, graphics];
        assert_eq!(listed_memory(2, &lists), Some(700));
        assert_eq!(listed_memory(1, &lists), Some(10), "compute only");
        assert_eq!(listed_memory(3, &lists), Some(30), "graphics only");
    }

    #[test]
    fn lists_read_moments_apart_take_the_larger_figure() {
        let lists = [
            Some(vec![entry(2, Some(700))]),
            Some(vec![entry(2, Some(720))]),
        ];
        assert_eq!(listed_memory(2, &lists), Some(720));
    }

    #[test]
    fn unlisted_process_uses_nothing() {
        let lists = [Some(vec![entry(1, Some(10))]), Some(Vec::new())];
        assert_eq!(listed_memory(9, &lists), Some(0));
    }

    #[test]
    fn unavailable_figure_is_unknown_not_zero() {
        // What every process looks like under WDDM.
        let lists = [Some(vec![entry(1, None)]), Some(vec![entry(1, None)])];
        assert_eq!(listed_memory(1, &lists), None);
        // A figure from either list is the process's whole usage.
        let lists = [Some(vec![entry(1, None)]), Some(vec![entry(1, Some(5))])];
        assert_eq!(listed_memory(1, &lists), Some(5));
    }

    #[test]
    fn nvml_sentinel_reads_as_unavailable() {
        assert_eq!(UsedGpuMemory::from(u64::MAX), UsedGpuMemory::Unavailable);
        assert_eq!(UsedGpuMemory::from(0), UsedGpuMemory::Used(0));
    }

    #[test]
    fn missing_list_leaves_an_unlisted_process_unknown() {
        let lists = [None, Some(vec![entry(1, Some(10))])];
        assert_eq!(listed_memory(9, &lists), None, "it may be in the other");
        assert_eq!(listed_memory(1, &lists), Some(10));
        assert_eq!(listed_memory(1, &[None, None]), None);
    }

    #[test]
    fn mig_instances_add_up() {
        let lists = [
            Some(vec![
                on_instance(1, entry(4, Some(100))),
                on_instance(2, entry(4, Some(50))),
            ]),
            Some(vec![on_instance(1, entry(4, Some(100)))]),
        ];
        assert_eq!(listed_memory(4, &lists), Some(150));
        let lists = [Some(vec![
            on_instance(1, entry(4, Some(100))),
            on_instance(2, entry(4, None)),
        ])];
        assert_eq!(listed_memory(4, &lists), None, "one instance is unknown");
    }

    #[test]
    fn bus_ids_use_the_sysfs_spelling() {
        assert_eq!(
            sysfs_bus_id("00000000:0A:00.0").as_deref(),
            Some("0000:0a:00.0")
        );
        assert_eq!(
            sysfs_bus_id("00010000:C1:00.0").as_deref(),
            Some("10000:c1:00.0")
        );
        assert_eq!(sysfs_bus_id("nonsense"), None);
    }
}

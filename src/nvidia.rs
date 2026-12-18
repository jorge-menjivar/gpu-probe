// SPDX-License-Identifier: Apache-2.0
//! NVIDIA detection via NVML, loaded at runtime from the installed driver, so a
//! host without one yields no GPUs. Behind the default `nvidia` feature.

#[cfg(feature = "nvidia")]
use crate::{ArchTarget, ComputeCapability, CudaHost, CudaVersion, GpuInfo, GpuMemoryUse, Vendor};
#[cfg(feature = "nvidia")]
use nvml_wrapper::{
    Nvml, enums::device::UsedGpuMemory, error::NvmlError, struct_wrappers::device::ProcessInfo,
};
#[cfg(feature = "nvidia")]
use std::sync::OnceLock;

/// The process-wide NVML handle. Never shut it down: each
/// `nvmlInit`/`nvmlShutdown` cycle leaks a file descriptor, so a caller polling
/// on a timer would run out.
#[cfg(feature = "nvidia")]
static NVML: OnceLock<Nvml> = OnceLock::new();

/// Only success is cached, so a driver that loads after the first call is still
/// found.
#[cfg(feature = "nvidia")]
fn nvml() -> Option<&'static Nvml> {
    if let Some(nvml) = NVML.get() {
        return Some(nvml);
    }
    let nvml = Nvml::init().ok()?;
    // Another thread may have won the race. Its handle is returned and ours is
    // dropped.
    Some(NVML.get_or_init(|| nvml))
}

/// NVML reports these as signed, and a misbehaving driver can return negatives.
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

#[cfg(feature = "nvidia")]
pub(crate) fn cuda_host() -> Option<CudaHost> {
    let nvml = nvml()?;

    // Device 0 stands for the host, since callers use this to choose one build.
    let compute_capability = device_compute_capability(&nvml.device_by_index(0).ok()?)?;

    let packed = nvml.sys_cuda_driver_version().ok()?;
    if packed <= 0 {
        return None;
    }
    let driver_version = CudaVersion {
        major: u32::try_from(nvml_wrapper::cuda_driver_version_major(packed)).ok()?,
        minor: u32::try_from(nvml_wrapper::cuda_driver_version_minor(packed)).ok()?,
    };

    Some(CudaHost {
        compute_capability,
        driver_version,
    })
}

/// Entries for one process are merged, never added: a process using CUDA and
/// Vulkan is in both lists, each with its whole usage. Only separate MIG
/// instances add up.
///
/// `None` means NVML can't say. Missing from a complete set of lists is a real
/// `Some(0)`.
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

/// A driver or GPU without MPS support has no MPS clients, so that list is
/// empty rather than unknown.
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

#[cfg(feature = "nvidia")]
pub(crate) fn process_gpu_memory(pid: u32) -> Vec<GpuMemoryUse> {
    let Some(nvml) = nvml() else {
        return Vec::new();
    };
    let Ok(count) = nvml.device_count() else {
        return Vec::new();
    };
    (0..count)
        .map(|index| {
            let device = nvml.device_by_index(index).ok();
            GpuMemoryUse {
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
pub(crate) fn process_gpu_memory(_pid: u32) -> Vec<crate::GpuMemoryUse> {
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
        let lists = [Some(vec![entry(1, None)]), Some(vec![entry(1, None)])];
        assert_eq!(listed_memory(1, &lists), None);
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

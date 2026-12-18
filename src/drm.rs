// SPDX-License-Identifier: Apache-2.0
//! AMD and Intel detection via Linux DRM sysfs (`/sys/class/drm/card*/device`).
//! A card without `mem_info_vram_total` reports the shared system-memory
//! ceiling. Untested on discrete Intel cards.

#[allow(dead_code)]
fn is_card_dir(name: &str) -> bool {
    name.strip_prefix("card")
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

#[allow(dead_code)]
fn parse_bytes(content: &str) -> Option<u64> {
    content.trim().parse().ok()
}

#[allow(dead_code)]
fn sysfs_vendor(id: &str) -> Option<crate::Vendor> {
    use crate::Vendor;
    match id.trim().to_ascii_lowercase().as_str() {
        "0x1002" => Some(Vendor::Amd),
        "0x8086" => Some(Vendor::Intel),
        _ => None,
    }
}

#[allow(dead_code)]
fn parse_meminfo_total(content: &str) -> Option<u64> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

/// Largest VRAM size still treated as an AMD APU's carveout. sysfs has no APU
/// flag, so size stands in: carveouts are typically 512 MiB to 2 GiB, and no
/// current discrete AMD card ships under 4 GiB.
#[allow(dead_code)]
pub(crate) const INTEGRATED_VRAM_MAX: u64 = 2 * 1024 * 1024 * 1024;

/// Adds the GTT pool when the VRAM looks like an APU carveout, which matches
/// what Vulkan reports. `used` is `None` unless both pools report it.
#[allow(dead_code)]
fn fold_gtt(
    vram_total: u64,
    vram_used: Option<u64>,
    gtt_total: Option<u64>,
    gtt_used: Option<u64>,
) -> (u64, Option<u64>) {
    match gtt_total {
        Some(gtt_total) if vram_total <= INTEGRATED_VRAM_MAX => (
            vram_total.saturating_add(gtt_total),
            vram_used.zip(gtt_used).map(|(v, g)| v.saturating_add(g)),
        ),
        _ => (vram_total, vram_used),
    }
}

#[cfg(target_os = "linux")]
fn render_minor(device: &std::path::Path) -> Option<u32> {
    std::fs::read_dir(device.join("drm"))
        .ok()?
        .flatten()
        .find_map(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .strip_prefix("renderD")?
                .parse()
                .ok()
        })
}

#[cfg(target_os = "linux")]
fn read_bytes(device: &std::path::Path, attr: &str) -> Option<u64> {
    std::fs::read_to_string(device.join(attr))
        .ok()
        .and_then(|s| parse_bytes(&s))
}

#[cfg(target_os = "linux")]
fn system_memory() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| parse_meminfo_total(&s))
}

#[cfg(target_os = "linux")]
fn compute_node(
    vendor: crate::Vendor,
    device: &std::path::Path,
    nodes: &mut Option<Vec<crate::kfd::ComputeNode>>,
) -> Option<crate::kfd::ComputeNode> {
    if vendor != crate::Vendor::Amd {
        return None;
    }
    let minor = render_minor(device)?;
    nodes
        .get_or_insert_with(crate::kfd::nodes)
        .iter()
        .find(|node| node.render_minor == minor)
        .cloned()
}

#[cfg(target_os = "linux")]
fn card_name(vendor: crate::Vendor, card: &str, node: Option<&crate::kfd::ComputeNode>) -> String {
    node.and_then(|node| node.name.as_ref()).map_or_else(
        || format!("{vendor} GPU ({card})"),
        |asic| format!("{vendor} {asic}"),
    )
}

#[cfg(target_os = "linux")]
pub(crate) fn detect() -> Vec<crate::GpuInfo> {
    use crate::GpuInfo;

    let mut gpus = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return gpus;
    };
    let mut sysmem: Option<u64> = None;
    let mut compute: Option<Vec<crate::kfd::ComputeNode>> = None;

    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let card = file_name.to_string_lossy();
        if !is_card_dir(&card) {
            continue;
        }
        let device = entry.path().join("device");
        let Some(vendor) = std::fs::read_to_string(device.join("vendor"))
            .ok()
            .and_then(|v| sysfs_vendor(&v))
        else {
            continue;
        };

        let node = compute_node(vendor, &device, &mut compute);
        let name = card_name(vendor, &card, node.as_ref());
        let arch_target = match vendor {
            crate::Vendor::Amd => node.map(|n| crate::ArchTarget::Gfx(n.gfx_target)),
            crate::Vendor::Intel => std::fs::read_to_string(device.join("device"))
                .ok()
                .and_then(|id| crate::intel::parse_device_id(&id))
                .and_then(crate::intel::arch_for_device_id)
                .map(crate::ArchTarget::Xe),
            _ => None,
        };

        if let Some(vram_total) = read_bytes(&device, "mem_info_vram_total") {
            let (total, used) = fold_gtt(
                vram_total,
                read_bytes(&device, "mem_info_vram_used"),
                read_bytes(&device, "mem_info_gtt_total"),
                read_bytes(&device, "mem_info_gtt_used"),
            );
            gpus.push(GpuInfo {
                name,
                vendor,
                total_bytes: total,
                free_bytes: used.map(|u| total.saturating_sub(u)),
                used_bytes: used,
                arch_target,
            });
        } else {
            if sysmem.is_none() {
                sysmem = system_memory();
            }
            if let Some(total) = sysmem {
                gpus.push(GpuInfo {
                    name,
                    vendor,
                    total_bytes: total,
                    free_bytes: None,
                    used_bytes: None,
                    arch_target,
                });
            }
        }
    }
    gpus
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn detect() -> Vec<crate::GpuInfo> {
    Vec::new()
}

#[allow(dead_code)]
fn pools(
    vendor: crate::Vendor,
    vram_total: Option<u64>,
    gtt_total: Option<u64>,
) -> Option<crate::fdinfo::Pools> {
    use crate::fdinfo::Pools;
    match vendor {
        crate::Vendor::Amd if vram_total? <= INTEGRATED_VRAM_MAX && gtt_total.is_some() => {
            Some(Pools::AmdVramAndGtt)
        }
        crate::Vendor::Amd => Some(Pools::AmdVram),
        crate::Vendor::Intel => Some(Pools::Intel),
        _ => None,
    }
}

#[cfg(target_os = "linux")]
fn card_nodes(device: &std::path::Path) -> Option<Vec<String>> {
    Some(
        std::fs::read_dir(device.join("drm"))
            .ok()?
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect(),
    )
}

/// An NVIDIA card is listed, as unknown, only when NVML did not answer: leaving
/// it out would let the other cards' total pass for the whole machine's.
#[cfg(target_os = "linux")]
pub(crate) fn process_gpu_memory(pid: u32, nvml_answered: bool) -> Vec<crate::GpuMemoryUse> {
    use crate::{GpuMemoryUse, Vendor};

    let mut gpus = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return gpus;
    };
    let mut compute: Option<Vec<crate::kfd::ComputeNode>> = None;
    let mut open: Option<Option<Vec<crate::fdinfo::OpenNode>>> = None;

    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let card = file_name.to_string_lossy();
        if !is_card_dir(&card) {
            continue;
        }
        let device = entry.path().join("device");
        let Ok(vendor_id) = std::fs::read_to_string(device.join("vendor")) else {
            continue;
        };
        let pci_bus_id = std::fs::canonicalize(&device)
            .ok()
            .and_then(|path| Some(path.file_name()?.to_string_lossy().into_owned()));

        let Some(vendor) = sysfs_vendor(&vendor_id) else {
            if !nvml_answered && vendor_id.trim().eq_ignore_ascii_case("0x10de") {
                gpus.push(GpuMemoryUse {
                    name: card_name(Vendor::Nvidia, &card, None),
                    vendor: Vendor::Nvidia,
                    pci_bus_id,
                    used_bytes: None,
                });
            }
            continue;
        };

        let used_bytes = open
            .get_or_insert_with(|| {
                crate::fdinfo::open_nodes(&std::path::Path::new("/proc").join(pid.to_string()))
            })
            .as_ref()
            .and_then(|open| {
                let nodes = card_nodes(&device)?;
                let fdinfos: Vec<&str> = open
                    .iter()
                    .filter(|open| nodes.contains(&open.node))
                    .map(|open| open.fdinfo.as_str())
                    .collect();
                let pools = pools(
                    vendor,
                    read_bytes(&device, "mem_info_vram_total"),
                    read_bytes(&device, "mem_info_gtt_total"),
                )?;
                crate::fdinfo::resident(&fdinfos, pools)
            });
        let node = compute_node(vendor, &device, &mut compute);
        gpus.push(GpuMemoryUse {
            name: card_name(vendor, &card, node.as_ref()),
            vendor,
            pci_bus_id,
            used_bytes,
        });
    }
    gpus
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn process_gpu_memory(_pid: u32, _nvml_answered: bool) -> Vec<crate::GpuMemoryUse> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vendor;

    #[test]
    fn card_dir_matches_only_primary_nodes() {
        assert!(is_card_dir("card0"));
        assert!(is_card_dir("card12"));
        assert!(!is_card_dir("card0-eDP-1"));
        assert!(!is_card_dir("renderD128"));
        assert!(!is_card_dir("controlD64"));
        assert!(!is_card_dir("card"));
        assert!(!is_card_dir("cardX"));
    }

    #[test]
    fn parses_sysfs_byte_count() {
        assert_eq!(parse_bytes("17163091968\n"), Some(17_163_091_968));
        assert_eq!(parse_bytes("  8589934592 "), Some(8_589_934_592));
        assert_eq!(parse_bytes("nope"), None);
        assert_eq!(parse_bytes(""), None);
    }

    #[test]
    fn vendor_ids_amd_and_intel_only() {
        assert_eq!(sysfs_vendor("0x1002"), Some(Vendor::Amd));
        assert_eq!(sysfs_vendor("0x8086\n"), Some(Vendor::Intel));
        assert_eq!(sysfs_vendor("0x10DE"), None, "NVIDIA is handled by NVML");
        assert_eq!(sysfs_vendor("0xffff"), None);
    }

    #[test]
    fn parses_meminfo_memtotal() {
        let meminfo = "MemTotal:       32789868 kB\nMemFree:         1234 kB\n";
        assert_eq!(parse_meminfo_total(meminfo), Some(32_789_868 * 1024));
        assert_eq!(parse_meminfo_total("MemFree: 100 kB"), None);
    }

    #[test]
    fn meminfo_handles_empty_and_malformed() {
        assert_eq!(parse_meminfo_total(""), None);
        assert_eq!(parse_meminfo_total("MemTotal:"), None);
        assert_eq!(parse_meminfo_total("MemTotal:        kB"), None);
        assert_eq!(parse_meminfo_total("MemTotal: notanumber kB"), None);
    }

    #[test]
    fn parse_bytes_handles_zero_and_large_values() {
        assert_eq!(parse_bytes("0"), Some(0));
        assert_eq!(parse_bytes(&u64::MAX.to_string()), Some(u64::MAX));
        assert_eq!(parse_bytes("99999999999999999999999"), None);
        assert_eq!(parse_bytes("-1"), None);
        assert_eq!(parse_bytes("12 34"), None);
    }

    #[test]
    fn card_dir_rejects_render_and_control_nodes() {
        assert!(!is_card_dir("renderD129"));
        assert!(!is_card_dir("by-path"));
        assert!(!is_card_dir(""));
        assert!(is_card_dir("card007"));
    }

    #[test]
    fn apu_carveout_folds_in_gtt_pool() {
        let (total, used) = fold_gtt(
            536_870_912,
            Some(522_469_376),
            Some(15_032_385_536),
            Some(705_626_112),
        );
        assert_eq!(total, 15_569_256_448);
        assert_eq!(used, Some(1_228_095_488));
    }

    #[test]
    fn discrete_vram_ignores_gtt_pool() {
        let (total, used) = fold_gtt(
            25_757_220_864,
            Some(1_073_741_824),
            Some(33_483_649_024),
            Some(268_435_456),
        );
        assert_eq!(total, 25_757_220_864);
        assert_eq!(used, Some(1_073_741_824));
    }

    #[test]
    fn threshold_is_inclusive_at_two_gib() {
        let (at, _) = fold_gtt(INTEGRATED_VRAM_MAX, None, Some(1024), None);
        assert_eq!(
            at,
            INTEGRATED_VRAM_MAX + 1024,
            "2 GiB still counts as a carveout"
        );
        let (over, _) = fold_gtt(INTEGRATED_VRAM_MAX + 1, None, Some(1024), None);
        assert_eq!(over, INTEGRATED_VRAM_MAX + 1, "just over is dedicated VRAM");
    }

    #[test]
    fn process_pools_match_what_detect_counts() {
        use crate::fdinfo::Pools;
        let (carveout, gtt) = (Some(536_870_912), Some(15_032_385_536));
        let vram = Some(25_757_220_864);
        assert_eq!(
            pools(Vendor::Amd, carveout, gtt),
            Some(Pools::AmdVramAndGtt)
        );
        assert_eq!(pools(Vendor::Amd, vram, gtt), Some(Pools::AmdVram));
        assert_eq!(pools(Vendor::Amd, carveout, None), Some(Pools::AmdVram));
        assert_eq!(pools(Vendor::Amd, None, gtt), None, "APU or not is unknown");
        assert_eq!(pools(Vendor::Intel, None, None), Some(Pools::Intel));
        assert_eq!(pools(Vendor::Nvidia, vram, gtt), None);
    }

    #[test]
    fn missing_gtt_total_leaves_card_untouched() {
        let (total, used) = fold_gtt(536_870_912, Some(1024), None, Some(2048));
        assert_eq!(total, 536_870_912);
        assert_eq!(used, Some(1024));
    }

    #[test]
    fn used_needs_both_pools_to_report() {
        assert_eq!(fold_gtt(1024, Some(512), Some(4096), None).1, None);
        assert_eq!(fold_gtt(1024, None, Some(4096), Some(512)).1, None);
    }

    #[test]
    fn folded_totals_saturate_instead_of_wrapping() {
        let (total, used) = fold_gtt(1024, Some(u64::MAX), Some(u64::MAX), Some(u64::MAX));
        assert_eq!(total, u64::MAX);
        assert_eq!(used, Some(u64::MAX));
    }

    #[test]
    fn sysfs_vendor_trims_and_lowercases() {
        assert_eq!(sysfs_vendor("  0x1002\n"), Some(Vendor::Amd));
        assert_eq!(sysfs_vendor("0X8086"), Some(Vendor::Intel));
        assert_eq!(sysfs_vendor(""), None);
        assert_eq!(sysfs_vendor("1002"), None, "missing 0x prefix is unknown");
    }
}

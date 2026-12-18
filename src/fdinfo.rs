// SPDX-License-Identifier: Apache-2.0
//! One process's memory on AMD and Intel GPUs, from the DRM keys the kernel
//! prints in `/proc/<pid>/fdinfo/<fd>` for every open `/dev/dri` node. The
//! format is specified in the kernel's `Documentation/gpu/drm-usage-stats.rst`.
//!
//! Only `drm-resident-<region>` is read, plus amdgpu's older name for the same
//! figure, `drm-memory-<region>`. `drm-total-<region>` is deliberately not a
//! fallback: it counts buffers that have no memory behind them yet, so it
//! overstates what the process holds right now.
//!
//! Every function here answers `None` for "can't say" and `Some(0)` for "uses
//! nothing", and a missing key is always the former.

/// Which regions of a card's fdinfo count as its GPU memory. Chosen to match
/// what [`GpuInfo::used_bytes`](crate::GpuInfo::used_bytes) counts.
#[allow(dead_code)] // used on Linux + in tests; unused on other targets
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pools {
    /// Dedicated AMD card: VRAM alone.
    AmdVram,
    /// AMD APU: the VRAM carveout plus the GTT pool it really allocates from.
    AmdVramAndGtt,
    /// Intel: device memory when the card has any, otherwise the system memory
    /// its buffers live in.
    Intel,
}

/// A `/dev/dri` node a process holds open.
#[allow(dead_code)] // used on Linux + in tests; unused on other targets
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OpenNode {
    /// Node name, e.g. `renderD128` or `card1`.
    pub node: String,
    /// Contents of the matching `fdinfo` file.
    pub fdinfo: String,
}

/// Look up one `key:<whitespace>value` line.
#[allow(dead_code)] // used on Linux + in tests; unused on other targets
fn value<'a>(fdinfo: &'a str, key: &str) -> Option<&'a str> {
    fdinfo.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        (name == key).then(|| value.trim())
    })
}

/// Parse a size: a count of bytes, or of `KiB`/`MiB` when so suffixed. The
/// kernel picks the unit per line, and prints a bare `0` for zero.
#[allow(dead_code)] // used on Linux + in tests; unused on other targets
fn parse_size(text: &str) -> Option<u64> {
    let mut parts = text.split_whitespace();
    let count: u64 = parts.next()?.parse().ok()?;
    let unit = match parts.next() {
        None => 1,
        Some("KiB") => 1024,
        Some("MiB") => 1024 * 1024,
        Some(_) => return None,
    };
    count.checked_mul(unit)
}

/// Resident bytes in one amdgpu region. Kernels before 6.13 print only the
/// `drm-memory-` spelling; newer ones print both, with the same value.
#[allow(dead_code)] // used on Linux + in tests; unused on other targets
fn amd_region(fdinfo: &str, region: &str) -> Option<u64> {
    value(fdinfo, &format!("drm-resident-{region}"))
        .or_else(|| value(fdinfo, &format!("drm-memory-{region}")))
        .and_then(parse_size)
}

/// Resident bytes an Intel client holds on its GPU.
///
/// The two drivers name regions differently — `i915` has `system0`, `local0`
/// and `stolen-*`, `xe` has `system`, `gtt`, `vram0` and `stolen` — but both
/// print a device-memory region only on a card that has one. When one is there,
/// system memory is spill rather than GPU memory and is left out; when none is,
/// system memory is all the GPU has.
#[allow(dead_code)] // used on Linux + in tests; unused on other targets
fn intel_resident(fdinfo: &str) -> Option<u64> {
    let mut regions = Vec::new();
    for line in fdinfo.lines() {
        let Some((key, size)) = line.split_once(':') else {
            continue;
        };
        if let Some(region) = key.strip_prefix("drm-resident-") {
            regions.push((region, parse_size(size)?));
        }
    }
    if regions.is_empty() {
        return None;
    }
    let is_device = |region: &str| region.starts_with("vram") || region.starts_with("local");
    let is_system = |region: &str| {
        ["system", "gtt", "stolen-system"]
            .iter()
            .any(|prefix| region.starts_with(prefix))
    };
    let dedicated = regions.iter().any(|(region, _)| is_device(region));
    Some(
        regions
            .iter()
            .filter(|(region, _)| !(dedicated && is_system(region)))
            .fold(0, |sum: u64, (_, size)| sum.saturating_add(*size)),
    )
}

/// Memory one DRM client (one open of the device) holds on its card.
#[allow(dead_code)] // used on Linux + in tests; unused on other targets
fn client_resident(fdinfo: &str, pools: Pools) -> Option<u64> {
    match pools {
        Pools::AmdVram => amd_region(fdinfo, "vram"),
        Pools::AmdVramAndGtt => {
            Some(amd_region(fdinfo, "vram")?.saturating_add(amd_region(fdinfo, "gtt")?))
        }
        Pools::Intel => intel_resident(fdinfo),
    }
}

/// Memory a process holds on one card, given the fdinfo of every descriptor it
/// has open on that card.
///
/// A duplicated descriptor repeats its client's figures, so each
/// `drm-client-id` counts once. No descriptors at all is a real `Some(0)`: a
/// process can't allocate on a card it never opened. A descriptor without the
/// keys (an older kernel) makes the whole answer `None`, since a partial sum
/// would pass for a complete one.
#[allow(dead_code)] // used on Linux + in tests; unused on other targets
pub(crate) fn resident(fdinfos: &[&str], pools: Pools) -> Option<u64> {
    let mut seen = Vec::new();
    let mut total: u64 = 0;
    for fdinfo in fdinfos {
        let client = value(fdinfo, "drm-client-id")?;
        if seen.contains(&client) {
            continue;
        }
        seen.push(client);
        total = total.saturating_add(client_resident(fdinfo, pools)?);
    }
    Some(total)
}

/// Every `/dev/dri` node open in the process whose `/proc/<pid>` directory is
/// `process`.
///
/// `None` when the process can't be inspected — normally because it belongs to
/// another user. A process that doesn't exist has nothing open, so it yields an
/// empty list rather than `None`.
#[cfg(target_os = "linux")]
pub(crate) fn open_nodes(process: &std::path::Path) -> Option<Vec<OpenNode>> {
    use std::io::ErrorKind::NotFound;

    let entries = match std::fs::read_dir(process.join("fd")) {
        Ok(entries) => entries,
        Err(error) if error.kind() == NotFound => return Some(Vec::new()),
        Err(_) => return None,
    };
    let mut nodes = Vec::new();
    for entry in entries {
        let entry = entry.ok()?;
        // A descriptor closed since the directory was listed is gone, not
        // unreadable.
        let target = match std::fs::read_link(entry.path()) {
            Ok(target) => target,
            Err(error) if error.kind() == NotFound => continue,
            Err(_) => return None,
        };
        let Ok(node) = target.strip_prefix("/dev/dri") else {
            continue;
        };
        match std::fs::read_to_string(process.join("fdinfo").join(entry.file_name())) {
            Ok(fdinfo) => nodes.push(OpenNode {
                node: node.to_string_lossy().into_owned(),
                fdinfo,
            }),
            Err(error) if error.kind() == NotFound => {}
            Err(_) => return None,
        }
    }
    Some(nodes)
}

#[cfg(test)]
mod tests {
    use super::*;

    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;

    /// amdgpu on a current kernel: both spellings, with the same value.
    const AMD: &str = "pos:\t0\nflags:\t02100002\ndrm-driver:\tamdgpu\n\
        drm-client-id:\t41\ndrm-pdev:\t0000:03:00.0\npasid:\t32771\n\
        drm-total-vram:\t900 MiB\ndrm-shared-vram:\t0\n\
        drm-resident-vram:\t700 MiB\ndrm-purgeable-vram:\t0\n\
        drm-total-gtt:\t64 MiB\ndrm-resident-gtt:\t48 MiB\n\
        drm-resident-cpu:\t5 MiB\ndrm-memory-vram:\t716800 KiB\n\
        drm-memory-gtt: \t49152 KiB\ndrm-memory-cpu: \t5120 KiB\n";

    /// amdgpu before 6.13: only the `drm-memory-` spelling.
    const AMD_OLDER: &str = "drm-driver:\tamdgpu\ndrm-client-id:\t7\n\
        drm-memory-vram:\t2048 KiB\ndrm-memory-gtt: \t1024 KiB\n";

    /// Identified as a DRM client, but with no memory keys.
    const NO_MEMORY_KEYS: &str = "drm-driver:\ti915\ndrm-client-id:\t9\n\
        drm-pdev:\t0000:00:02.0\ndrm-engine-render:\t25662044495 ns\n";

    #[test]
    fn sizes_parse_in_every_unit_the_kernel_prints() {
        assert_eq!(parse_size("0"), Some(0));
        assert_eq!(parse_size("4097"), Some(4097));
        assert_eq!(parse_size("12 KiB"), Some(12 * KIB));
        assert_eq!(parse_size(" 3 MiB"), Some(3 * MIB));
        assert_eq!(parse_size(""), None);
        assert_eq!(parse_size("many KiB"), None);
        assert_eq!(parse_size("3 GiB"), None, "not a unit the format defines");
        assert_eq!(parse_size(&format!("{} MiB", u64::MAX)), None);
    }

    #[test]
    fn amd_counts_resident_memory_not_requested() {
        assert_eq!(resident(&[AMD], Pools::AmdVram), Some(700 * MIB));
        assert_eq!(resident(&[AMD], Pools::AmdVramAndGtt), Some(748 * MIB));
    }

    #[test]
    fn amd_falls_back_to_the_older_spelling() {
        assert_eq!(resident(&[AMD_OLDER], Pools::AmdVram), Some(2 * MIB));
        assert_eq!(resident(&[AMD_OLDER], Pools::AmdVramAndGtt), Some(3 * MIB));
    }

    #[test]
    fn shared_descriptors_count_their_client_once() {
        assert_eq!(resident(&[AMD, AMD, AMD], Pools::AmdVram), Some(700 * MIB));
        assert_eq!(
            resident(&[AMD, AMD_OLDER, AMD], Pools::AmdVram),
            Some(702 * MIB),
            "distinct clients add up",
        );
    }

    #[test]
    fn nothing_open_is_zero_but_missing_keys_are_unknown() {
        for pools in [Pools::AmdVram, Pools::AmdVramAndGtt, Pools::Intel] {
            assert_eq!(resident(&[], pools), Some(0));
            assert_eq!(resident(&[NO_MEMORY_KEYS], pools), None);
            assert_eq!(resident(&["pos:\t0\nflags:\t02\n"], pools), None);
        }
        assert_eq!(
            resident(&[AMD, "drm-client-id:\t8\n"], Pools::AmdVram),
            None,
            "a partial sum must not pass for a complete one",
        );
        let only_total = "drm-client-id:\t1\ndrm-total-vram:\t9 MiB\n";
        assert_eq!(resident(&[only_total], Pools::AmdVram), None);
    }

    #[test]
    fn a_client_without_an_id_is_unknown() {
        // Without one, duplicates can't be told apart.
        assert_eq!(
            resident(&["drm-resident-vram:\t1 MiB\n"], Pools::AmdVram),
            None
        );
    }

    #[test]
    fn apu_needs_both_pools() {
        let vram_only = "drm-client-id:\t1\ndrm-memory-vram:\t1 KiB\n";
        assert_eq!(resident(&[vram_only], Pools::AmdVram), Some(KIB));
        assert_eq!(resident(&[vram_only], Pools::AmdVramAndGtt), None);
    }

    #[test]
    fn intel_discrete_counts_device_memory_only() {
        let i915 = "drm-client-id:\t1\ndrm-total-local0:\t90 MiB\n\
            drm-resident-system0:\t16 MiB\ndrm-resident-local0:\t64 MiB\n\
            drm-resident-stolen-local0:\t1 MiB\n";
        assert_eq!(resident(&[i915], Pools::Intel), Some(65 * MIB));
        let xe = "drm-client-id:\t1\ndrm-resident-system:\t1 MiB\n\
            drm-resident-gtt:\t2 MiB\ndrm-resident-vram0:\t32 MiB\n\
            drm-resident-vram1:\t8 MiB\n";
        assert_eq!(resident(&[xe], Pools::Intel), Some(40 * MIB));
    }

    #[test]
    fn intel_integrated_counts_system_memory() {
        let i915 = "drm-client-id:\t1\ndrm-resident-system0:\t16 MiB\n\
            drm-resident-stolen-system0:\t0\n";
        assert_eq!(resident(&[i915], Pools::Intel), Some(16 * MIB));
        let xe = "drm-client-id:\t1\ndrm-resident-system:\t0\n\
            drm-resident-gtt:\t24 MiB\ndrm-resident-stolen:\t1 MiB\n";
        assert_eq!(resident(&[xe], Pools::Intel), Some(25 * MIB));
    }

    #[test]
    fn intel_unreadable_region_is_unknown() {
        let bad = "drm-client-id:\t1\ndrm-resident-local0:\t64 parsecs\n";
        assert_eq!(resident(&[bad], Pools::Intel), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn open_nodes_reads_only_dri_descriptors() {
        use std::os::unix::fs::symlink;

        let process =
            std::env::temp_dir().join(format!("gpu-probe-open-nodes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&process);
        std::fs::create_dir_all(process.join("fd")).unwrap();
        std::fs::create_dir_all(process.join("fdinfo")).unwrap();
        for (fd, target) in [
            ("0", "/dev/null"),
            ("4", "/dev/dri/renderD128"),
            ("5", "socket:[1234]"),
            // Closed between listing `fd` and reading `fdinfo`.
            ("6", "/dev/dri/renderD129"),
        ] {
            symlink(target, process.join("fd").join(fd)).unwrap();
        }
        std::fs::write(process.join("fdinfo/0"), "pos:\t0\n").unwrap();
        std::fs::write(process.join("fdinfo/4"), AMD).unwrap();

        let nodes = open_nodes(&process);
        std::fs::remove_dir_all(&process).unwrap();
        assert_eq!(
            nodes,
            Some(vec![OpenNode {
                node: "renderD128".to_string(),
                fdinfo: AMD.to_string(),
            }]),
        );
        assert_eq!(open_nodes(&process), Some(Vec::new()), "no such process");
    }
}

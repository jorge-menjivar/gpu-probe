// SPDX-License-Identifier: Apache-2.0
//! One process's memory on AMD and Intel GPUs, from the DRM keys in
//! `/proc/<pid>/fdinfo`. See the kernel's
//! `Documentation/gpu/drm-usage-stats.rst`. `drm-total-*` is never used: it
//! counts buffers with no memory behind them yet.

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pools {
    AmdVram,
    AmdVramAndGtt,
    Intel,
}

#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OpenNode {
    pub node: String,
    pub fdinfo: String,
}

#[allow(dead_code)]
fn value<'a>(fdinfo: &'a str, key: &str) -> Option<&'a str> {
    fdinfo.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        (name == key).then(|| value.trim())
    })
}

#[allow(dead_code)]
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
#[allow(dead_code)]
fn amd_region(fdinfo: &str, region: &str) -> Option<u64> {
    value(fdinfo, &format!("drm-resident-{region}"))
        .or_else(|| value(fdinfo, &format!("drm-memory-{region}")))
        .and_then(parse_size)
}

/// `i915` and `xe` name regions differently, but both print a device-memory
/// region only on a card that has one. System memory counts only when there is
/// none.
#[allow(dead_code)]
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

#[allow(dead_code)]
fn client_resident(fdinfo: &str, pools: Pools) -> Option<u64> {
    match pools {
        Pools::AmdVram => amd_region(fdinfo, "vram"),
        Pools::AmdVramAndGtt => {
            Some(amd_region(fdinfo, "vram")?.saturating_add(amd_region(fdinfo, "gtt")?))
        }
        Pools::Intel => intel_resident(fdinfo),
    }
}

/// Each `drm-client-id` counts once, because a duplicated descriptor repeats
/// its client's figures. One descriptor without the keys makes the whole answer
/// `None`, since a partial sum would pass for a complete one.
#[allow(dead_code)]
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

/// `None` when the process can't be inspected, normally because it belongs to
/// another user.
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

    const AMD: &str = "pos:\t0\nflags:\t02100002\ndrm-driver:\tamdgpu\n\
        drm-client-id:\t41\ndrm-pdev:\t0000:03:00.0\npasid:\t32771\n\
        drm-total-vram:\t900 MiB\ndrm-shared-vram:\t0\n\
        drm-resident-vram:\t700 MiB\ndrm-purgeable-vram:\t0\n\
        drm-total-gtt:\t64 MiB\ndrm-resident-gtt:\t48 MiB\n\
        drm-resident-cpu:\t5 MiB\ndrm-memory-vram:\t716800 KiB\n\
        drm-memory-gtt: \t49152 KiB\ndrm-memory-cpu: \t5120 KiB\n";

    const AMD_OLDER: &str = "drm-driver:\tamdgpu\ndrm-client-id:\t7\n\
        drm-memory-vram:\t2048 KiB\ndrm-memory-gtt: \t1024 KiB\n";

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

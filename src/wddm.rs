// SPDX-License-Identifier: Apache-2.0
//! One process's GPU memory on Windows, for any vendor's GPU.
//!
//! Windows manages GPU memory itself under WDDM, the normal display driver
//! model, which is why NVML can't report it there. The figures come from the
//! `GPU Process Memory` performance counters, the source Task Manager uses, and
//! the list of GPUs from the kernel's display adapters (`D3DKMT*`, declared in
//! the SDK's `d3dkmthk.h`). Neither needs administrator rights, or a process to
//! be your own.

use crate::GpuMemoryUse;

/// A counter instance's name and value, `None` when the value isn't valid.
#[allow(dead_code)] // used on Windows + in tests; unused on other targets
type Instance = (String, Option<u64>);

/// Parse a counter instance, `pid_9212_luid_0x00000000_0x000071a4_phys_0`, into
/// its process ID and adapter LUID.
#[allow(dead_code)] // used on Windows + in tests; unused on other targets
fn parse_instance(name: &str) -> Option<(u32, u64)> {
    let (pid, rest) = name.strip_prefix("pid_")?.split_once("_luid_0x")?;
    let (high, rest) = rest.split_once("_0x")?;
    let (low, _) = rest.split_once('_')?;
    let half = |digits| u32::from_str_radix(digits, 16).ok().map(u64::from);
    Some((pid.parse().ok()?, half(high)? << 32 | half(low)?))
}

/// What one process holds on one adapter, out of every counter instance.
///
/// The counters list only processes that have opened an adapter, so a missing
/// process is a real `Some(0)`. No instances at all means the counters aren't
/// working, since the system itself always has one.
#[allow(dead_code)] // used on Windows + in tests; unused on other targets
fn instance_bytes(instances: &[Instance], pid: u32, luid: u64) -> Option<u64> {
    if instances.is_empty() {
        return None;
    }
    instances
        .iter()
        .filter(|(name, _)| parse_instance(name) == Some((pid, luid)))
        .try_fold(0, |sum: u64, (_, bytes)| {
            Some(sum.saturating_add((*bytes)?))
        })
}

/// Add what Windows reports to the GPUs NVML already listed, matching them by
/// PCI address. Windows' figure wins where both have one, since it is the one
/// managing the memory. A GPU NVML lists alone (under the TCC driver model,
/// which Windows doesn't manage) keeps NVML's.
#[allow(dead_code)] // used on Windows + in tests; unused on other targets
fn merge(mut gpus: Vec<GpuMemoryUse>, adapters: Vec<GpuMemoryUse>) -> Vec<GpuMemoryUse> {
    for adapter in adapters {
        let listed = gpus
            .iter_mut()
            .find(|gpu| gpu.pci_bus_id.is_some() && gpu.pci_bus_id == adapter.pci_bus_id);
        match listed {
            Some(gpu) => gpu.used_bytes = adapter.used_bytes.or(gpu.used_bytes),
            None => gpus.push(adapter),
        }
    }
    gpus
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct AdapterInfo {
        pub handle: u32,
        pub luid_low: u32,
        pub luid_high: u32,
        pub sources: u32,
        pub precise_present: i32,
    }

    #[repr(C)]
    pub struct EnumAdapters2 {
        pub count: u32,
        pub adapters: *mut AdapterInfo,
    }

    #[repr(C)]
    pub struct QueryAdapterInfo {
        pub handle: u32,
        pub kind: u32,
        pub data: *mut c_void,
        pub size: u32,
    }

    pub const SEGMENT_SIZE: u32 = 3;
    pub const ADAPTER_ADDRESS: u32 = 6;
    pub const ADAPTER_REGISTRY_INFO: u32 = 8;
    pub const ADAPTER_TYPE: u32 = 15;
    pub const DEVICE_IDS: u32 = 31;

    /// `D3DKMT_ADAPTERTYPE` bits.
    pub const RENDER_SUPPORTED: u32 = 1;
    pub const SOFTWARE_DEVICE: u32 = 1 << 2;

    #[repr(C)]
    pub struct CounterItem {
        pub name: *const u16,
        pub value: CounterValue,
    }

    #[repr(C)]
    pub struct CounterValue {
        pub status: u32,
        pub large: i64,
    }

    pub const PDH_FMT_LARGE: u32 = 0x400;
    pub const PDH_MORE_DATA: u32 = 0x8000_07D2;
    /// Counter statuses up to this one (valid data, new data) carry a value.
    pub const PDH_CSTATUS_NEW_DATA: u32 = 1;

    #[link(name = "gdi32", kind = "raw-dylib")]
    unsafe extern "system" {
        pub fn D3DKMTEnumAdapters2(adapters: *mut EnumAdapters2) -> i32;
        pub fn D3DKMTQueryAdapterInfo(query: *const QueryAdapterInfo) -> i32;
        pub fn D3DKMTCloseAdapter(handle: *const u32) -> i32;
    }

    #[link(name = "pdh", kind = "raw-dylib")]
    unsafe extern "system" {
        pub fn PdhOpenQueryW(source: *const u16, user: usize, query: *mut *mut c_void) -> u32;
        pub fn PdhAddEnglishCounterW(
            query: *mut c_void,
            path: *const u16,
            user: usize,
            counter: *mut *mut c_void,
        ) -> u32;
        pub fn PdhCollectQueryData(query: *mut c_void) -> u32;
        pub fn PdhGetFormattedCounterArrayW(
            counter: *mut c_void,
            format: u32,
            size: *mut u32,
            count: *mut u32,
            items: *mut CounterItem,
        ) -> u32;
        pub fn PdhCloseQuery(query: *mut c_void) -> u32;
    }
}

/// An open display adapter, closed on drop.
#[cfg(windows)]
struct Adapter(sys::AdapterInfo);

#[cfg(windows)]
impl Drop for Adapter {
    fn drop(&mut self) {
        // SAFETY: the handle came from the enumeration and is closed only here.
        unsafe { sys::D3DKMTCloseAdapter(&raw const self.0.handle) };
    }
}

#[cfg(windows)]
impl Adapter {
    fn all() -> Vec<Self> {
        // More than any machine has. Passing a buffer up front avoids a second
        // call, and the race of an adapter appearing in between.
        let mut infos = [sys::AdapterInfo::default(); 64];
        let mut request = sys::EnumAdapters2 {
            count: 64,
            adapters: infos.as_mut_ptr(),
        };
        // SAFETY: `adapters` is writable for `count` entries.
        if unsafe { sys::D3DKMTEnumAdapters2(&raw mut request) } < 0 {
            return Vec::new();
        }
        infos
            .into_iter()
            .take(request.count as usize)
            .map(Self)
            .collect()
    }

    /// Run one adapter query that fills an array of plain integers.
    fn query<T: Copy + Default, const N: usize>(
        &self,
        kind: u32,
        mut data: [T; N],
    ) -> Option<[T; N]> {
        let request = sys::QueryAdapterInfo {
            handle: self.0.handle,
            kind,
            data: data.as_mut_ptr().cast(),
            size: u32::try_from(size_of::<[T; N]>()).ok()?,
        };
        // SAFETY: `data` is writable for `size` bytes, and callers use integer
        // arrays, for which every bit pattern is valid.
        let status = unsafe { sys::D3DKMTQueryAdapterInfo(&raw const request) };
        (status >= 0).then_some(data)
    }

    fn luid(&self) -> u64 {
        u64::from(self.0.luid_high) << 32 | u64::from(self.0.luid_low)
    }

    /// A real GPU, as opposed to the software renderer every Windows has or a
    /// display-only device.
    fn is_gpu(&self) -> bool {
        self.query(sys::ADAPTER_TYPE, [0u32; 1])
            .is_some_and(|[kind]| {
                kind & sys::RENDER_SUPPORTED != 0 && kind & sys::SOFTWARE_DEVICE == 0
            })
    }

    fn vendor(&self) -> crate::Vendor {
        use crate::Vendor;
        // Physical adapter index, then vendor, device, subsystem (2), revision
        // and bus type.
        match self.query(sys::DEVICE_IDS, [0u32; 7]) {
            Some([_, 0x10de, ..]) => Vendor::Nvidia,
            Some([_, 0x1002, ..]) => Vendor::Amd,
            Some([_, 0x8086, ..]) => Vendor::Intel,
            _ => Vendor::Unknown,
        }
    }

    fn name(&self) -> Option<String> {
        // Four strings of 260 UTF-16 units; the adapter's name is the first.
        let text = self.query(sys::ADAPTER_REGISTRY_INFO, [0u16; 1040])?;
        let name = text[..260].split(|unit| *unit == 0).next()?;
        let name = String::from_utf16_lossy(name).trim().to_string();
        (!name.is_empty()).then_some(name)
    }

    fn pci_bus_id(&self) -> Option<String> {
        let [bus, device, function] = self.query(sys::ADAPTER_ADDRESS, [0u32; 3])?;
        // Non-PCI adapters report all ones.
        (bus <= 0xff && device <= 0x1f && function <= 7)
            .then(|| format!("0000:{bus:02x}:{device:02x}.{function}"))
    }

    /// Dedicated video memory, in bytes.
    fn dedicated(&self) -> Option<u64> {
        self.query(sys::SEGMENT_SIZE, [0u64; 3])
            .map(|[video, _, _]| video)
    }
}

/// Read every instance of some `GPU Process Memory` counters. `None` when the
/// counters are unavailable.
#[cfg(windows)]
fn counters<const N: usize>(names: [&str; N]) -> Option<[Vec<Instance>; N]> {
    struct Query(*mut std::ffi::c_void);
    impl Drop for Query {
        fn drop(&mut self) {
            // SAFETY: opened below and closed only here, with its counters.
            unsafe { sys::PdhCloseQuery(self.0) };
        }
    }

    let mut query = Query(std::ptr::null_mut());
    // SAFETY: a null source means live data, and `query` is a valid out-pointer.
    if unsafe { sys::PdhOpenQueryW(std::ptr::null(), 0, &raw mut query.0) } != 0 {
        return None;
    }
    let mut handles = [std::ptr::null_mut(); N];
    for (name, handle) in names.iter().zip(&mut handles) {
        let path: Vec<u16> = format!("\\GPU Process Memory(*)\\{name}\0")
            .encode_utf16()
            .collect();
        // SAFETY: `path` is NUL-terminated and outlives the call.
        if unsafe { sys::PdhAddEnglishCounterW(query.0, path.as_ptr(), 0, handle) } != 0 {
            return None;
        }
    }
    // SAFETY: `query` is open.
    if unsafe { sys::PdhCollectQueryData(query.0) } != 0 {
        return None;
    }
    let mut results = [const { Vec::new() }; N];
    for (handle, result) in handles.into_iter().zip(&mut results) {
        *result = counter_instances(handle)?;
    }
    Some(results)
}

/// Read one collected counter's instances.
#[cfg(windows)]
fn counter_instances(counter: *mut std::ffi::c_void) -> Option<Vec<Instance>> {
    let (mut size, mut count) = (0, 0);
    // SAFETY: a zero size with a null buffer asks for the size needed.
    let status = unsafe {
        sys::PdhGetFormattedCounterArrayW(
            counter,
            sys::PDH_FMT_LARGE,
            &raw mut size,
            &raw mut count,
            std::ptr::null_mut(),
        )
    };
    if status != sys::PDH_MORE_DATA {
        return None;
    }
    // The buffer holds the items followed by the names they point to, so it is
    // sized in bytes but must be aligned for items.
    let mut buffer: Vec<std::mem::MaybeUninit<sys::CounterItem>> = Vec::new();
    buffer.resize_with(
        (size as usize).div_ceil(size_of::<sys::CounterItem>()),
        std::mem::MaybeUninit::uninit,
    );
    // SAFETY: `buffer` is writable for at least `size` bytes. The data was
    // collected before the first call, so the size can't have changed.
    let status = unsafe {
        sys::PdhGetFormattedCounterArrayW(
            counter,
            sys::PDH_FMT_LARGE,
            &raw mut size,
            &raw mut count,
            buffer.as_mut_ptr().cast(),
        )
    };
    if status != 0 {
        return None;
    }
    buffer
        .get(..count as usize)?
        .iter()
        .map(|item| {
            // SAFETY: the call succeeded, so the first `count` items are set,
            // and each name is a NUL-terminated string inside `buffer`.
            let (name, value) = unsafe {
                let item = item.assume_init_ref();
                let mut len = 0;
                while *item.name.add(len) != 0 {
                    len += 1;
                }
                (std::slice::from_raw_parts(item.name, len), &item.value)
            };
            let bytes = (value.status <= sys::PDH_CSTATUS_NEW_DATA)
                .then(|| u64::try_from(value.large).ok())
                .flatten();
            Some((String::from_utf16_lossy(name), bytes))
        })
        .collect()
}

/// Fill in what Windows knows about process `pid`: the GPUs NVML doesn't cover,
/// and the figure for those it lists without one.
///
/// "Local" memory is a dedicated card's own VRAM, and on an integrated GPU the
/// system memory it works from. A part with a small carveout can also keep
/// buffers outside it, so those count too, by the same rule `detect()` uses for
/// AMD APUs on Linux.
#[cfg(windows)]
pub(crate) fn process_gpu_memory(pid: u32, listed: Vec<GpuMemoryUse>) -> Vec<GpuMemoryUse> {
    let adapters: Vec<Adapter> = Adapter::all().into_iter().filter(Adapter::is_gpu).collect();
    if adapters.is_empty() {
        return listed;
    }
    let counters = counters(["Local Usage", "Non Local Usage"]);
    let found = adapters
        .iter()
        .map(|adapter| {
            let vendor = adapter.vendor();
            let used_bytes = counters.as_ref().and_then(|[local, non_local]| {
                let luid = adapter.luid();
                let used = instance_bytes(local, pid, luid)?;
                let integrated = vendor != crate::Vendor::Nvidia
                    && adapter.dedicated()? <= crate::drm::INTEGRATED_VRAM_MAX;
                if integrated {
                    Some(used.saturating_add(instance_bytes(non_local, pid, luid)?))
                } else {
                    Some(used)
                }
            });
            GpuMemoryUse {
                name: adapter.name().unwrap_or_else(|| format!("{vendor} GPU")),
                vendor,
                pci_bus_id: adapter.pci_bus_id(),
                used_bytes,
            }
        })
        .collect();
    merge(listed, found)
}

#[cfg(not(windows))]
pub(crate) fn process_gpu_memory(_pid: u32, listed: Vec<GpuMemoryUse>) -> Vec<GpuMemoryUse> {
    listed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vendor;

    #[test]
    fn instance_names_parse_into_process_and_adapter() {
        assert_eq!(
            parse_instance("pid_9212_luid_0x00000000_0x000071a4_phys_0"),
            Some((9212, 0x71a4))
        );
        assert_eq!(
            parse_instance("pid_4_luid_0x00000001_0x0001120B_phys_1"),
            Some((4, 0x1_0001_120b))
        );
        assert_eq!(parse_instance("luid_0x00000000_0x000071a4_phys_0"), None);
        assert_eq!(parse_instance("pid_x_luid_0x0_0x1_phys_0"), None);
        assert_eq!(parse_instance(""), None);
    }

    fn instance(pid: u32, luid: u32, part: u32, bytes: Option<u64>) -> Instance {
        let name = format!("pid_{pid}_luid_0x00000000_0x{luid:08x}_phys_{part}");
        (name, bytes)
    }

    #[test]
    fn instances_count_per_process_and_adapter() {
        let instances = [
            instance(10, 1, 0, Some(100)),
            instance(10, 1, 1, Some(20)),
            instance(10, 2, 0, Some(7)),
            instance(11, 1, 0, Some(5000)),
        ];
        assert_eq!(instance_bytes(&instances, 10, 1), Some(120));
        assert_eq!(instance_bytes(&instances, 10, 2), Some(7));
        // Process 1 must not match the instances of 10 and 11.
        assert_eq!(instance_bytes(&instances, 1, 1), Some(0), "uses none");
    }

    #[test]
    fn dead_counters_and_bad_values_are_unknown() {
        assert_eq!(instance_bytes(&[], 10, 1), None);
        let instances = [instance(10, 1, 0, None), instance(11, 1, 0, Some(5))];
        assert_eq!(instance_bytes(&instances, 10, 1), None);
        assert_eq!(instance_bytes(&instances, 11, 1), Some(5));
    }

    fn gpu(bus: Option<&str>, used_bytes: Option<u64>) -> GpuMemoryUse {
        GpuMemoryUse {
            name: "Test GPU".to_string(),
            vendor: Vendor::Nvidia,
            pci_bus_id: bus.map(str::to_string),
            used_bytes,
        }
    }

    #[test]
    fn windows_fills_in_the_gpu_nvml_could_not_read() {
        let (a, b) = (Some("0000:01:00.0"), Some("0000:02:00.0"));
        let used = |listed, adapters| -> Vec<Option<u64>> {
            let merged = merge(listed, adapters);
            merged.iter().map(|gpu| gpu.used_bytes).collect()
        };
        assert_eq!(used(vec![gpu(a, None)], vec![gpu(a, Some(9))]), [Some(9)]);
        assert_eq!(
            used(vec![gpu(a, Some(4))], vec![gpu(a, None)]),
            [Some(4)],
            "NVML's figure stands when Windows has none",
        );
        assert_eq!(
            used(vec![gpu(a, Some(4))], vec![gpu(b, Some(9))]),
            [Some(4), Some(9)],
            "different GPUs stay apart",
        );
        assert_eq!(
            used(vec![gpu(None, None)], vec![gpu(None, Some(9))]),
            [None, Some(9)],
            "no address is not a match",
        );
    }

    #[cfg(windows)]
    #[test]
    fn counters_answer_for_this_machine() {
        // The system process always holds an instance, GPU or not.
        let [local] = counters(["Local Usage"]).expect("every Windows has these counters");
        assert!(local.iter().any(|(name, _)| parse_instance(name).is_some()));
        assert!(counters(["No Such Counter"]).is_none());
    }
}

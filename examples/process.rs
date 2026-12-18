// SPDX-License-Identifier: Apache-2.0
//! Print the GPU memory and RAM each given process is using:
//! `cargo run --example process -- <pid>...`.

fn main() {
    for arg in std::env::args().skip(1) {
        let Ok(pid) = arg.parse() else {
            eprintln!("not a process ID: {arg}");
            continue;
        };
        let memory = gpu_probe::process_gpu_memory(pid);
        match memory.total_bytes() {
            Some(bytes) => println!("{pid}: {bytes} bytes of GPU memory"),
            None => println!("{pid}: GPU memory unknown"),
        }
        for gpu in &memory.gpus {
            let bus = gpu.pci_bus_id.as_deref().unwrap_or("no PCI address");
            match gpu.used_bytes {
                Some(bytes) => println!("  {} ({bus}): {bytes} bytes", gpu.name),
                None => println!("  {} ({bus}): unknown", gpu.name),
            }
        }
        match gpu_probe::process_ram(pid) {
            Some(bytes) => println!("  RAM: {bytes} bytes"),
            None => println!("  RAM: unknown"),
        }
    }
}

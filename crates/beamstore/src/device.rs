//! Device-agnostic protocol negotiation (`DeviceProfile`).
//! Adapts DB memory caps, thread counts, prefetch budgets, and provider chains for
//! workstations/CUDA, Apple Silicon Metal unified memory, and ARM64/edge/HDD hosts.

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceAccel {
    Cuda,
    Metal,
    Vulkan,
    Adreno,
    Cpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageClass {
    Optane,
    Nvme,
    Ssd,
    Hdd,
    Unknown,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeviceProfile {
    pub os: String,
    pub arch: String,
    pub accel: DeviceAccel,
    pub unified_memory: bool,
    pub storage: StorageClass,
    pub free_ram_mb: u64,
    pub db_memory_limit_mb: u64,
    pub db_threads: usize,
    pub prefetch_budget_ms: u64,
    pub default_provider_order: Vec<String>,
}

impl DeviceProfile {
    pub fn detect(data_path: Option<&Path>) -> Self {
        let os = std::env::consts::OS.to_string();
        let arch = std::env::consts::ARCH.to_string();
        let free_ram_mb = detect_free_ram_mb();
        let accel = if os == "macos" && arch == "aarch64" {
            DeviceAccel::Metal
        } else if std::path::Path::new("/proc/driver/nvidia/version").exists() {
            DeviceAccel::Cuda
        } else {
            DeviceAccel::Cpu
        };
        let unified_memory = accel == DeviceAccel::Metal
            || (arch == "aarch64" && std::path::Path::new("/etc/nv_tegra_release").exists());
        let storage = data_path.map(detect_storage_class).unwrap_or(StorageClass::Unknown);
        Self::from_raw(os, arch, accel, unified_memory, storage, free_ram_mb)
    }

    pub fn from_raw(
        os: String,
        arch: String,
        accel: DeviceAccel,
        unified_memory: bool,
        storage: StorageClass,
        free_ram_mb: u64,
    ) -> Self {
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        // Protect unified GPU KV cache on Metal/Jetson and avoid OOM on low-RAM edge devices.
        let db_memory_limit_mb = if unified_memory {
            (free_ram_mb / 6).clamp(512, 4096)
        } else if free_ram_mb > 0 && free_ram_mb < 16_384 {
            (free_ram_mb / 4).clamp(256, 2048)
        } else {
            6144
        };
        let db_threads = if unified_memory || (free_ram_mb > 0 && free_ram_mb < 16_384) {
            cores.clamp(1, 2)
        } else {
            cores.clamp(1, 4)
        };
        let prefetch_budget_ms = match storage {
            StorageClass::Optane | StorageClass::Nvme => 15,
            StorageClass::Ssd => 25,
            StorageClass::Hdd | StorageClass::Unknown => 50,
        };
        let default_provider_order = if cfg!(feature = "duckdb-backend") && db_memory_limit_mb >= 512 {
            vec!["duckdb".into(), "engram_v2".into(), "remote_tdp".into()]
        } else {
            vec!["engram_v2".into(), "remote_tdp".into()]
        };
        Self {
            os,
            arch,
            accel,
            unified_memory,
            storage,
            free_ram_mb,
            db_memory_limit_mb,
            db_threads,
            prefetch_budget_ms,
            default_provider_order,
        }
    }

    pub fn duckdb_memory_limit_str(&self) -> String {
        format!("{}MB", self.db_memory_limit_mb)
    }
}

fn detect_free_ram_mb() -> u64 {
    if let Ok(m) = std::fs::read_to_string("/proc/meminfo") {
        for key in ["MemAvailable:", "MemTotal:"] {
            if let Some(line) = m.lines().find(|l| l.starts_with(key)) {
                if let Some(kb) = line.split_whitespace().nth(1).and_then(|s| s.parse::<u64>().ok()) {
                    return kb / 1024;
                }
            }
        }
    }
    16_384
}

fn detect_storage_class(p: &Path) -> StorageClass {
    let s = std::fs::canonicalize(p)
        .unwrap_or_else(|_| p.to_path_buf())
        .to_string_lossy()
        .to_string();
    if s.contains("optane") || s.contains("pmem") {
        StorageClass::Optane
    } else if s.contains("hdd") {
        StorageClass::Hdd
    } else if s.contains("nvme") {
        StorageClass::Nvme
    } else {
        StorageClass::Unknown
    }
}

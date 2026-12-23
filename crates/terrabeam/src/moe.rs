//! Mixture-of-experts models larger than the GPU (NemoChonk Nano 95B-A7B on a 12 GB card, and the like): the trunk (attention,
//! norms, shared experts, dense layers) goes on the GPU and the routed experts stay in system RAM. The CPU runs the experts for
//! single tokens; big prompt batches stream them to the GPU ("op offload"). Measured on NemoChonk Nano (Q4 trunk, MXFP4
//! experts), RTX A2000 12 GB + one Xeon Gold 6248 socket:
//!
//! | launch | prefill tok/s (8K prompt) | decode tok/s |
//! |---|---:|---:|
//! | llama.cpp defaults (fit, mapped file) | 139 | 9-11 |
//! | trunk on GPU, experts in RAM, loaded, one NUMA node, batch 2048 | 379 | 22-23 |
//! | same, batch 4096 | 465-521 | 22-23 |
//!
//! - **Load, do not map**: llama.cpp repacks loaded experts for its fast CPU kernels; mapped ones run at half the speed.
//! - **One NUMA node**: threads are bound and memory is preferred on one socket (both sockets read across the link: half the
//!   speed). The node with the most free memory wins; being the GPU's own node made no difference to prefill.
//! - **All trunk layers on the GPU**: llama.cpp's own fit moves whole layers to the CPU instead (2.4x slower decode).
//! - **Big prompt batches**: every batch streams each expert to the GPU once, so larger batches prefill faster, as long as VRAM
//!   holds the larger compute buffer (it grows with the batch and each slot's context); the launch steps down when it does not.

use std::path::Path;

/// Bytes of routed-expert tensors and of everything else in a GGUF (all split parts).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Layout {
    pub expert_bytes: u64,
    pub other_bytes: u64,
}

/// A routed-expert tensor, as llama.cpp's `--cpu-moe` matches them (`ffn_{up,down,gate,gate_up}_exps`, not the shared
/// experts `*_shexp`).
pub fn is_expert(name: &str) -> bool {
    name.contains("_exps") && !name.contains("shexp")
}

/// Expert / other bytes of a GGUF and its split parts; None when a file is not a readable GGUF.
pub fn layout(first: &Path) -> Option<Layout> {
    let name = first.file_name()?.to_string_lossy().into_owned();
    let dir = first.parent().unwrap_or(Path::new("."));
    let mut out = Layout::default();
    for part in crate::run::split_parts(&name) {
        let l = part_layout(&dir.join(part))?;
        out.expert_bytes += l.expert_bytes;
        out.other_bytes += l.other_bytes;
    }
    Some(out)
}

fn part_layout(p: &Path) -> Option<Layout> {
    use std::io::{BufReader, Read, Seek};
    fn u32_(r: &mut impl Read) -> Option<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).ok()?;
        Some(u32::from_le_bytes(b))
    }
    fn u64_(r: &mut impl Read) -> Option<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b).ok()?;
        Some(u64::from_le_bytes(b))
    }
    fn string(r: &mut impl Read) -> Option<String> {
        let n = u64_(r)?;
        if n > 1 << 20 {
            return None;
        }
        let mut b = vec![0u8; n as usize];
        r.read_exact(&mut b).ok()?;
        Some(String::from_utf8_lossy(&b).into_owned())
    }
    fn width(ty: u32) -> Option<u64> {
        match ty {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        }
    }
    // a value of type `ty`; returns it as u64 when it is an unsigned scalar (for general.alignment)
    fn value(r: &mut BufReader<std::fs::File>, ty: u32, depth: u8) -> Option<Option<u64>> {
        match ty {
            8 => {
                let n = u64_(r)?;
                r.seek_relative(i64::try_from(n).ok()?).ok()?;
                Some(None)
            }
            9 => {
                if depth > 2 {
                    return None;
                }
                let et = u32_(r)?;
                let n = u64_(r)?;
                match width(et) {
                    Some(w) => r.seek_relative(i64::try_from(n.checked_mul(w)?).ok()?).ok()?,
                    None => {
                        for _ in 0..n {
                            value(r, et, depth + 1)?;
                        }
                    }
                }
                Some(None)
            }
            4 => Some(Some(u32_(r)? as u64)),
            10 => Some(Some(u64_(r)?)),
            t => {
                let w = width(t)?;
                r.seek_relative(w as i64).ok()?;
                Some(None)
            }
        }
    }
    let f = std::fs::File::open(p).ok()?;
    let file_len = f.metadata().ok()?.len();
    let mut r = BufReader::with_capacity(1 << 16, f);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" || u32_(&mut r)? < 2 {
        return None;
    }
    let (n_tensors, n_kv) = (u64_(&mut r)?, u64_(&mut r)?);
    if n_tensors > 1 << 24 || n_kv > 1 << 24 {
        return None;
    }
    let mut align = 32u64;
    for _ in 0..n_kv {
        let key = string(&mut r)?;
        let ty = u32_(&mut r)?;
        let v = value(&mut r, ty, 0)?;
        if key == "general.alignment" {
            align = v.filter(|a| *a > 0).unwrap_or(32);
        }
    }
    let mut ts: Vec<(u64, bool)> = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = string(&mut r)?;
        let nd = u32_(&mut r)?;
        if nd > 8 {
            return None;
        }
        for _ in 0..nd {
            u64_(&mut r)?;
        }
        u32_(&mut r)?; // type
        ts.push((u64_(&mut r)?, is_expert(&name)));
    }
    let data = r.stream_position().ok()?.div_ceil(align) * align;
    ts.sort_by_key(|t| t.0);
    let mut out = Layout::default();
    for (i, (off, exp)) in ts.iter().enumerate() {
        let end = ts.get(i + 1).map(|t| t.0).unwrap_or(file_len.saturating_sub(data));
        let b = end.saturating_sub(*off);
        if *exp {
            out.expert_bytes += b;
        } else {
            out.other_bytes += b;
        }
    }
    Some(out)
}

/// A NUMA node to pin the server to: its number, physical cores, and memory free for the experts (MiB).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node {
    pub id: u32,
    pub cores: u32,
    pub free_mib: u64,
}

/// The NUMA nodes of this machine (Linux; empty elsewhere or on one node). Free memory counts the page cache that can be
/// dropped (inactive file pages) as free.
pub fn nodes() -> Vec<Node> {
    let mut out = vec![];
    let Ok(rd) = std::fs::read_dir("/sys/devices/system/node") else { return out };
    for e in rd.flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        let Some(id) = n.strip_prefix("node").and_then(|x| x.parse::<u32>().ok()) else { continue };
        let mem = std::fs::read_to_string(e.path().join("meminfo")).unwrap_or_default();
        let kb = |k: &str| {
            mem.lines().find(|l| l.contains(&format!(" {k}:"))).and_then(|l| l.split_whitespace().rev().nth(1)).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0)
        };
        let cpus = parse_cpulist(&std::fs::read_to_string(e.path().join("cpulist")).unwrap_or_default());
        let mut cores = std::collections::HashSet::new();
        for c in &cpus {
            let t = format!("/sys/devices/system/cpu/cpu{c}/topology");
            let core = std::fs::read_to_string(format!("{t}/core_id")).unwrap_or_default();
            let pkg = std::fs::read_to_string(format!("{t}/physical_package_id")).unwrap_or_default();
            cores.insert((pkg.trim().to_string(), core.trim().to_string()));
        }
        if cpus.is_empty() {
            continue; // memory-only node (CXL, persistent memory as RAM)
        }
        out.push(Node { id, cores: cores.len() as u32, free_mib: (kb("MemFree") + kb("Inactive(file)")) / 1024 });
    }
    out.sort_by_key(|n| n.id);
    if out.len() < 2 {
        out.clear();
    }
    out
}

/// "0-19,40-59" -> [0..=19, 40..=59]
pub fn parse_cpulist(s: &str) -> Vec<u32> {
    let mut v = vec![];
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.parse::<u32>(), b.parse::<u32>()) {
                    v.extend(a..=b);
                }
            }
            None => v.extend(part.parse::<u32>().ok()),
        }
    }
    v
}

/// How to launch a mixture-of-experts model whose experts live in RAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub layout: Layout,
    /// load the experts into memory (repacked), rather than map the file
    pub load: bool,
    /// pin threads and memory to this node
    pub node: Option<Node>,
    /// prompt batch to start from (stepped down when VRAM cannot hold its compute buffer)
    pub ubatch: u32,
}

/// The hybrid plan, when it applies: a GPU that is not unified memory, a model with routed experts that does not fit the free
/// VRAM whole, but whose trunk does with room for the cache and compute buffers (`reserve_mib`).
pub fn plan(l: Layout, vram_free_mib: u64, ram_avail_mib: u64, reserve_mib: u64, nodes: &[Node]) -> Option<Plan> {
    let mib = |b: u64| b.div_ceil(1 << 20);
    if l.expert_bytes == 0 || vram_free_mib == 0 || mib(l.expert_bytes + l.other_bytes) + reserve_mib <= vram_free_mib {
        return None;
    }
    if mib(l.other_bytes) + reserve_mib > vram_free_mib {
        return None;
    }
    let need = mib(l.expert_bytes) * 21 / 20;
    // a node that holds the experts with a tenth of the machine's RAM to spare stays free for everything else
    let node = nodes.iter().filter(|n| n.free_mib >= need).max_by_key(|n| n.free_mib).cloned();
    let load = ram_avail_mib == 0 || need <= ram_avail_mib * 9 / 10;
    let headroom = vram_free_mib.saturating_sub(mib(l.other_bytes) + reserve_mib);
    let ubatch = if headroom >= 4096 { 4096 } else if headroom >= 1536 { 2048 } else { 1024 };
    Some(Plan { layout: l, load, node: node.filter(|_| load), ubatch })
}

/// llama-server options for the plan, leaving out what the user set after `--`. `load_mode` says the build takes
/// `--load-mode` (else `--no-mmap`).
pub fn server_args(p: &Plan, load_mode: bool, extra: &[String]) -> Vec<String> {
    let has = |names: &[&str]| extra.iter().any(|x| names.contains(&x.as_str()) || names.iter().any(|n| x.starts_with(&format!("{n}="))));
    let mut out: Vec<String> = vec![];
    let placed = has(&["-ngl", "--n-gpu-layers", "--gpu-layers", "-ot", "--override-tensor", "-cmoe", "--cpu-moe", "-ncmoe", "--n-cpu-moe"]);
    if !placed {
        out.extend(["-ngl", "999", "--cpu-moe"].map(String::from));
    }
    if p.load && !has(&["-lm", "--load-mode", "--mmap", "--no-mmap", "--mlock", "-dio", "--direct-io"]) {
        if load_mode {
            out.extend(["-lm", "none"].map(String::from));
        } else {
            out.push("--no-mmap".into());
        }
    }
    if let Some(n) = &p.node {
        if !has(&["--numa"]) {
            out.extend(["--numa", "numactl"].map(String::from));
        }
        if !has(&["-t", "--threads"]) {
            out.extend(["-t".into(), n.cores.max(1).to_string()]);
        }
    }
    if !has(&["-ub", "--ubatch-size"]) {
        out.extend(["-ub".into(), p.ubatch.to_string()]);
    }
    if !has(&["-b", "--batch-size"]) {
        out.extend(["-b".into(), p.ubatch.to_string()]);
    }
    out
}

/// `numactl` prefix binding the server's threads to the plan's node and preferring memory there (a short node spills over
/// instead of failing); None without a node or without numactl.
pub fn numactl_prefix(p: &Plan) -> Option<Vec<String>> {
    let n = p.node.as_ref()?;
    let bin = which("numactl")?;
    Some(vec![bin, format!("--cpunodebind={}", n.id), format!("--preferred={}", n.id)])
}

fn which(name: &str) -> Option<String> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(name)).find(|f| f.is_file()).map(|f| f.to_string_lossy().into_owned())
}

/// Halve the prompt batch in a llama-server argument list (both -ub and -b); false at 512 or when none is set.
pub fn halve_ubatch(args: &mut [String]) -> Option<u32> {
    let mut new = None;
    for flag in ["-ub", "--ubatch-size", "-b", "--batch-size"] {
        if let Some(i) = args.iter().position(|a| a == flag) {
            if let Some(v) = args.get(i + 1).and_then(|v| v.parse::<u32>().ok()) {
                if v <= 512 {
                    return None;
                }
                args[i + 1] = (v / 2).to_string();
                new = Some(v / 2);
            }
        }
    }
    new
}

/// llama.cpp's log line when the compute buffers for the prompt batch do not fit beside the weights and the cache.
pub fn compute_oom(log: &str) -> bool {
    log.contains("failed to allocate compute pp buffers") || log.contains("failed to allocate compute buffers")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gguf(path: &Path, tensors: &[(&str, u64)]) {
        // minimal GGUF v3: one kv (general.alignment = 32), tensors laid out back to back with the given sizes
        let mut h: Vec<u8> = b"GGUF".to_vec();
        h.extend(3u32.to_le_bytes());
        h.extend((tensors.len() as u64).to_le_bytes());
        h.extend(1u64.to_le_bytes());
        let key = b"general.alignment";
        h.extend((key.len() as u64).to_le_bytes());
        h.extend(key);
        h.extend(4u32.to_le_bytes());
        h.extend(32u32.to_le_bytes());
        let mut off = 0u64;
        for (n, b) in tensors {
            h.extend((n.len() as u64).to_le_bytes());
            h.extend(n.as_bytes());
            h.extend(1u32.to_le_bytes());
            h.extend(b.to_le_bytes());
            h.extend(0u32.to_le_bytes());
            h.extend(off.to_le_bytes());
            off += b.div_ceil(32) * 32;
        }
        while h.len() % 32 != 0 {
            h.push(0);
        }
        h.resize(h.len() + off as usize, 0);
        std::fs::write(path, h).unwrap();
    }

    #[test]
    fn splits_expert_and_trunk_bytes_across_parts() {
        let d = std::env::temp_dir().join(format!("tb-moe-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let a = d.join("m-00001-of-00002.gguf");
        gguf(&a, &[("token_embd.weight", 640), ("blk.0.ffn_up_exps.weight", 4096), ("blk.0.ffn_up_shexp.weight", 96)]);
        gguf(&d.join("m-00002-of-00002.gguf"), &[("blk.1.ffn_down_exps.weight", 2048), ("output.weight", 64)]);
        let l = layout(&a).unwrap();
        assert_eq!(l, Layout { expert_bytes: 4096 + 2048, other_bytes: 640 + 96 + 64 });
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn plans_only_models_that_need_it() {
        let gb = |x: u64| x << 30;
        let nemo = Layout { expert_bytes: gb(46), other_bytes: gb(4) };
        let nodes = vec![Node { id: 0, cores: 20, free_mib: 52_000 }, Node { id: 1, cores: 20, free_mib: 85_000 }];
        let p = plan(nemo, 12_000, 140_000, 2048, &nodes).unwrap();
        assert!(p.load);
        assert_eq!(p.node.as_ref().map(|n| n.id), Some(1), "the node with the most free memory");
        assert_eq!(p.ubatch, 4096);
        // fits the GPU whole: no plan
        assert!(plan(Layout { expert_bytes: gb(6), other_bytes: gb(2) }, 24_000, 64_000, 2048, &nodes).is_none());
        // dense model: no plan
        assert!(plan(Layout { expert_bytes: 0, other_bytes: gb(40) }, 12_000, 64_000, 2048, &nodes).is_none());
        // trunk does not fit: no plan
        assert!(plan(Layout { expert_bytes: gb(100), other_bytes: gb(11) }, 12_000, 140_000, 2048, &nodes).is_none());
        // experts larger than RAM: mapped (streamed), not pinned
        let p = plan(Layout { expert_bytes: gb(200), other_bytes: gb(4) }, 12_000, 140_000, 2048, &nodes).unwrap();
        assert!(!p.load && p.node.is_none());
        // a smaller card: smaller batch
        assert_eq!(plan(nemo, 7_000, 140_000, 2048, &nodes).unwrap().ubatch, 1024);
    }

    #[test]
    fn server_args_respect_the_users_flags() {
        let p = Plan { layout: Layout::default(), load: true, node: Some(Node { id: 1, cores: 20, free_mib: 1 }), ubatch: 4096 };
        let a = server_args(&p, true, &[]);
        assert_eq!(a.join(" "), "-ngl 999 --cpu-moe -lm none --numa numactl -t 20 -ub 4096 -b 4096");
        let a = server_args(&p, false, &["-ncmoe".into(), "30".into(), "-t".into(), "8".into(), "-ub=512".into()]);
        assert_eq!(a.join(" "), "--no-mmap --numa numactl -b 4096");
        let mut v: Vec<String> = a;
        assert_eq!(halve_ubatch(&mut v), Some(2048));
        assert_eq!(v.join(" "), "--no-mmap --numa numactl -b 2048");
    }

    #[test]
    fn reads_cpu_lists() {
        assert_eq!(parse_cpulist("0-2,8,10-11\n"), vec![0, 1, 2, 8, 10, 11]);
        assert!(parse_cpulist("").is_empty());
    }

    #[test]
    fn spots_compute_buffer_failures() {
        assert!(compute_oom("E llama_init_from_model: failed to initialize the context: failed to allocate compute pp buffers"));
        assert!(!compute_oom("I srv load_model: initializing"));
    }
}

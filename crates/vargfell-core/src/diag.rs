//! On-device diagnostics for the Poco F6 (and other phones): what
//! HyperOS/Android expose about memory, swap ("Memory extension"), core clocks,
//! temperatures and the NPU. Served at `/v1/diag` and used by the app's Speed test.

use serde_json::{json, Value};
use std::fs::File;
use std::path::Path;

fn kv_file(path: &str) -> Vec<(String, u64)> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let (k, v) = l.split_once(':')?;
            let n = v.trim().split_whitespace().next()?.parse().ok()?;
            Some((k.trim().to_string(), n))
        })
        .collect()
}
fn get(v: &[(String, u64)], k: &str) -> u64 {
    v.iter().find(|x| x.0 == k).map(|x| x.1).unwrap_or(0)
}
fn read_trim(p: impl AsRef<Path>) -> Option<String> {
    Some(std::fs::read_to_string(p).ok()?.trim().to_string())
}

/// Memory picture in GB, including whether swap reaches flash ("Memory extension").
pub fn memory() -> Value {
    let m = kv_file("/proc/meminfo");
    let me = kv_file("/proc/self/status");
    let gb = |kb: u64| (kb as f64 / 1048576.0 * 100.0).round() / 100.0;
    let swap_total = get(&m, "SwapTotal");
    let mut zram = 0u64;
    for i in 0..4 {
        if let Some(s) = read_trim(format!("/sys/block/zram{i}/disksize")) {
            zram += s.parse::<u64>().unwrap_or(0) / 1024;
        }
    }
    let flash_swap = swap_total.saturating_sub(zram);
    json!({
        "total_gb": gb(get(&m, "MemTotal")), "available_gb": gb(get(&m, "MemAvailable")),
        "swap_total_gb": gb(swap_total), "swap_free_gb": gb(get(&m, "SwapFree")),
        "zram_gb": gb(zram), "flash_swap_gb": gb(flash_swap),
        "engine_rss_gb": gb(get(&me, "VmRSS")), "engine_swapped_gb": gb(get(&me, "VmSwap")),
    })
}

pub fn cpus() -> Value {
    let t = crate::cpu::topology();
    let v: Vec<Value> = t
        .possible
        .iter()
        .map(|&c| {
            let f = |x: &str| read_trim(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/{x}")).and_then(|s| s.parse::<u64>().ok());
            json!({"cpu": c, "big": t.big_all.contains(&c), "allowed": t.allowed.contains(&c), "cur_mhz": f("scaling_cur_freq").map(|k| k / 1000),
                   "max_mhz": f("cpuinfo_max_freq").map(|k| k / 1000), "cap_mhz": f("scaling_max_freq").map(|k| k / 1000)})
        })
        .collect();
    json!(v)
}

pub fn thermal() -> Value {
    let mut out = Vec::new();
    for i in 0..120 {
        let d = format!("/sys/class/thermal/thermal_zone{i}");
        let Some(ty) = read_trim(format!("{d}/type")) else { continue };
        let l = ty.to_lowercase();
        if !(l.contains("cpu") || l.contains("gpu") || l.contains("skin") || l.contains("nsp") || l.contains("ddr") || l.contains("batt") || l.contains("ufs") || l.contains("quiet") || l.contains("xo")) {
            continue;
        }
        if let Some(t) = read_trim(format!("{d}/temp")).and_then(|s| s.parse::<i64>().ok()) {
            let c = if t > 1000 { t as f64 / 1000.0 } else { t as f64 };
            out.push(json!({"zone": ty, "c": (c * 10.0).round() / 10.0}));
        }
    }
    json!(out)
}

/// Can this process reach the Hexagon NPU at all?
pub fn npu() -> Value {
    let nodes = ["/dev/fastrpc-cdsp", "/dev/fastrpc-cdsp-secure", "/dev/adsprpc-smd"];
    let mut found = Vec::new();
    for n in nodes {
        if Path::new(n).exists() {
            let ok = File::open(n).is_ok();
            found.push(json!({"node": n, "openable": ok}));
        }
    }
    let lib = ["/vendor/lib64/libcdsprpc.so", "/system/vendor/lib64/libcdsprpc.so"].iter().any(|p| Path::new(p).exists());
    let usable = found.iter().any(|f| f["openable"].as_bool() == Some(true)) && lib;
    json!({"hexagon": "v73 (Snapdragon 8s Gen 3)", "devices": found, "fastrpc_lib": lib, "reachable": usable,
           "used": false,
           "why_not_used": "No NPU backend yet: HyperOS blocks custom NPU code from apps (unsigned PD), so the engine runs on the CPU."})
}

pub fn system() -> Value {
    json!({
        "memory": memory(), "cpus": cpus(), "thermal": thermal(), "npu": npu(),
        "topology": crate::cpu::describe(),
        "allowed_cpus": crate::cpu::allowed_key(),
        "affinity_now": crate::cpu::format_cpulist(&crate::cpu::affinity_now()),
        "cpus_allowed_list": crate::cpu::status_allowed(),
        "cpuset": crate::cpu::cpuset_name(),
        "default_threads": crate::cpu::default_threads(),
        "pid": std::process::id(),
    })
}

/// A short plain-text report the user can paste back.
pub fn text_report(v: &Value) -> String {
    let mut s = String::new();
    let m = &v["system"]["memory"];
    s += &format!("RAM: {} GB total, {} GB free. Swap {} GB (on flash: {} GB). Engine swapped out: {} GB\n",
        m["total_gb"], m["available_gb"], m["swap_total_gb"], m["flash_swap_gb"], m["engine_swapped_gb"]);
    s += &format!("NPU reachable: {}\n", v["system"]["npu"]["reachable"]);
    s += &format!(
        "CPUs allowed: {} (kernel: {}, cpuset {}), default threads {}, pid {}\n",
        v["system"]["allowed_cpus"].as_str().unwrap_or("?"),
        v["system"]["cpus_allowed_list"].as_str().unwrap_or("?"),
        v["system"]["cpuset"].as_str().unwrap_or("?"),
        v["system"]["default_threads"],
        v["system"]["pid"]
    );
    if let Some(cpus) = v["system"]["cpus"].as_array() {
        let f: Vec<String> = cpus.iter().map(|c| format!("{}/{}", c["cur_mhz"], c["cap_mhz"])).collect();
        s += &format!("Clocks MHz (now/cap): {}\n", f.join(" "));
    }
    if let Some(th) = v["system"]["thermal"].as_array() {
        let f: Vec<String> = th.iter().take(12).map(|z| format!("{} {}C", z["zone"].as_str().unwrap_or(""), z["c"])).collect();
        if !f.is_empty() {
            s += &format!("Temps: {}\n", f.join(", "));
        }
    }
    if let Some(g) = v.get("generate") {
        s += &format!("Generate: {}\n", g);
    }
    s
}

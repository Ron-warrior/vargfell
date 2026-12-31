//! CPU topology for big.LITTLE phones. On the Snapdragon 8s Gen 3 (Poco F6)
//! that is 1x Cortex-X4 + 4x Cortex-A720 ("big", compute) and 3x Cortex-A520
//! ("little"). Compute threads are kept on the big cores.
//!
//! The topology is built from the *possible* CPUs (/sys/devices/system/cpu/possible),
//! not from available_parallelism(): Android may start a process inside a
//! restricted cpuset (the user's phone gave the old child process only
//! 3x A520 + 1x A720), and then available_parallelism() reports 4 and the
//! CPU numbers no longer line up. Each set below is intersected with the CPUs
//! this process is actually allowed to run on (sched_getaffinity at start-up).

use std::sync::OnceLock;

pub struct Topology {
    /// every CPU the kernel knows about
    pub possible: Vec<usize>,
    /// CPUs this process may run on (affinity at start-up)
    pub allowed: Vec<usize>,
    /// allowed big cores (compute)
    pub big: Vec<usize>,
    /// allowed little cores
    pub little: Vec<usize>,
    /// big cores of the SoC, allowed or not
    pub big_all: Vec<usize>,
}

fn read_num(path: String) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// Parse a kernel CPU list such as "0-3,5,7-8".
pub fn parse_cpulist(s: &str) -> Vec<usize> {
    let mut v = Vec::new();
    for part in s.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        match part.split_once('-') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                    v.extend(a..=b);
                }
            }
            None => {
                if let Ok(a) = part.parse() {
                    v.push(a);
                }
            }
        }
    }
    v.sort();
    v.dedup();
    v
}

/// Format a CPU list compactly ("0-3,7").
pub fn format_cpulist(v: &[usize]) -> String {
    let mut out = Vec::new();
    let mut i = 0;
    while i < v.len() {
        let mut j = i;
        while j + 1 < v.len() && v[j + 1] == v[j] + 1 {
            j += 1;
        }
        out.push(if j > i { format!("{}-{}", v[i], v[j]) } else { v[i].to_string() });
        i = j + 1;
    }
    out.join(",")
}

pub fn possible_cpus() -> Vec<usize> {
    let v = std::fs::read_to_string("/sys/devices/system/cpu/possible").map(|s| parse_cpulist(&s)).unwrap_or_default();
    if v.is_empty() {
        let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        (0..n).collect()
    } else {
        v
    }
}

/// CPUs the calling thread may run on right now.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn affinity_now() -> Vec<usize> {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return possible_cpus();
        }
        (0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).collect()
    }
}
#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub fn affinity_now() -> Vec<usize> {
    possible_cpus()
}

/// The cgroup cpuset this process lives in (Android: /top-app, /foreground, /background, ...).
pub fn cpuset_name() -> String {
    std::fs::read_to_string("/proc/self/cpuset").map(|s| s.trim().to_string()).unwrap_or_default()
}

/// Cpus_allowed_list from /proc/self/status (what the kernel says, independent of our pinning).
pub fn status_allowed() -> String {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("Cpus_allowed_list:")).map(|l| l["Cpus_allowed_list:".len()..].trim().to_string()))
        .unwrap_or_default()
}

pub fn topology() -> &'static Topology {
    static T: OnceLock<Topology> = OnceLock::new();
    T.get_or_init(|| {
        let possible = possible_cpus();
        // affinity of the first thread that asks (before any pinning)
        let mut allowed: Vec<usize> = affinity_now().into_iter().filter(|c| possible.contains(c)).collect();
        if allowed.is_empty() {
            allowed = possible.clone();
        }
        let mut caps: Vec<(usize, u64)> = Vec::new();
        for &c in &possible {
            let cap = read_num(format!("/sys/devices/system/cpu/cpu{c}/cpu_capacity"))
                .or_else(|| read_num(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq")))
                .unwrap_or(1024);
            caps.push((c, cap));
        }
        let max = caps.iter().map(|x| x.1).max().unwrap_or(1);
        let big_all: Vec<usize> = caps.iter().filter(|x| x.1 * 10 >= max * 7).map(|x| x.0).collect();
        let little_all: Vec<usize> = caps.iter().filter(|x| x.1 * 10 < max * 7).map(|x| x.0).collect();
        let mut big: Vec<usize> = big_all.iter().copied().filter(|c| allowed.contains(c)).collect();
        let mut little: Vec<usize> = little_all.iter().copied().filter(|c| allowed.contains(c)).collect();
        if big.is_empty() {
            // no big core allowed: compute wherever we may run
            big = allowed.clone();
        }
        if little.is_empty() {
            little = big.clone();
        }
        Topology { possible, allowed, big, little, big_all }
    })
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn pin(cpus: &[usize]) {
    if cpus.is_empty() {
        return;
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus {
            libc::CPU_SET(c, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn pin(_: &[usize]) {}

pub fn pin_current_to_big() {
    if std::env::var_os("VARGFELL_NO_PIN").is_none() {
        pin(&topology().big);
    }
}
pub fn pin_current_to_all() {
    if std::env::var_os("VARGFELL_NO_PIN").is_none() {
        pin(&topology().allowed);
    }
}

/// Pin the calling thread to `cpus` (no-op when empty or VARGFELL_NO_PIN is set).
pub fn pin_current_to(cpus: &[usize]) {
    if std::env::var_os("VARGFELL_NO_PIN").is_none() {
        pin(cpus);
    }
}

/// `cpus` sorted fastest first (cpu_capacity, else cpuinfo_max_freq; ties keep the higher CPU number first,
/// which is where Snapdragon puts its prime core).
pub fn by_capacity(cpus: &[usize]) -> Vec<usize> {
    let mut v: Vec<(usize, u64)> = cpus
        .iter()
        .map(|&c| {
            let cap = read_num(format!("/sys/devices/system/cpu/cpu{c}/cpu_capacity"))
                .or_else(|| read_num(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq")))
                .unwrap_or(0);
            (c, cap)
        })
        .collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(b.0.cmp(&a.0)));
    v.into_iter().map(|x| x.0).collect()
}

/// Default compute threads: one per allowed big core; when the cpuset leaves
/// fewer than two big cores, every allowed core.
pub fn default_threads() -> usize {
    let t = topology();
    if t.big.len() >= 2 && t.big.iter().all(|c| t.big_all.contains(c)) {
        t.big.len()
    } else {
        t.allowed.len().max(1)
    }
}

/// Key under which tuned thread counts are stored: they only hold for the same allowed set.
pub fn allowed_key() -> String {
    format_cpulist(&topology().allowed)
}

pub fn describe() -> String {
    let t = topology();
    format!(
        "possible {}, allowed {} (cpuset {}), big {:?} of {:?}, little {:?}",
        format_cpulist(&t.possible),
        format_cpulist(&t.allowed),
        if cpuset_name().is_empty() { "?".into() } else { cpuset_name() },
        t.big,
        t.big_all,
        t.little
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cpulists() {
        assert_eq!(parse_cpulist("0-3,5,7-8\n"), vec![0, 1, 2, 3, 5, 7, 8]);
        assert_eq!(format_cpulist(&[0, 1, 2, 3, 5, 7, 8]), "0-3,5,7-8");
        assert_eq!(parse_cpulist(""), Vec::<usize>::new());
    }
}

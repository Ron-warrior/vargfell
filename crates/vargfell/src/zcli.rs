//! vgfz commands: zpack (lossless container), zcat (decode to a file/stdout),
//! zverify (bytewise against the plain file), zbench (decode throughput).
use vargfell_core::zfile::{self, ZFile};
use std::io::Write;
use std::path::Path;

fn arg<'a>(a: &'a [String], k: &str) -> Option<&'a str> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).map(|s| s.as_str())
}
fn threads(a: &[String]) -> usize {
    arg(a, "--threads").and_then(|x| x.parse().ok()).unwrap_or(2)
}

pub fn cmd_zpack(rest: &[String]) {
    if rest.len() < 2 {
        eprintln!("vargfell zpack <in.vgf|in.ple> <out> [--threads N]");
        std::process::exit(2);
    }
    if let Err(e) = zfile::pack(Path::new(&rest[0]), Path::new(&rest[1]), threads(rest), |m| eprintln!("[zpack] {m}")) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// Decode the whole file in order (256 MB steps); calls f on each piece; returns hash64.
fn stream(z: &ZFile, th: usize, mut f: impl FnMut(&[u8])) -> u64 {
    let step = 64u64 << 20;
    let mut h = zfile::HASH0;
    let mut buf = vec![0u8; step as usize];
    let mut o = 0u64;
    // hash64 chains per chunk in the packer; replay the same chunk boundaries
    let mut bounds: Vec<u64> = Vec::new();
    for s in &z.segs {
        let mut p = s.raw_off;
        while p < s.raw_off + s.raw_len {
            bounds.push(p);
            p += s.chunk as u64;
        }
    }
    bounds.push(z.raw_len);
    let mut bi = 0usize;
    let t = std::time::Instant::now();
    let mut last = std::time::Instant::now();
    while o < z.raw_len {
        let n = step.min(z.raw_len - o) as usize;
        z.read_at_par(&mut buf[..n], o, th).expect("decode");
        // hash per chunk
        while bi + 1 < bounds.len() && bounds[bi + 1] <= o + n as u64 {
            let a = (bounds[bi] - o) as usize;
            let b = (bounds[bi + 1] - o) as usize;
            h = zfile::hash64(h, &buf[a..b]);
            bi += 1;
        }
        // leftover partial chunk at the end of this step: re-read next step from its start
        let keep_from = bounds[bi];
        f(&buf[..(keep_from - o) as usize]);
        o = keep_from;
        if last.elapsed().as_secs() >= 60 {
            eprintln!("[z] {:.2}/{:.2} GB ({:.0}s)", o as f64 / 1e9, z.raw_len as f64 / 1e9, t.elapsed().as_secs_f64());
            last = std::time::Instant::now();
        }
    }
    h
}

pub fn cmd_zcat(rest: &[String]) {
    let z = ZFile::open(Path::new(&rest[0])).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1)
    });
    let to = rest.get(1).map(|s| s.as_str()).unwrap_or("-");
    let mut out: Box<dyn Write> = if to == "-" || to.starts_with("--") { Box::new(std::io::BufWriter::with_capacity(8 << 20, std::io::stdout())) } else { Box::new(std::fs::File::create(to).unwrap()) };
    let h = stream(&z, threads(rest), |b| out.write_all(b).unwrap());
    out.flush().unwrap();
    eprintln!("[zcat] {} bytes, hash {h:016x} (stored {:016x}) {}", z.raw_len, z.hash, if h == z.hash { "OK" } else { "MISMATCH" });
    if h != z.hash {
        std::process::exit(1);
    }
}

/// zverify <z> [plain]: decode everything and check the stored hash; with a plain
/// file also compare every byte.
pub fn cmd_zverify(rest: &[String]) {
    let z = ZFile::open(Path::new(&rest[0])).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1)
    });
    let plain = rest.get(1).filter(|s| !s.starts_with("--")).map(|p| std::fs::File::open(p).unwrap());
    if let Some(p) = &plain {
        assert_eq!(p.metadata().unwrap().len(), z.raw_len, "length differs");
    }
    let mut pos = 0u64;
    let mut diff = 0u64;
    let mut cmp = Vec::new();
    let h = stream(&z, threads(rest), |b| {
        if let Some(p) = &plain {
            cmp.resize(b.len(), 0);
            use std::os::unix::io::AsRawFd;
            vargfell_core::qwen4::store::pread_retry(p.as_raw_fd(), &mut cmp, pos).unwrap();
            if cmp[..] != *b {
                diff += 1;
                eprintln!("[zverify] MISMATCH in [{pos}, {})", pos + b.len() as u64);
            }
        }
        pos += b.len() as u64;
    });
    let ok = h == z.hash && diff == 0 && pos == z.raw_len;
    println!("{}", serde_json::json!({"file": rest[0], "raw_len": z.raw_len, "compressed_len": std::fs::metadata(&rest[0]).unwrap().len(),
        "hash": format!("{h:016x}"), "stored_hash": format!("{:016x}", z.hash), "bytewise_checked": plain.is_some(), "mismatched_pieces": diff, "ok": ok}));
    if !ok {
        std::process::exit(1);
    }
}

/// zbench <z> [--mb N] [--threads N]: decode throughput from RAM (compressed chunks
/// read once, then decoded repeatedly) on 1 thread and on N threads.
pub fn cmd_zbench(rest: &[String]) {
    let z = ZFile::open(Path::new(&rest[0])).unwrap();
    let mb: u64 = arg(rest, "--mb").and_then(|x| x.parse().ok()).unwrap_or(128);
    let seg = if let Some(n) = arg(rest, "--seg") { z.segs.iter().find(|s| s.name == n).unwrap().clone() } else { z.segs.iter().filter(|s| s.q8).max_by_key(|s| s.raw_len).unwrap().clone() };
    let len = (mb << 20).min(seg.raw_len) / seg.chunk as u64 * seg.chunk as u64;
    let c0 = seg.first;
    let c1 = c0 + (len / seg.chunk as u64) as usize;
    let a = if c0 == 0 { 16 } else { z.ends[c0 - 1] };
    let b = z.ends[c1 - 1];
    let mut comp = vec![0u8; (b - a) as usize];
    vargfell_core::qwen4::store::pread_retry(std::os::unix::io::AsRawFd::as_raw_fd(&z.file), &mut comp, a).unwrap();
    let t = seg.tables.as_ref().unwrap();
    let mut out = vec![0u8; len as usize];
    let run = |th: usize, out: &mut [u8]| -> f64 {
        let base = out.as_mut_ptr() as usize;
        let next = std::sync::atomic::AtomicUsize::new(c0);
        let t0 = std::time::Instant::now();
        std::thread::scope(|s| {
            for _ in 0..th {
                s.spawn(|| loop {
                    let c = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if c >= c1 {
                        break;
                    }
                    let ca = if c == 0 { 16 } else { z.ends[c - 1] };
                    let src = &comp[(ca - a) as usize..(z.ends[c] - a) as usize];
                    let d = unsafe { std::slice::from_raw_parts_mut((base + (c - c0) * seg.chunk) as *mut u8, seg.chunk) };
                    assert!(zfile::decode_q8(src, t, d));
                });
            }
        });
        t0.elapsed().as_secs_f64()
    };
    run(1, &mut out); // warm
    let mut best1 = f64::MAX;
    for _ in 0..3 {
        best1 = best1.min(run(1, &mut out));
    }
    let th = threads(rest);
    let mut bestn = f64::MAX;
    for _ in 0..3 {
        bestn = bestn.min(run(th, &mut out));
    }
    let mut cp = vec![0u8; len as usize];
    let t0 = std::time::Instant::now();
    cp.copy_from_slice(&out);
    let memcpy = t0.elapsed().as_secs_f64();
    println!("{}", serde_json::json!({"segment": seg.name, "raw_mb": len as f64 / 1048576.0, "ratio": len as f64 / comp.len() as f64,
        "decode_1t_MBps": len as f64 / 1e6 / best1, "decode_nt_MBps": len as f64 / 1e6 / bestn, "threads": th, "memcpy_MBps": len as f64 / 1e6 / memcpy,
        "ns_per_symbol_1t": best1 * 1e9 / len as f64}));
}

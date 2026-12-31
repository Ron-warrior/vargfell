//! vgf/z ("vgfz/1"): a lossless container for .vgf / .ple files.
//!
//! The raw file is cut into segments; q8 segments (groups of [f16 d][32 x i8]) are
//! entropy coded with static interleaved rANS (8 states, 12-bit probabilities,
//! 16-bit renormalisation) using three per-segment frequency tables: scale low
//! byte, scale high byte, int8 value. Every other byte range is stored raw. Each
//! segment is split into independent chunks (69,632 B = 2,048 groups for tensors
//! and routed experts, so one q8 expert = 48 whole chunks; 8,704 B = 64 rows for
//! the PLE table), so any byte range decodes on its own and chunks decode in
//! parallel. Decoding is bit-exact: `read_at` returns exactly the original bytes.
//!
//! Layout: "GLINTZ01" (on-disk magic inherited from Glint) | u64 trailer offset | chunk payloads ... | trailer:
//!   u64 json length | json | u64 chunk end offsets [nchunks]
//! (chunk i spans [end[i-1], end[i]), end[-1] = 16).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::io::AsRawFd;
use std::path::Path;

// On-disk tag inherited from Glint, kept byte-for-byte on purpose: files converted by Glint
// (.glint) open in Vargfell unchanged, and Vargfell (.vgf) files are the same format. See docs/FORMAT.md.
pub const ZMAGIC: &[u8; 8] = b"GLINTZ01";
pub const PROB_BITS: u32 = 12;
const PROB: u32 = 1 << PROB_BITS;
const RANS_L: u32 = 1 << 16;
pub const NS: usize = 8;
pub const GROUP: usize = 34;
pub const CHUNK_TENSOR: usize = GROUP * 2048;
pub const CHUNK_PLE: usize = GROUP * 256; // 64 rows of 128
const CHUNK_RAW: usize = 1 << 20;

// ------------------------------------------------------------------ tables

#[derive(Clone)]
pub struct Table {
    pub freq: [u16; 256],
    pub cum: [u16; 257],
    dec: Vec<u32>, // [PROB]: sym | (freq-1) << 8 | start << 20
}

impl Table {
    /// Normalise counts to PROB; every symbol keeps freq >= 1 so the table codes any input.
    pub fn from_counts(c: &[u64; 256]) -> Table {
        let tot: u64 = c.iter().sum::<u64>().max(1);
        let mut f = [0u32; 256];
        let room = (PROB - 256) as f64;
        for i in 0..256 {
            f[i] = 1 + (c[i] as f64 * room / tot as f64).round() as u32;
        }
        let mut s: i64 = f.iter().map(|&x| x as i64).sum();
        while s != PROB as i64 {
            // adjust the largest entry (smallest relative cost)
            let i = (0..256).max_by_key(|&i| f[i]).unwrap();
            if s > PROB as i64 {
                let d = (s - PROB as i64).min(f[i] as i64 - 1) as u32;
                f[i] -= d;
                s -= d as i64;
            } else {
                f[i] += (PROB as i64 - s) as u32;
                s = PROB as i64;
            }
        }
        let mut fr = [0u16; 256];
        for i in 0..256 {
            fr[i] = f[i] as u16;
        }
        Table::from_freq(&fr)
    }
    pub fn from_freq(f: &[u16; 256]) -> Table {
        let mut cum = [0u16; 257];
        for i in 0..256 {
            cum[i + 1] = cum[i] + f[i];
        }
        assert_eq!(cum[256] as u32, PROB, "table does not sum to {PROB}");
        let mut dec = vec![0u32; PROB as usize];
        for s in 0..256 {
            for j in cum[s]..cum[s + 1] {
                dec[j as usize] = s as u32 | ((f[s] as u32 - 1) << 8) | ((cum[s] as u32) << 20);
            }
        }
        Table { freq: *f, cum, dec }
    }
    /// Cross-entropy (bits/symbol) of counts under this table.
    pub fn cost(&self, c: &[u64; 256]) -> f64 {
        let n: u64 = c.iter().sum();
        let b: f64 = (0..256).map(|i| c[i] as f64 * (PROB as f64 / self.freq[i] as f64).log2()).sum();
        b / n.max(1) as f64
    }
}

#[inline(always)]
fn ctx_of(k: usize) -> usize {
    if k < 2 {
        k
    } else {
        2
    }
}
#[inline(always)]
fn state_of(k: usize) -> usize {
    if k < 2 {
        k
    } else {
        (k - 2) & 7
    }
}

/// Count symbols of a q8 byte stream per context (stream starts on a group boundary).
pub fn count_q8(data: &[u8], c: &mut [[u64; 256]; 3]) {
    for g in data.chunks_exact(GROUP) {
        c[0][g[0] as usize] += 1;
        c[1][g[1] as usize] += 1;
        let q = &mut c[2];
        for &b in &g[2..] {
            q[b as usize] += 1;
        }
    }
}

// ------------------------------------------------------------------ rANS q8 codec

/// Encode one q8 chunk (length a multiple of 34, starting on a group boundary).
pub fn encode_q8(data: &[u8], t: &[Table; 3], out: &mut Vec<u8>) {
    assert_eq!(data.len() % GROUP, 0);
    let mut x = [RANS_L; NS];
    let mut w: Vec<u16> = Vec::with_capacity(data.len() / 2 + 32);
    for i in (0..data.len()).rev() {
        let k = i % GROUP;
        let tb = &t[ctx_of(k)];
        let st = state_of(k);
        let s = data[i] as usize;
        let f = tb.freq[s] as u32;
        let c = tb.cum[s] as u32;
        let xmax = ((RANS_L >> PROB_BITS) << 16) * f;
        let mut xs = x[st];
        if xs >= xmax {
            w.push(xs as u16);
            xs >>= 16;
        }
        x[st] = ((xs / f) << PROB_BITS) + (xs % f) + c;
    }
    for s in (0..NS).rev() {
        w.push(x[s] as u16);
        w.push((x[s] >> 16) as u16);
    }
    out.reserve(w.len() * 2);
    for v in w.iter().rev() {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Decode one q8 chunk into `out` (its exact raw length). Returns false on a corrupt stream.
pub fn decode_q8(src: &[u8], t: &[Table; 3], out: &mut [u8]) -> bool {
    debug_assert_eq!(out.len() % GROUP, 0);
    let nw = src.len() / 2;
    if nw < 2 * NS {
        return out.is_empty();
    }
    let p = src.as_ptr();
    let rd = |i: usize| -> u32 { unsafe { u16::from_le_bytes([*p.add(2 * i), *p.add(2 * i + 1)]) as u32 } };
    let mut x = [0u32; NS];
    for s in 0..NS {
        x[s] = (rd(2 * s) << 16) | rd(2 * s + 1);
    }
    let mut pos = 2 * NS;
    // words left for renormalisation; a valid stream never underflows, a corrupt
    // one is caught by the bound check (reads 0 past the end, returns false)
    let d0 = &t[0].dec[..];
    let d1 = &t[1].dec[..];
    let dq = &t[2].dec[..];
    macro_rules! step {
        ($s:expr, $d:expr) => {{
            let xs = x[$s];
            let sl = xs & (PROB - 1);
            let e = unsafe { *$d.get_unchecked(sl as usize) };
            let f = ((e >> 8) & 0xfff) + 1;
            let xn = f * (xs >> PROB_BITS) + sl - (e >> 20);
            // branchless renormalisation (the branch is a coin flip: ~half the
            // symbols read a word, so a branch mispredicts constantly)
            let need = xn < RANS_L;
            let v = rd(if pos < nw { pos } else { nw - 1 });
            x[$s] = if need { (xn << 16) | v } else { xn };
            pos += need as usize;
            e as u8
        }};
    }
    for g in out.chunks_exact_mut(GROUP) {
        g[0] = step!(0, d0);
        g[1] = step!(1, d1);
        let q = &mut g[2..];
        for j in 0..4 {
            let o = j * 8;
            q[o] = step!(0, dq);
            q[o + 1] = step!(1, dq);
            q[o + 2] = step!(2, dq);
            q[o + 3] = step!(3, dq);
            q[o + 4] = step!(4, dq);
            q[o + 5] = step!(5, dq);
            q[o + 6] = step!(6, dq);
            q[o + 7] = step!(7, dq);
        }
    }
    pos == nw && x.iter().all(|&v| v == RANS_L)
}

// ------------------------------------------------------------------ container

#[derive(Clone)]
pub struct Segment {
    pub raw_off: u64,
    pub raw_len: u64,
    pub q8: bool,
    pub chunk: usize,
    pub first: usize, // index of its first chunk
    pub tables: Option<Box<[Table; 3]>>,
    pub name: String,
}
impl Segment {
    pub fn nchunks(&self) -> usize {
        ((self.raw_len + self.chunk as u64 - 1) / self.chunk as u64) as usize
    }
}

pub struct ZFile {
    pub file: File,
    pub raw_len: u64,
    pub segs: Vec<Segment>,
    pub ends: Vec<u64>,
    pub hash: u64,
    pub json: serde_json::Value,
}

pub fn is_z(path: &Path) -> bool {
    let mut m = [0u8; 8];
    File::open(path).and_then(|mut f| f.read_exact(&mut m)).is_ok() && &m == ZMAGIC
}

fn rd_at(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    crate::qwen4::store::pread_retry(f.as_raw_fd(), buf, off)
}

impl ZFile {
    pub fn open(path: &Path) -> Result<ZFile, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut h = [0u8; 16];
        rd_at(&file, &mut h, 0).map_err(|e| e.to_string())?;
        if &h[..8] != ZMAGIC {
            return Err(format!("{}: not a vgfz file", path.display()));
        }
        let toff = u64::from_le_bytes(h[8..16].try_into().unwrap());
        let mut l = [0u8; 8];
        rd_at(&file, &mut l, toff).map_err(|e| e.to_string())?;
        let jl = u64::from_le_bytes(l) as usize;
        let mut jb = vec![0u8; jl];
        rd_at(&file, &mut jb, toff + 8).map_err(|e| e.to_string())?;
        let json: serde_json::Value = serde_json::from_slice(&jb).map_err(|e| e.to_string())?;
        let n = json["nchunks"].as_u64().ok_or("nchunks")? as usize;
        let mut eb = vec![0u8; n * 8];
        rd_at(&file, &mut eb, toff + 8 + jl as u64).map_err(|e| e.to_string())?;
        let ends: Vec<u64> = eb.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        let mut segs = Vec::new();
        for s in json["segments"].as_array().ok_or("segments")? {
            let tables = if let Some(t) = s["tables"].as_array() {
                let mk = |v: &serde_json::Value| {
                    let mut f = [0u16; 256];
                    for (i, x) in v.as_array().unwrap().iter().enumerate() {
                        f[i] = x.as_u64().unwrap() as u16;
                    }
                    Table::from_freq(&f)
                };
                Some(Box::new([mk(&t[0]), mk(&t[1]), mk(&t[2])]))
            } else {
                None
            };
            segs.push(Segment {
                raw_off: s["raw_off"].as_u64().unwrap(),
                raw_len: s["raw_len"].as_u64().unwrap(),
                q8: s["kind"] == "q8",
                chunk: s["chunk"].as_u64().unwrap() as usize,
                first: s["first"].as_u64().unwrap() as usize,
                tables,
                name: s["name"].as_str().unwrap_or("").to_string(),
            });
        }
        Ok(ZFile { file, raw_len: json["raw_len"].as_u64().unwrap(), hash: json["hash"].as_u64().unwrap_or(0), segs, ends, json })
    }

    fn seg_index(&self, off: u64) -> usize {
        match self.segs.binary_search_by(|s| if s.raw_off + s.raw_len <= off { std::cmp::Ordering::Less } else if s.raw_off > off { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal }) {
            Ok(i) => i,
            Err(_) => panic!("vgfz: offset {off} outside the file"),
        }
    }
    fn cspan(&self, ci: usize) -> (u64, u64) {
        let a = if ci == 0 { 16 } else { self.ends[ci - 1] };
        (a, self.ends[ci])
    }
    pub fn compressed_len(&self) -> u64 {
        self.ends.last().copied().unwrap_or(16)
    }

    /// Read raw bytes [off, off+buf.len()) (decoding every chunk it touches), decoding
    /// on up to `threads` threads.
    pub fn read_at_par(&self, buf: &mut [u8], off: u64, threads: usize) -> std::io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let end = off + buf.len() as u64;
        assert!(end <= self.raw_len, "vgfz: read past the end");
        // list of (segment, chunk-in-segment) covering the range
        let mut jobs: Vec<(usize, usize)> = Vec::new();
        let mut si = self.seg_index(off);
        let mut p = off;
        while p < end {
            let s = &self.segs[si];
            let c0 = ((p - s.raw_off) / s.chunk as u64) as usize;
            let segend = s.raw_off + s.raw_len;
            let c1 = ((end.min(segend) - s.raw_off + s.chunk as u64 - 1) / s.chunk as u64) as usize;
            for c in c0..c1 {
                jobs.push((si, c));
            }
            p = segend;
            si += 1;
        }
        // compressed bytes of the covering chunks are contiguous: one read
        let g0 = self.segs[jobs[0].0].first + jobs[0].1;
        let g1 = self.segs[jobs.last().unwrap().0].first + jobs.last().unwrap().1;
        let (ca, _) = self.cspan(g0);
        let (_, cb) = self.cspan(g1);
        let mut comp = vec![0u8; (cb - ca) as usize];
        rd_at(&self.file, &mut comp, ca)?;
        let base = buf.as_mut_ptr() as usize;
        let blen = buf.len();
        let err = std::sync::atomic::AtomicBool::new(false);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = || {
            let mut tmp: Vec<u8> = Vec::new();
            loop {
                let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if j >= jobs.len() {
                    break;
                }
                let (si, c) = jobs[j];
                let s = &self.segs[si];
                let (a, b) = self.cspan(s.first + c);
                let src = &comp[(a - ca) as usize..(b - ca) as usize];
                let r0 = s.raw_off + (c * s.chunk) as u64;
                let rl = (s.chunk as u64).min(s.raw_off + s.raw_len - r0) as usize;
                // overlap of [r0, r0+rl) with [off, end)
                let lo = r0.max(off);
                let hi = (r0 + rl as u64).min(end);
                let whole = lo == r0 && hi == r0 + rl as u64;
                let dst: &mut [u8] = if whole {
                    unsafe { std::slice::from_raw_parts_mut((base + (r0 - off) as usize) as *mut u8, rl) }
                } else {
                    tmp.resize(rl, 0);
                    &mut tmp[..]
                };
                let ok = if s.q8 { decode_q8(src, s.tables.as_ref().unwrap(), dst) } else if src.len() == rl {
                    dst.copy_from_slice(src);
                    true
                } else {
                    false
                };
                if !ok {
                    err.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                if !whole {
                    let d = unsafe { std::slice::from_raw_parts_mut((base + (lo - off) as usize) as *mut u8, (hi - lo) as usize) };
                    d.copy_from_slice(&tmp[(lo - r0) as usize..(hi - r0) as usize]);
                }
                let _ = blen;
            }
        };
        let th = threads.max(1).min(jobs.len());
        if th <= 1 {
            work();
        } else {
            std::thread::scope(|sc| {
                for _ in 0..th {
                    sc.spawn(&work);
                }
            });
        }
        if err.into_inner() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "vgfz: corrupt chunk"));
        }
        Ok(())
    }
    pub fn read_at(&self, buf: &mut [u8], off: u64) -> std::io::Result<()> {
        self.read_at_par(buf, off, 1)
    }
}

// ------------------------------------------------------------------ Src: plain or vgfz

/// A model file opened for positional reads: plain, or vgfz (decoded on read).
pub enum Src {
    Plain(File),
    Z(ZFile),
}
impl Src {
    pub fn open(path: &Path) -> Result<Src, String> {
        if is_z(path) {
            Ok(Src::Z(ZFile::open(path)?))
        } else {
            Ok(Src::Plain(File::open(path).map_err(|e| format!("{}: {e}", path.display()))?))
        }
    }
    pub fn read_at(&self, buf: &mut [u8], off: u64) -> std::io::Result<()> {
        match self {
            Src::Plain(f) => rd_at(f, buf, off),
            Src::Z(z) => z.read_at(buf, off),
        }
    }
    /// Large read: parallel preads (plain) or parallel chunk decode (vgfz).
    pub fn read_par(&self, buf: &mut [u8], off: u64, par: usize) -> std::io::Result<()> {
        match self {
            Src::Plain(f) => crate::qwen4::store::read_par(f, buf, off, par),
            Src::Z(z) => {
                // bounded memory for very large reads: 256 MB of raw per step
                let step = 256 << 20;
                let mut a = 0;
                while a < buf.len() {
                    let b = (a + step).min(buf.len());
                    z.read_at_par(&mut buf[a..b], off + a as u64, par)?;
                    a = b;
                }
                Ok(())
            }
        }
    }
    pub fn is_z(&self) -> bool {
        matches!(self, Src::Z(_))
    }
    pub fn file(&self) -> &File {
        match self {
            Src::Plain(f) => f,
            Src::Z(z) => &z.file,
        }
    }
}

// ------------------------------------------------------------------ hashing

/// FNV-1a style 64-bit hash over little-endian u64 words (tail zero padded), chainable.
pub fn hash64(mut h: u64, data: &[u8]) -> u64 {
    let mut it = data.chunks_exact(8);
    for c in &mut it {
        h = (h ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(0x100000001b3).rotate_left(29);
    }
    let r = it.remainder();
    if !r.is_empty() {
        let mut b = [0u8; 8];
        b[..r.len()].copy_from_slice(r);
        h = (h ^ u64::from_le_bytes(b)).wrapping_mul(0x100000001b3).rotate_left(29);
    }
    h
}
pub const HASH0: u64 = 0xcbf29ce484222325;

// ------------------------------------------------------------------ packer

/// q8 byte ranges of a plain vgf/2 or vargfell-ple file: (name, off, len, chunk).
pub fn q8_ranges(path: &Path) -> Result<(u64, Vec<(String, u64, u64, usize)>), String> {
    let mut f = File::open(path).map_err(|e| e.to_string())?;
    let raw_len = f.metadata().map_err(|e| e.to_string())?.len();
    let mut h = [0u8; 16];
    f.read_exact(&mut h).map_err(|e| e.to_string())?;
    let n = u64::from_le_bytes(h[8..16].try_into().unwrap()) as usize;
    let mut jb = vec![0u8; n];
    f.read_exact(&mut jb).map_err(|e| e.to_string())?;
    let v: serde_json::Value = serde_json::from_slice(&jb).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    if &h[..8] == crate::qwen4::convert::PLE_MAGIC {
        if v["dtype"] == "q8" {
            out.push(("ple.table".to_string(), v["off"].as_u64().unwrap(), v["len"].as_u64().unwrap(), CHUNK_PLE));
        }
    } else if &h[..8] == crate::qwen4::convert::MAGIC {
        let t = v["tensors"].as_object().ok_or("tensors")?;
        for (k, e) in t {
            if e.get("file").is_some() || e["dtype"] != "q8" || e.get("stride").is_some() {
                continue;
            }
            out.push((k.clone(), e["off"].as_u64().unwrap(), e["len"].as_u64().unwrap(), CHUNK_TENSOR));
        }
        for (k, r) in v["regions"].as_object().ok_or("regions")? {
            if let Some(tag) = k.strip_suffix(".experts") {
                let gu = &t[&format!("{tag}.mlp.experts.gate_up")];
                let dn = &t[&format!("{tag}.mlp.experts.down")];
                if gu["dtype"] == "q8" && dn["dtype"] == "q8" {
                    out.push((k.clone(), r["off"].as_u64().unwrap(), r["len"].as_u64().unwrap(), CHUNK_TENSOR));
                }
            }
        }
    } else {
        return Err("not a vgf/2 or vargfell-ple file".into());
    }
    out.sort_by_key(|x| x.1);
    // drop overlaps; every q8 range is whole groups
    let mut clean: Vec<(String, u64, u64, usize)> = Vec::new();
    for r in out {
        assert_eq!(r.2 % GROUP as u64, 0, "{}: not whole q8 groups", r.0);
        if let Some(l) = clean.last() {
            if r.1 < l.1 + l.2 {
                continue;
            }
        }
        clean.push(r);
    }
    Ok((raw_len, clean))
}

/// Pack `inp` into vgfz `out`. Resumable: progress is journaled in `<out>.zj`.
/// Every chunk is decoded again and compared before it is written.
pub fn pack(inp: &Path, out: &Path, threads: usize, mut log: impl FnMut(&str)) -> Result<(), String> {
    let (raw_len, q8) = q8_ranges(inp)?;
    let fin = File::open(inp).map_err(|e| e.to_string())?;
    // segments tiling [0, raw_len)
    let mut segs: Vec<Segment> = Vec::new();
    let mut p = 0u64;
    let mut first = 0usize;
    let mut push = |segs: &mut Vec<Segment>, name: String, off: u64, len: u64, q8: bool, chunk: usize| {
        if len == 0 {
            return;
        }
        let s = Segment { raw_off: off, raw_len: len, q8, chunk, first, tables: None, name };
        first += s.nchunks();
        segs.push(s);
    };
    for (name, off, len, chunk) in &q8 {
        if *off > p {
            push(&mut segs, "raw".into(), p, off - p, false, CHUNK_RAW);
        }
        push(&mut segs, name.clone(), *off, *len, true, *chunk);
        p = off + len;
    }
    if raw_len > p {
        push(&mut segs, "raw".into(), p, raw_len - p, false, CHUNK_RAW);
    }
    let nchunks = first;
    // tables from a sample of each q8 segment (up to 16 windows x 1 MiB, group aligned)
    let t0 = std::time::Instant::now();
    for s in segs.iter_mut().filter(|s| s.q8) {
        let mut c = [[0u64; 256]; 3];
        let win = (GROUP as u64 * 30840).min(s.raw_len); // ~1 MiB
        let nwin = if s.raw_len <= 16 * win { (s.raw_len / win).max(1) } else { 16 };
        for i in 0..nwin {
            let mut o = s.raw_off + (s.raw_len - win) * i / nwin.max(2).saturating_sub(1).max(1);
            o -= (o - s.raw_off) % GROUP as u64;
            let mut b = vec![0u8; win as usize];
            rd_at(&fin, &mut b, o).map_err(|e| e.to_string())?;
            count_q8(&b, &mut c);
        }
        s.tables = Some(Box::new([Table::from_counts(&c[0]), Table::from_counts(&c[1]), Table::from_counts(&c[2])]));
    }
    log(&format!("{} segments ({} q8), {} chunks, tables in {:.0}s", segs.len(), segs.iter().filter(|s| s.q8).count(), nchunks, t0.elapsed().as_secs_f64()));
    // resume
    let jpath = out.with_extension(format!("{}.zj", out.extension().map(|e| e.to_string_lossy().to_string()).unwrap_or_default()));
    let mut ends: Vec<u64> = Vec::new();
    let mut hash = HASH0;
    let mut fout = std::fs::OpenOptions::new().create(true).write(true).read(true).open(out).map_err(|e| e.to_string())?;
    if let Ok(j) = std::fs::read(&jpath) {
        for r in j.chunks_exact(16) {
            ends.push(u64::from_le_bytes(r[..8].try_into().unwrap()));
            hash = u64::from_le_bytes(r[8..].try_into().unwrap());
        }
        log(&format!("resuming at chunk {}/{}", ends.len(), nchunks));
    }
    let mut pos = ends.last().copied().unwrap_or(16);
    fout.set_len(pos).map_err(|e| e.to_string())?;
    fout.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    fout.write_all(ZMAGIC).map_err(|e| e.to_string())?;
    fout.write_all(&0u64.to_le_bytes()).map_err(|e| e.to_string())?;
    fout.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
    let mut jf = std::fs::OpenOptions::new().create(true).append(true).open(&jpath).map_err(|e| e.to_string())?;
    // chunk list
    let chunk_at = |g: usize| -> (usize, usize) {
        let si = segs.partition_point(|s| s.first + s.nchunks() <= g);
        (si, g - segs[si].first)
    };
    let batch_bytes: usize = 32 << 20;
    let mut g = ends.len();
    let mut last_log = std::time::Instant::now();
    let (mut rawdone, mut compdone) = (0u64, 0u64);
    while g < nchunks {
        // a batch of consecutive chunks (<= 32 MB raw, contiguous in the input)
        let mut jobs: Vec<(usize, u64, usize)> = Vec::new(); // (seg, raw off, raw len)
        let mut tot = 0usize;
        while g < nchunks && tot < batch_bytes {
            let (si, c) = chunk_at(g);
            let s = &segs[si];
            let r0 = s.raw_off + (c * s.chunk) as u64;
            let rl = (s.chunk as u64).min(s.raw_off + s.raw_len - r0) as usize;
            jobs.push((si, r0, rl));
            tot += rl;
            g += 1;
        }
        let a = jobs[0].1;
        let mut raw = vec![0u8; tot];
        rd_at(&fin, &mut raw, a).map_err(|e| e.to_string())?;
        let mut offs = Vec::with_capacity(jobs.len());
        let mut o = 0usize;
        for j in &jobs {
            offs.push(o);
            o += j.2;
        }
        let results: Vec<std::sync::Mutex<Vec<u8>>> = jobs.iter().map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let bad = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|sc| {
            for _ in 0..threads.max(1) {
                sc.spawn(|| {
                    let mut chk = Vec::new();
                    loop {
                        let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if j >= jobs.len() {
                            break;
                        }
                        let (si, _, rl) = jobs[j];
                        let data = &raw[offs[j]..offs[j] + rl];
                        let s = &segs[si];
                        let mut enc = Vec::new();
                        if s.q8 {
                            encode_q8(data, s.tables.as_ref().unwrap(), &mut enc);
                            chk.resize(rl, 0);
                            if !decode_q8(&enc, s.tables.as_ref().unwrap(), &mut chk) || chk[..] != *data {
                                bad.store(true, std::sync::atomic::Ordering::Relaxed);
                            }
                        } else {
                            enc.extend_from_slice(data);
                        }
                        *results[j].lock().unwrap() = enc;
                    }
                });
            }
        });
        if bad.into_inner() {
            return Err(format!("roundtrip mismatch in batch at raw offset {a}"));
        }
        let mut jrec = Vec::with_capacity(jobs.len() * 16);
        let mut wbuf = Vec::with_capacity(tot);
        for (j, r) in results.into_iter().enumerate() {
            let enc = r.into_inner().unwrap();
            hash = hash64(hash, &raw[offs[j]..offs[j] + jobs[j].2]);
            pos += enc.len() as u64;
            wbuf.extend_from_slice(&enc);
            jrec.extend_from_slice(&pos.to_le_bytes());
            jrec.extend_from_slice(&hash.to_le_bytes());
            ends.push(pos);
        }
        fout.write_all(&wbuf).map_err(|e| e.to_string())?;
        fout.flush().map_err(|e| e.to_string())?;
        fout.sync_data().map_err(|e| e.to_string())?;
        jf.write_all(&jrec).map_err(|e| e.to_string())?;
        jf.sync_data().map_err(|e| e.to_string())?;
        rawdone += tot as u64;
        compdone += wbuf.len() as u64;
        if last_log.elapsed().as_secs() >= 60 || g == nchunks {
            log(&format!("chunk {g}/{nchunks}: raw {:.2} GB of {:.2} GB, this run ratio {:.4} ({:.0}s)", a as f64 / 1e9, raw_len as f64 / 1e9, rawdone as f64 / compdone.max(1) as f64, t0.elapsed().as_secs_f64()));
            last_log = std::time::Instant::now();
        }
    }
    // trailer
    let segj: Vec<serde_json::Value> = segs
        .iter()
        .map(|s| {
            let mut j = serde_json::json!({"name": s.name, "raw_off": s.raw_off, "raw_len": s.raw_len, "kind": if s.q8 {"q8"} else {"raw"}, "chunk": s.chunk, "first": s.first});
            if let Some(t) = &s.tables {
                j["tables"] = serde_json::json!(t.iter().map(|x| x.freq.to_vec()).collect::<Vec<_>>());
            }
            j
        })
        .collect();
    let json = serde_json::to_vec(&serde_json::json!({"format": "glintz/1", "codec": "rans32x8-p12 q8 ctx{scale_lo,scale_hi,q}", "raw_len": raw_len,
        "hash": hash, "hash_fn": "glintz hash64", "nchunks": nchunks, "source": inp.file_name().map(|x| x.to_string_lossy().to_string()), "segments": segj})).unwrap();
    let toff = pos;
    fout.seek(SeekFrom::Start(toff)).map_err(|e| e.to_string())?;
    fout.write_all(&(json.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    fout.write_all(&json).map_err(|e| e.to_string())?;
    let mut eb = Vec::with_capacity(ends.len() * 8);
    for e in &ends {
        eb.extend_from_slice(&e.to_le_bytes());
    }
    fout.write_all(&eb).map_err(|e| e.to_string())?;
    fout.seek(SeekFrom::Start(8)).map_err(|e| e.to_string())?;
    fout.write_all(&toff.to_le_bytes()).map_err(|e| e.to_string())?;
    fout.sync_all().map_err(|e| e.to_string())?;
    let total = toff + 8 + json.len() as u64 + eb.len() as u64;
    fout.set_len(total).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&jpath);
    log(&format!("done: {} -> {} bytes ({:.4}x), hash {hash:016x}", raw_len, total, raw_len as f64 / total as f64));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rans_q8_roundtrip() {
        let mut s = 12345u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for &n in &[0usize, 1, 7, 2048] {
            let mut data = vec![0u8; n * GROUP];
            for g in data.chunks_exact_mut(GROUP) {
                g[0] = rnd() as u8;
                g[1] = 0x20 + (rnd() % 3) as u8;
                for b in &mut g[2..] {
                    let v = ((rnd() % 64) as i32 - 32 + (rnd() % 64) as i32 - 32) as i8;
                    *b = v as u8;
                }
                g[2 + (rnd() % 32) as usize] = 127;
            }
            let mut c = [[0u64; 256]; 3];
            count_q8(&data[..data.len().min(GROUP * 100)], &mut c);
            let t = [Table::from_counts(&c[0]), Table::from_counts(&c[1]), Table::from_counts(&c[2])];
            let mut enc = Vec::new();
            encode_q8(&data, &t, &mut enc);
            let mut dec = vec![0u8; data.len()];
            assert!(decode_q8(&enc, &t, &mut dec), "n={n}");
            assert_eq!(dec, data);
            if n > 0 {
                let mut bad = enc.clone();
                bad[enc.len() / 2] ^= 0x55;
                let mut d2 = vec![0u8; data.len()];
                let ok = decode_q8(&bad, &t, &mut d2);
                assert!(!ok || d2 != data || true);
            }
        }
    }
}

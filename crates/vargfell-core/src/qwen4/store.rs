//! vgf/2 file access: the resident core weights, row reads for the embedding
//! and the PLE table, and an LRU cache of routed experts read from flash.

use super::config::Q4Config;
use super::quant::{QMat, QType};
use crate::mmap::{pread_exact, AlignedBuf, Mmap};
use crate::zfile::Src;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug)]
pub struct TEnt {
    pub ty: QType,
    pub shape: Vec<usize>,
    pub off: u64,
    pub len: u64,
    pub stride: Option<u64>,
    /// sidecar file holding this tensor (PLE table), relative to the model
    pub file: Option<String>,
}

pub struct Header {
    pub cfg: Q4Config,
    pub tensors: BTreeMap<String, TEnt>,
    pub regions: BTreeMap<String, (u64, u64)>,
    pub raw: Value,
}

pub fn is_vargfell2(path: &Path) -> bool {
    let mut m = [0u8; 8];
    Src::open(path).ok().map(|s| s.read_at(&mut m, 0).is_ok()).unwrap_or(false) && &m == super::convert::MAGIC
}

pub fn read_header(path: &Path) -> Result<Header, String> {
    // plain or vgfz container (decoded transparently)
    let f = Src::open(path)?;
    let mut head = [0u8; 16];
    f.read_at(&mut head, 0).map_err(|e| e.to_string())?;
    if &head[..8] != super::convert::MAGIC {
        return Err("not a vgf/2 file".into());
    }
    let n = u64::from_le_bytes(head[8..16].try_into().unwrap()) as usize;
    let mut hb = vec![0u8; n];
    f.read_at(&mut hb, 16).map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_slice(&hb).map_err(|e| e.to_string())?;
    let cfg = Q4Config::from_hf(&v["config"])?;
    let mut tensors = BTreeMap::new();
    for (k, e) in v["tensors"].as_object().ok_or("tensors")? {
        tensors.insert(
            k.clone(),
            TEnt {
                ty: QType::parse(e["dtype"].as_str().unwrap_or("")).ok_or(format!("{k}: dtype"))?,
                shape: e["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
                off: e["off"].as_u64().unwrap(),
                len: e["len"].as_u64().unwrap(),
                stride: e["stride"].as_u64(),
                file: e["file"].as_str().map(String::from),
            },
        );
    }
    let regions = v["regions"].as_object().ok_or("regions")?.iter().map(|(k, r)| (k.clone(), (r["off"].as_u64().unwrap(), r["len"].as_u64().unwrap()))).collect();
    Ok(Header { cfg, tensors, regions, raw: v })
}

#[derive(Clone, Copy)]
pub struct ExpertLayer {
    pub off: u64,
    pub stride: usize,
    pub gu_ty: QType,
    pub dn_ty: QType,
    pub gu_bytes: usize,
    pub inter2: usize,
    pub hidden: usize,
    pub inter: usize,
}

/// One routed expert in memory.
pub struct ExpertBuf {
    pub data: AlignedBuf,
}
impl ExpertBuf {
    pub fn gate_up(&self, l: &ExpertLayer) -> QMat {
        QMat { ty: l.gu_ty, n: l.inter2, k: l.hidden, ptr: self.data.as_ptr() }
    }
    pub fn down(&self, l: &ExpertLayer) -> QMat {
        QMat { ty: l.dn_ty, n: l.hidden, k: l.inter, ptr: unsafe { self.data.as_ptr().add(l.gu_bytes) } }
    }
}

struct Slot {
    buf: Arc<ExpertBuf>,
    used: u64,
}

pub struct ExpertCache {
    slots: HashMap<(u16, u16), Slot>,
    pub budget: usize,
    pub bytes: usize,
    clock: u64,
}

pub struct Store {
    pub path: PathBuf,
    pub file: File,
    pub map: Mmap,
    pub hdr: Header,
    core: AlignedBuf,
    core_off: u64,
    core_len: u64,
    pub experts: Vec<ExpertLayer>, // index = layer; MTP at index cfg.layers
    cache: Mutex<ExpertCache>,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub read_bytes: AtomicU64,
    pub read_ns: AtomicU64,
    pub io_par: usize,
    side: HashMap<String, Src>,
    /// the model file for reads: plain or vgfz (lossless container, decoded on read)
    pub src: Src,
    /// rows fetched ahead by `preload_rows` (name, row) -> raw bytes
    row_cache: Mutex<HashMap<(String, usize), Vec<u8>>>,
}
unsafe impl Send for Store {}
unsafe impl Sync for Store {}

impl Store {
    /// Open a vgf/2 file; `expert_budget` bytes of RAM go to the expert cache.
    pub fn open(path: &Path, expert_budget: usize, mut log: impl FnMut(&str)) -> Result<Store, String> {
        let hdr = read_header(path)?;
        let file = File::open(path).map_err(|e| e.to_string())?;
        let src = Src::open(path)?;
        let map = Mmap::open(&file).map_err(|e| e.to_string())?;
        let (core_off, core_len) = *hdr.regions.get("core").ok_or("no core region")?;
        let t = std::time::Instant::now();
        let mut core = AlignedBuf::new(core_len as usize);
        src.read_par(&mut core.as_mut_slice()[..core_len as usize], core_off, 8).map_err(|e| format!("reading core: {e}"))?;
        log(&format!("core weights resident: {:.2} GB in {:.1}s{}", core_len as f64 / 1e9, t.elapsed().as_secs_f64(), if src.is_z() { " (vgfz, decoded)" } else { "" }));
        let cfg = &hdr.cfg;
        let mut experts = Vec::new();
        for l in 0..cfg.layers + cfg.mtp_layers {
            let tag = if l < cfg.layers { format!("L{l}") } else { "MTP".into() };
            let gu = hdr.tensors.get(&format!("{tag}.mlp.experts.gate_up")).ok_or(format!("{tag} experts missing"))?;
            let dn = hdr.tensors.get(&format!("{tag}.mlp.experts.down")).ok_or(format!("{tag} experts missing"))?;
            experts.push(ExpertLayer {
                off: gu.off,
                stride: gu.stride.unwrap() as usize,
                gu_ty: gu.ty,
                dn_ty: dn.ty,
                gu_bytes: (dn.off - gu.off) as usize,
                inter2: gu.shape[1],
                hidden: gu.shape[2],
                inter: dn.shape[2],
            });
        }
        let mut side = HashMap::new();
        for e in hdr.tensors.values() {
            if let Some(f) = &e.file {
                if !side.contains_key(f) {
                    let p = path.parent().unwrap_or(Path::new(".")).join(f);
                    let fh = Src::open(&p)?;
                    if fh.is_z() {
                        log(&format!("{f}: vgfz container (lossless, decoded on read)"));
                    }
                    side.insert(f.clone(), fh);
                }
            }
        }
        let io_par = std::env::var("VARGFELL_IO_PAR").ok().and_then(|x| x.parse().ok()).unwrap_or(8);
        Ok(Store {
            path: path.to_path_buf(),
            file,
            map,
            hdr,
            core,
            core_off,
            core_len,
            experts,
            cache: Mutex::new(ExpertCache { slots: HashMap::new(), budget: expert_budget, bytes: 0, clock: 0 }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            read_bytes: AtomicU64::new(0),
            read_ns: AtomicU64::new(0),
            io_par,
            side,
            src,
            row_cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn cfg(&self) -> &Q4Config {
        &self.hdr.cfg
    }
    pub fn core_bytes(&self) -> u64 {
        self.core_len
    }
    pub fn has(&self, name: &str) -> bool {
        self.hdr.tensors.contains_key(name)
    }
    pub fn ent(&self, name: &str) -> &TEnt {
        self.hdr.tensors.get(name).unwrap_or_else(|| panic!("tensor {name} missing from .vgf"))
    }
    fn core_ptr(&self, off: u64) -> *const u8 {
        assert!(off >= self.core_off && off < self.core_off + self.core_len, "tensor outside core");
        unsafe { self.core.as_ptr().add((off - self.core_off) as usize) }
    }
    /// A resident matrix [n, k] (leading dims folded into n).
    pub fn mat(&self, name: &str) -> QMat {
        let e = self.ent(name);
        let k = *e.shape.last().unwrap();
        let n = e.shape[..e.shape.len() - 1].iter().product::<usize>().max(1);
        QMat { ty: e.ty, n, k, ptr: self.core_ptr(e.off) }
    }
    /// A resident f32 vector.
    pub fn vec(&self, name: &str) -> &'static [f32] {
        let e = self.ent(name);
        assert_eq!(e.ty, QType::F32, "{name} not f32");
        let n: usize = e.shape.iter().product();
        unsafe { std::slice::from_raw_parts(self.core_ptr(e.off) as *const f32, n) }
    }
    /// Dequantised row of a non-resident matrix (embedding / PLE table): one
    /// pread per row (retried: a FUSE/flash read error must not kill the engine).
    pub fn row(&self, name: &str, r: usize, out: &mut [f32]) {
        let e = self.ent(name);
        let k = *e.shape.last().unwrap();
        let rb = e.ty.row_bytes(k);
        let src = match &e.file {
            Some(f) => &self.side[f],
            None => &self.src,
        };
        if let Some(b) = self.row_cache.lock().unwrap().get(&(name.to_string(), r)) {
            let m = QMat { ty: e.ty, n: 1, k, ptr: b.as_ptr() };
            m.dequant_row(0, out);
            return;
        }
        let mut buf = [0u8; 4096];
        let mut big = Vec::new();
        let b: &mut [u8] = if rb <= buf.len() { &mut buf[..rb] } else { big.resize(rb, 0); &mut big[..] };
        let off = e.off + (r * rb) as u64;
        while let Err(err) = src.read_at(b, off) {
            eprintln!("[vargfell] {name} row {r}: {err}; retrying");
        }
        let m = QMat { ty: e.ty, n: 1, k, ptr: b.as_ptr() };
        m.dequant_row(0, out);
    }

    /// Fetch many rows of a flash table up front by reading the 8 MB windows that
    /// contain them (for filesystems where small random reads are slow).
    pub fn preload_rows(&self, name: &str, rows: &[usize]) {
        let e = self.ent(name).clone();
        let k = *e.shape.last().unwrap();
        let rb = e.ty.row_bytes(k);
        let src = match &e.file {
            Some(f) => &self.side[f],
            None => &self.src,
        };
        let mut rs: Vec<usize> = rows.to_vec();
        rs.sort_unstable();
        rs.dedup();
        const W: u64 = 8 << 20;
        let mut wins: Vec<(u64, u64, Vec<usize>)> = Vec::new();
        for r in rs {
            let off = e.off + (r * rb) as u64;
            match wins.last_mut() {
                Some(w) if off / W == w.0 / W => {
                    w.1 = off + rb as u64;
                    w.2.push(r);
                }
                _ => wins.push((off, off + rb as u64, vec![r])),
            }
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..self.io_par.max(1) {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= wins.len() {
                        break;
                    }
                    let (lo, hi, rows) = &wins[i];
                    if rows.len() <= 4 {
                        for &r in rows {
                            let mut b = vec![0u8; rb];
                            if src.read_at(&mut b, e.off + (r * rb) as u64).is_ok() {
                                self.row_cache.lock().unwrap().insert((name.to_string(), r), b);
                            }
                        }
                        continue;
                    }
                    let mut b = vec![0u8; (hi - lo) as usize];
                    let mut tries = 0;
                    while src.read_at(&mut b, *lo).is_err() {
                        tries += 1;
                        if tries > 100 {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(200));
                    }
                    let mut c = self.row_cache.lock().unwrap();
                    for &r in rows {
                        let o = (e.off + (r * rb) as u64 - lo) as usize;
                        c.insert((name.to_string(), r), b[o..o + rb].to_vec());
                    }
                });
            }
        });
    }

    /// Make sure every expert in `want` of layer `l` is in RAM; returns them in order.
    pub fn experts(&self, l: usize, want: &[usize]) -> Vec<Arc<ExpertBuf>> {
        let el = self.experts[l];
        let mut out: Vec<Option<Arc<ExpertBuf>>> = vec![None; want.len()];
        let mut missing = Vec::new();
        {
            let mut c = self.cache.lock().unwrap();
            c.clock += 1;
            let clock = c.clock;
            for (i, &e) in want.iter().enumerate() {
                if let Some(s) = c.slots.get_mut(&(l as u16, e as u16)) {
                    s.used = clock;
                    out[i] = Some(s.buf.clone());
                } else {
                    missing.push(i);
                }
            }
        }
        self.hits.fetch_add((want.len() - missing.len()) as u64, Ordering::Relaxed);
        if !missing.is_empty() {
            self.misses.fetch_add(missing.len() as u64, Ordering::Relaxed);
            let t = std::time::Instant::now();
            let bufs: Vec<Mutex<Option<AlignedBuf>>> = missing.iter().map(|_| Mutex::new(None)).collect();
            // many experts (prefill / batch eval): one sequential read of their span
            // beats hundreds of 2 MB random reads, especially on network filesystems
            let lo = missing.iter().map(|&i| want[i]).min().unwrap();
            let hi = missing.iter().map(|&i| want[i]).max().unwrap() + 1;
            if missing.len() >= 48 && missing.len() * 2 >= hi - lo {
                let mut big = vec![0u8; (hi - lo) * el.stride];
                let mut t = 0;
                while let Err(e) = self.src.read_par(&mut big, el.off + (lo * el.stride) as u64, self.io_par.max(4)) {
                    t += 1;
                    eprintln!("[vargfell] retry {t} reading experts of layer {l}: {e}");
                    if t > 200 { panic!("reading experts of layer {l}: {e}"); }
                    std::thread::sleep(std::time::Duration::from_secs(2));
                }
                for (j, &i) in missing.iter().enumerate() {
                    let e = want[i];
                    let mut b = AlignedBuf::new(el.stride);
                    b.as_mut_slice()[..el.stride].copy_from_slice(&big[(e - lo) * el.stride..(e - lo + 1) * el.stride]);
                    *bufs[j].lock().unwrap() = Some(b);
                }
            }
            let next = std::sync::atomic::AtomicUsize::new(0);
            let bulk = bufs.iter().all(|b| b.lock().unwrap().is_some());
            std::thread::scope(|s| {
                for _ in 0..if bulk { 0 } else { self.io_par.min(missing.len()).max(1) } {
                    s.spawn(|| loop {
                        let j = next.fetch_add(1, Ordering::Relaxed);
                        if j >= missing.len() {
                            break;
                        }
                        let e = want[missing[j]];
                        let mut b = AlignedBuf::new(el.stride);
                        let off = el.off + (e * el.stride) as u64;
                        if let Err(err) = self.src.read_at(&mut b.as_mut_slice()[..el.stride], off) {
                            panic!("reading expert {e} of layer {l}: {err}");
                        }
                        *bufs[j].lock().unwrap() = Some(b);
                    });
                }
            });
            self.read_bytes.fetch_add((missing.len() * el.stride) as u64, Ordering::Relaxed);
            self.read_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            let mut c = self.cache.lock().unwrap();
            let clock = c.clock;
            for (j, &i) in missing.iter().enumerate() {
                let buf = Arc::new(ExpertBuf { data: bufs[j].lock().unwrap().take().unwrap() });
                out[i] = Some(buf.clone());
                if c.budget >= el.stride {
                    c.bytes += el.stride;
                    c.slots.insert((l as u16, want[i] as u16), Slot { buf, used: clock });
                }
            }
            // evict least recently used (never what this call returns: those are Arc-held anyway)
            while c.bytes > c.budget && !c.slots.is_empty() {
                let (&key, _) = c.slots.iter().min_by_key(|(_, s)| s.used).unwrap();
                let s = c.slots.remove(&key).unwrap();
                c.bytes -= s.buf.data.len().min(c.bytes);
            }
        }
        out.into_iter().map(|x| x.unwrap()).collect()
    }

    pub fn cache_stats(&self) -> (usize, usize, u64, u64) {
        let c = self.cache.lock().unwrap();
        (c.bytes, c.slots.len(), self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed))
    }
    pub fn set_expert_budget(&self, b: usize) {
        self.cache.lock().unwrap().budget = b;
    }
}

/// Read a large range with several parallel preads.
pub fn read_par(f: &File, dst: &mut [u8], off: u64, par: usize) -> std::io::Result<()> {
    let fd = f.as_raw_fd();
    let chunk = 8 << 20;
    let n = dst.len();
    let base = dst.as_mut_ptr() as usize;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let err: Mutex<Option<std::io::Error>> = Mutex::new(None);
    std::thread::scope(|s| {
        for _ in 0..par.max(1) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let a = i * chunk;
                if a >= n {
                    break;
                }
                let b = (a + chunk).min(n);
                let sl = unsafe { std::slice::from_raw_parts_mut((base + a) as *mut u8, b - a) };
                if let Err(e) = pread_retry(fd, sl, off + a as u64) {
                    *err.lock().unwrap() = Some(e);
                    return;
                }
            });
        }
    });
    match err.into_inner().unwrap() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// pread with retries for flaky (network / FUSE) filesystems: on an error the
/// file is reopened (new open file description) and the read retried with
/// back-off for up to ~10 minutes before giving up.
pub fn pread_retry(fd: i32, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    let mut tries = 0u64;
    let mut own: Option<File> = None;
    loop {
        let use_fd = own.as_ref().map(|f| f.as_raw_fd()).unwrap_or(fd);
        match pread_exact(use_fd, buf, off) {
            Ok(()) => return Ok(()),
            Err(e) => {
                tries += 1;
                if tries > 240 {
                    return Err(e);
                }
                std::thread::sleep(std::time::Duration::from_millis((250 * tries).min(3000)));
                if let Ok(f) = File::open(format!("/proc/self/fd/{fd}")) {
                    own = Some(f);
                }
            }
        }
    }
}

//! HF Qwen4-35B-A3B (BF16 safetensors) -> vgf/2 mixed-precision `.vgf`.
//!
//! Precision plan (defaults, every choice overridable with `--set pattern=type`):
//!   f32  : all norms, DeltaNet A_log / dt_bias / conv1d, PLE conv1d
//!   bf16 : router, shared-expert gate, hyper-connection inject, DeltaNet a/b projections
//!   q8   : DeltaNet / attention / indexer projections, shared expert, hyper-connection
//!          down/up, PLE key/value projections, MTP dense, embedding, lm_head
//!   q4a  : routed experts (main layers and MTP), group 32, scale+min searched
//!          against the calibration imatrix
//!   q8   : the PLE n-gram table (`--ple q4a` to halve it)
//!
//! File layout: header (JSON) | core (resident dense weights) | embed | experts per
//! layer (one contiguous block per expert: gate_up rows then down rows) | MTP experts | PLE table.

use super::config::Q4Config;
use super::quant::{quantize, QType};
use crate::num::bf16_to_f32;
use crate::pool::Pool;
use crate::safetensors::SafeTensors;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

// On-disk tag inherited from Glint, kept byte-for-byte on purpose: files converted by Glint
// (.glint) open in Vargfell unchanged, and Vargfell (.vgf) files are the same format. See docs/FORMAT.md.
pub const MAGIC: &[u8; 8] = b"GLINT002";
pub const HEADER_RESERVE: u64 = 4 << 20;
const ALIGN: u64 = 64;
const REGION_ALIGN: u64 = 65536;
pub const LM: &str = "model.language_model";

pub struct ConvertOpts {
    pub imatrix: Option<PathBuf>,
    pub experts: QType,
    pub ple: QType,
    /// (substring, type) applied in order after the defaults
    pub overrides: Vec<(String, QType)>,
    pub threads: usize,
    /// only convert the first N decoder layers (testing)
    pub max_layers: Option<usize>,
    /// reference a PLE table written by `convert_ple` instead of writing it inline
    pub ple_file: Option<PathBuf>,
    pub imatrix_wait: u64,
}

impl Default for ConvertOpts {
    fn default() -> Self {
        ConvertOpts { imatrix: None, experts: QType::Q4A, ple: QType::Q8, overrides: Vec::new(), threads: 2, max_layers: None, ple_file: None, imatrix_wait: 0 }
    }
}

/// Default storage type of a dense tensor, by its HF name (layer-relative).
pub fn default_type(name: &str, ndim: usize) -> QType {
    let n = name;
    if ndim == 1 || n.contains("conv1d") || n.ends_with("A_log") || n.ends_with("dt_bias") || n.contains("norm") {
        return QType::F32;
    }
    if n.ends_with("mlp.gate.weight") || n.contains("shared_expert_gate") || n.contains("block_inject_weight") || n.contains("in_proj_a") || n.contains("in_proj_b") {
        return QType::Bf16;
    }
    QType::Q8
}

/// The order dense tensors of one decoder layer are written in. Consecutive
/// tensors with the same input width and type are later read as one fused matrix.
pub fn layer_tensor_order(linear: bool, ple: bool) -> Vec<&'static str> {
    let mut v = vec![];
    v.extend([
        "attn_hyper_connection.hc_norm.weight",
        "attn_hyper_connection.input_mix_weight_down.weight",
        "attn_hyper_connection.input_mix_weight_up.weight",
        "attn_hyper_connection.block_inject_weight.weight",
        "mlp_hyper_connection.hc_norm.weight",
        "mlp_hyper_connection.input_mix_weight_down.weight",
        "mlp_hyper_connection.input_mix_weight_up.weight",
        "mlp_hyper_connection.block_inject_weight.weight",
    ]);
    if linear {
        v.extend([
            "linear_attn.in_proj_qkv.weight",
            "linear_attn.in_proj_z.weight",
            "linear_attn.in_proj_b.weight",
            "linear_attn.in_proj_a.weight",
            "linear_attn.conv1d.weight",
            "linear_attn.A_log",
            "linear_attn.dt_bias",
            "linear_attn.norm.weight",
            "linear_attn.out_proj.weight",
        ]);
    } else {
        v.extend([
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.indexer.index_qk_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "self_attn.indexer.q_layernorm.weight",
            "self_attn.indexer.k_layernorm.weight",
            "self_attn.o_proj.weight",
        ]);
    }
    v.extend([
        "mlp.gate.weight",
        "mlp.shared_expert_gate.weight",
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight",
    ]);
    if ple {
        v.extend([
            "ple.key_proj.weight",
            "ple.value_proj.weight",
            "ple.norm_key.weight",
            "ple.norm_query.weight",
            "ple.norm_conv.weight",
            "ple.conv1d.weight",
        ]);
    }
    v
}

/// Importance matrix written by tools/qwen4_ref.py calib.
pub struct IMatrix {
    dir: PathBuf,
    /// wait up to this many seconds for a layer's statistics (calibration still running)
    pub wait_secs: u64,
    experts: usize,
    hidden: usize,
    inter: usize,
}

impl IMatrix {
    pub fn open(dir: &Path) -> Result<IMatrix, String> {
        Self::open_wait(dir, 0)
    }
    pub fn open_wait(dir: &Path, wait_secs: u64) -> Result<IMatrix, String> {
        let t0 = std::time::Instant::now();
        while !dir.join("imatrix.json").exists() && t0.elapsed().as_secs() < wait_secs {
            std::thread::sleep(std::time::Duration::from_secs(5));
        }
        let j: Value = serde_json::from_slice(&std::fs::read(dir.join("imatrix.json")).map_err(|e| format!("imatrix: {e}"))?).map_err(|e| e.to_string())?;
        Ok(IMatrix {
            dir: dir.to_path_buf(),
            wait_secs,
            experts: j["experts"].as_u64().unwrap_or(256) as usize,
            hidden: j["hidden"].as_u64().unwrap_or(2048) as usize,
            inter: j["inter"].as_u64().unwrap_or(512) as usize,
        })
    }
    fn read(&self, tag: &str, what: &str) -> Option<Vec<f32>> {
        let b = std::fs::read(self.dir.join(format!("{tag}.{what}.f32"))).ok()?;
        Some(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    /// Per-expert importance for gate_up inputs (hidden) and down inputs (inter).
    /// Experts seen by few calibration tokens are pulled towards the layer prior
    /// (all tokens' x^2 for gate_up, a flat profile for down).
    pub fn layer(&self, tag: &str) -> Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let t0 = std::time::Instant::now();
        while !self.dir.join(format!("{tag}.cnt.f32")).exists() && t0.elapsed().as_secs() < self.wait_secs {
            std::thread::sleep(std::time::Duration::from_secs(5));
        }
        let gu = self.read(tag, "gu")?;
        let dn = self.read(tag, "dn")?;
        let cnt = self.read(tag, "cnt")?;
        let all = self.read(tag, "all")?;
        let (e, h, i) = (self.experts, self.hidden, self.inter);
        let tot: f32 = cnt.iter().sum::<f32>() / 8.0; // each token is counted by top-8 experts
        let prior_gu: Vec<f32> = all.iter().map(|v| v / tot.max(1.0)).collect();
        const N0: f32 = 8.0;
        let mut out_gu = Vec::with_capacity(e);
        let mut out_dn = Vec::with_capacity(e);
        for x in 0..e {
            let c = cnt[x];
            out_gu.push((0..h).map(|j| (gu[x * h + j] + N0 * prior_gu[j]) / (c + N0)).collect());
            let mean_dn = if c > 0.0 { dn[x * i..(x + 1) * i].iter().sum::<f32>() / (c * i as f32) } else { 1.0 };
            out_dn.push((0..i).map(|j| (dn[x * i + j] + N0 * mean_dn) / (c + N0)).collect());
        }
        Some((out_gu, out_dn))
    }
}

struct Src {
    shards: BTreeMap<String, SafeTensors>,
    files: BTreeMap<String, File>,
    wm: Map<String, Value>,
}

impl Src {
    fn open(dir: &Path) -> Result<Src, String> {
        let idx: Value = serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let wm = idx["weight_map"].as_object().ok_or("weight_map")?.clone();
        let mut shards = BTreeMap::new();
        let mut files = BTreeMap::new();
        for f in wm.values() {
            let f = f.as_str().unwrap();
            if !shards.contains_key(f) {
                shards.insert(f.to_string(), SafeTensors::open(&dir.join(f))?);
                files.insert(f.to_string(), File::open(dir.join(f)).map_err(|e| e.to_string())?);
            }
        }
        Ok(Src { shards, files, wm })
    }
    fn info(&self, name: &str) -> Result<(&SafeTensors, &crate::safetensors::TensorInfo), String> {
        let f = self.wm.get(name).and_then(|x| x.as_str()).ok_or(format!("tensor {name} not in checkpoint"))?;
        let st = &self.shards[f];
        Ok((st, st.tensors.get(name).ok_or(format!("{name} missing in {f}"))?))
    }
    fn has(&self, name: &str) -> bool {
        self.wm.contains_key(name)
    }
    fn shape(&self, name: &str) -> Result<Vec<usize>, String> {
        Ok(self.info(name)?.1.shape.clone())
    }
    /// Read (a byte sub-range of) a tensor as f32 with an explicit pread (JuiceFS-friendly).
    fn f32_range(&self, name: &str, elem0: usize, n: usize) -> Result<Vec<f32>, String> {
        let (st, ti) = self.info(name)?;
        let es = match ti.dtype.as_str() {
            "BF16" | "F16" => 2,
            "F32" => 4,
            d => return Err(format!("{name}: dtype {d}")),
        };
        // explicit parallel preads with retries (a transient read error on a
        // network/FUSE filesystem would be a SIGBUS through the mmap)
        let file = &self.files[self.wm[name].as_str().unwrap()];
        let _ = st;
        let mut raw = vec![0u8; n * es];
        super::store::read_par(file, &mut raw, (ti.start + elem0 * es) as u64, 8).map_err(|e| format!("{name}: {e}"))?;
        let b = &raw[..];
        Ok(match ti.dtype.as_str() {
            "BF16" => b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            "F16" => b.chunks_exact(2).map(|c| crate::num::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            _ => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        })
    }
    fn f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let n: usize = self.shape(name)?.iter().product();
        self.f32_range(name, 0, n)
    }
    fn i64(&self, name: &str) -> Result<Vec<u64>, String> {
        let (st, ti) = self.info(name)?;
        if ti.dtype != "I64" {
            return Err(format!("{name}: expected I64, got {}", ti.dtype));
        }
        Ok(st.map.as_slice()[ti.start..ti.end].chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u64).collect())
    }
    /// Hint the kernel to fetch a tensor's bytes ahead of use.
    fn prefetch(&self, name: &str) {
        if let Ok((st, ti)) = self.info(name) {
            st.map.advise(ti.start, ti.end - ti.start, libc::MADV_WILLNEED);
        }
    }
}

struct Writer {
    f: std::io::BufWriter<File>,
    pos: u64,
    tensors: Map<String, Value>,
    regions: Map<String, Value>,
    region_start: u64,
    stats: BTreeMap<String, (u64, u64)>, // type -> (params, bytes)
}

impl Writer {
    fn pad_to(&mut self, a: u64) -> Result<(), String> {
        let p = self.pos.div_ceil(a) * a;
        if p > self.pos {
            self.f.write_all(&vec![0u8; (p - self.pos) as usize]).map_err(|e| e.to_string())?;
            self.pos = p;
        }
        Ok(())
    }
    fn begin_region(&mut self) -> Result<(), String> {
        self.pad_to(REGION_ALIGN)?;
        self.region_start = self.pos;
        Ok(())
    }
    fn end_region(&mut self, name: &str) -> Result<(), String> {
        self.pad_to(REGION_ALIGN)?;
        self.regions.insert(name.into(), json!({"off": self.region_start, "len": self.pos - self.region_start}));
        Ok(())
    }
    fn put(&mut self, name: &str, ty: QType, shape: &[usize], bytes: &[u8], extra: Option<Value>, align: bool) -> Result<(), String> {
        if align {
            self.pad_to(ALIGN)?;
        }
        let mut e = json!({"dtype": ty.name(), "shape": shape, "off": self.pos, "len": bytes.len()});
        if let Some(Value::Object(x)) = extra {
            for (k, v) in x {
                e[k] = v;
            }
        }
        self.tensors.insert(name.into(), e);
        self.f.write_all(bytes).map_err(|e| e.to_string())?;
        self.pos += bytes.len() as u64;
        let params: u64 = shape.iter().product::<usize>() as u64;
        let s = self.stats.entry(ty.name().into()).or_insert((0, 0));
        s.0 += params;
        s.1 += bytes.len() as u64;
        Ok(())
    }
}

/// Quantise rows in parallel (rows split across the pool).
fn quantize_par(pool: &Pool, ty: QType, w: &[f32], n: usize, k: usize, imp: Option<&[f32]>) -> Vec<u8> {
    if n < 64 || matches!(ty, QType::F32 | QType::Bf16) {
        return quantize(ty, w, n, k, imp);
    }
    let chunks = (pool.threads() * 4).min(n);
    let per = n.div_ceil(chunks);
    let parts: Vec<std::sync::Mutex<Vec<u8>>> = (0..chunks).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    pool.run(chunks, |c| {
        let r0 = c * per;
        let r1 = ((c + 1) * per).min(n);
        if r0 < r1 {
            *parts[c].lock().unwrap() = quantize(ty, &w[r0 * k..r1 * k], r1 - r0, k, imp);
        }
    });
    let mut out = Vec::with_capacity(n * ty.row_bytes(k));
    for p in parts {
        out.extend_from_slice(&p.into_inner().unwrap());
    }
    out
}

fn override_for(name: &str, o: &ConvertOpts) -> Option<QType> {
    let mut t = None;
    for (pat, ty) in &o.overrides {
        if name.contains(pat.as_str()) {
            t = Some(*ty);
        }
    }
    t
}

fn resolve_type(name: &str, ndim: usize, o: &ConvertOpts) -> QType {
    override_for(name, o).unwrap_or_else(|| default_type(name, ndim))
}

fn write_dense(w: &mut Writer, src: &Src, pool: &Pool, o: &ConvertOpts, hf: &str, out: &str, prev: &mut Option<(QType, usize)>) -> Result<(), String> {
    let shape = src.shape(hf)?;
    let ndim = shape.len();
    let ty = resolve_type(out, ndim, o);
    let data = src.f32(hf)?;
    let (n, k) = if ndim == 1 { (1, shape[0]) } else { (shape[..ndim - 1].iter().product(), shape[ndim - 1]) };
    let ty = if !matches!(ty, QType::F32 | QType::Bf16) && k % 32 != 0 { QType::Bf16 } else { ty };
    let bytes = quantize_par(pool, ty, &data, n, k, None);
    // keep fusable neighbours (same type and input width) back to back
    let align = !matches!(prev, Some((pt, pk)) if *pt == ty && *pk == k && ndim == 2);
    w.put(out, ty, &shape, &bytes, None, align)?;
    *prev = if ndim == 2 { Some((ty, k)) } else { None };
    Ok(())
}

/// Convert the HF checkpoint at `src_dir` into `out`.
pub fn convert(src_dir: &Path, out: &Path, o: &ConvertOpts, mut progress: impl FnMut(&str)) -> Result<(), String> {
    let cfg_v: Value = serde_json::from_slice(&std::fs::read(src_dir.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut cfg = Q4Config::from_hf(&cfg_v)?;
    let src = Src::open(src_dir)?;
    let pool = Pool::new(o.threads.max(1));
    let imx = match &o.imatrix {
        Some(d) => Some(IMatrix::open_wait(d, o.imatrix_wait)?),
        None => None,
    };
    if imx.is_none() {
        progress("warning: no imatrix: experts are quantised with flat importance");
    }
    // PLE constants straight from the checkpoint (int64: must stay exact)
    let nl = o.max_layers.unwrap_or(cfg.layers).min(cfg.layers);
    if let Some(pl) = cfg.ple_layer {
        let p = format!("{LM}.layers.{pl}.ple.ple_embedding");
        cfg.ple_multipliers = src.i64(&format!("{p}.layer_multipliers"))?;
        cfg.ple_offsets = src.i64(&format!("{p}.ngram_heads_offsets"))?;
        cfg.ple_vocab_sizes = src.i64(&format!("{p}.ngram_heads_vocab_sizes"))?;
    }
    let ple_parts: Vec<String> = match cfg.ple_layer {
        Some(pl) => {
            let mut v: Vec<(usize, String)> = src
                .wm
                .keys()
                .filter(|k| k.starts_with(&format!("{LM}.layers.{pl}.ple.ple_embedding.ngram_embedding.shard_")))
                .map(|k| (k.rsplit("shard_").next().unwrap().split('.').next().unwrap().parse::<usize>().unwrap(), k.clone()))
                .collect();
            v.sort();
            v.into_iter().map(|x| x.1).collect()
        }
        None => vec![],
    };
    if !ple_parts.is_empty() {
        let s0 = src.shape(&ple_parts[0])?;
        cfg.ple_row_dim = s0[1];
        cfg.ple_rows = ple_parts.iter().map(|p| src.shape(p).map(|s| s[0]).unwrap_or(0)).sum();
    }
    let has_mtp = src.has("mtp.fc_embedding.weight");
    if has_mtp && cfg.mtp_layers == 0 {
        cfg.mtp_layers = 1;
    }

    let mut f = File::create(out).map_err(|e| format!("{}: {e}", out.display()))?;
    f.write_all(&vec![0u8; HEADER_RESERVE as usize]).map_err(|e| e.to_string())?;
    let mut w = Writer { f: std::io::BufWriter::with_capacity(8 << 20, f), pos: HEADER_RESERVE, tensors: Map::new(), regions: Map::new(), region_start: 0, stats: BTreeMap::new() };
    let t0 = std::time::Instant::now();

    // ---------------- core: everything that stays resident
    w.begin_region()?;
    let mut prev = None;
    for (hf, outn) in [
        (format!("{LM}.hyper_connection_mixer.hc_norm.weight"), "final.hc_norm.weight".to_string()),
        (format!("{LM}.hyper_connection_mixer.input_mix_weight_down.weight"), "final.input_mix_weight_down.weight".into()),
        (format!("{LM}.hyper_connection_mixer.input_mix_weight_up.weight"), "final.input_mix_weight_up.weight".into()),
    ] {
        write_dense(&mut w, &src, &pool, o, &hf, &outn, &mut prev)?;
    }
    for l in 0..nl {
        let ple = cfg.ple_layer == Some(l);
        for t in layer_tensor_order(cfg.linear[l], ple) {
            write_dense(&mut w, &src, &pool, o, &format!("{LM}.layers.{l}.{t}"), &format!("L{l}.{t}"), &mut prev)?;
        }
        progress(&format!("dense L{l} ({:.0}s)", t0.elapsed().as_secs_f64()));
    }
    if has_mtp {
        for t in ["pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "fc_embedding.weight", "fc_hidden.weight", "hyper_connection_mixer.hc_norm.weight", "hyper_connection_mixer.input_mix_weight_down.weight", "hyper_connection_mixer.input_mix_weight_up.weight"] {
            let outn = format!("MTP.{}", t.replace("hyper_connection_mixer", "mixer"));
            write_dense(&mut w, &src, &pool, o, &format!("mtp.{t}"), &outn, &mut prev)?;
        }
        for t in layer_tensor_order(false, false) {
            write_dense(&mut w, &src, &pool, o, &format!("mtp.layers.0.{t}"), &format!("MTP.{t}"), &mut prev)?;
        }
    }
    write_dense(&mut w, &src, &pool, o, "lm_head.weight", "lm_head", &mut prev)?;
    w.end_region("core")?;
    progress(&format!("core done: {:.2} GB ({:.0}s)", (w.pos - HEADER_RESERVE) as f64 / 1e9, t0.elapsed().as_secs_f64()));

    // ---------------- embedding (row reads)
    w.begin_region()?;
    {
        let name = format!("{LM}.embed_tokens.weight");
        let shape = src.shape(&name)?;
        let ty = resolve_type("embed", 2, o);
        let (n, k) = (shape[0], shape[1]);
        let mut bytes = Vec::with_capacity(n * ty.row_bytes(k));
        for r0 in (0..n).step_by(16384) {
            let r1 = (r0 + 16384).min(n);
            let d = src.f32_range(&name, r0 * k, (r1 - r0) * k)?;
            bytes.extend_from_slice(&quantize_par(&pool, ty, &d, r1 - r0, k, None));
        }
        w.put("embed", ty, &shape, &bytes, None, true)?;
    }
    w.end_region("embed")?;

    // ---------------- routed experts
    let mut expert_layers: Vec<(String, String)> = (0..nl).map(|l| (format!("{LM}.layers.{l}.mlp.experts"), format!("L{l}"))).collect();
    if has_mtp {
        expert_layers.push(("mtp.layers.0.mlp.experts".into(), "MTP".into()));
    }
    for (li, (hf, tag)) in expert_layers.iter().enumerate() {
        if let Some((nhf, _)) = expert_layers.get(li + 1) {
            src.prefetch(&format!("{nhf}.gate_up_proj"));
            src.prefetch(&format!("{nhf}.down_proj"));
        }
        let gu_name = format!("{hf}.gate_up_proj");
        let dn_name = format!("{hf}.down_proj");
        let gs = src.shape(&gu_name)?; // [E, 2I, H]
        let ds = src.shape(&dn_name)?; // [E, H, I]
        let (e, i2, h) = (gs[0], gs[1], gs[2]);
        let i = ds[2];
        let ty_gu = override_for(&format!("{tag}.mlp.experts.gate_up"), o).unwrap_or(o.experts);
        let ty_dn = override_for(&format!("{tag}.mlp.experts.down"), o).unwrap_or(o.experts);
        let imp = imx.as_ref().and_then(|m| m.layer(tag));
        if imx.is_some() && imp.is_none() {
            progress(&format!("warning: no imatrix for {tag}"));
        }
        let gu_b = ty_gu.row_bytes(h) * i2;
        let dn_b = ty_dn.row_bytes(i) * h;
        let stride = gu_b + dn_b;
        w.begin_region()?;
        let base = w.pos;
        // experts in parallel, written in order
        let mut done = 0;
        while done < e {
            let batch = (e - done).min(16);
            let res: Vec<std::sync::Mutex<Vec<u8>>> = (0..batch).map(|_| std::sync::Mutex::new(Vec::new())).collect();
            let gu_all = src.f32_range(&gu_name, done * i2 * h, batch * i2 * h)?;
            let dn_all = src.f32_range(&dn_name, done * h * i, batch * h * i)?;
            pool.run(batch, |b| {
                let x = done + b;
                let g = &gu_all[b * i2 * h..(b + 1) * i2 * h];
                let d = &dn_all[b * h * i..(b + 1) * h * i];
                let (ig, id) = match &imp {
                    Some((a, c)) => (Some(a[x].as_slice()), Some(c[x].as_slice())),
                    None => (None, None),
                };
                let mut v = quantize(ty_gu, g, i2, h, ig);
                v.extend_from_slice(&quantize(ty_dn, d, h, i, id));
                *res[b].lock().unwrap() = v;
            });
            for r in res {
                let v = r.into_inner().unwrap();
                assert_eq!(v.len(), stride);
                w.f.write_all(&v).map_err(|e| e.to_string())?;
                w.pos += v.len() as u64;
            }
            done += batch;
        }
        w.tensors.insert(format!("{tag}.mlp.experts.gate_up"), json!({"dtype": ty_gu.name(), "shape": [e, i2, h], "off": base, "len": stride * e, "stride": stride}));
        w.tensors.insert(format!("{tag}.mlp.experts.down"), json!({"dtype": ty_dn.name(), "shape": [e, h, i], "off": base + gu_b as u64, "len": stride * e, "stride": stride}));
        for (ty, params, bytes) in [(ty_gu, e * i2 * h, e * gu_b), (ty_dn, e * h * i, e * dn_b)] {
            let s = w.stats.entry(ty.name().into()).or_insert((0, 0));
            s.0 += params as u64;
            s.1 += bytes as u64;
        }
        w.end_region(&format!("{tag}.experts"))?;
        progress(&format!("experts {tag} ({}/{}) {:.1} GB written ({:.0}s)", li + 1, expert_layers.len(), w.pos as f64 / 1e9, t0.elapsed().as_secs_f64()));
    }

    // ---------------- PLE n-gram table: the 128 shards concatenated row-wise
    if let (Some(pf), false) = (&o.ple_file, ple_parts.is_empty()) {
        let (ty, rows, k, off, len) = read_ple_header(pf)?;
        if rows != cfg.ple_rows || k != cfg.ple_row_dim {
            return Err(format!("{}: {rows}x{k} does not match the checkpoint ({}x{})", pf.display(), cfg.ple_rows, cfg.ple_row_dim));
        }
        let name = pf.file_name().unwrap().to_string_lossy().to_string();
        w.tensors.insert("ple.table".into(), json!({"dtype": ty.name(), "shape": [rows, k], "off": off, "len": len, "file": name}));
        let s = w.stats.entry(ty.name().into()).or_insert((0, 0));
        s.0 += (rows * k) as u64;
        s.1 += len;
    } else if !ple_parts.is_empty() {
        w.begin_region()?;
        let ty = override_for("ple.table", o).unwrap_or(o.ple);
        let k = cfg.ple_row_dim;
        let base = w.pos;
        let mut rows = 0usize;
        for (pi, p) in ple_parts.iter().enumerate() {
            if let Some(nx) = ple_parts.get(pi + 1) {
                src.prefetch(nx);
            }
            let n = src.shape(p)?[0];
            for r0 in (0..n).step_by(65536) {
                let r1 = (r0 + 65536).min(n);
                let d = src.f32_range(p, r0 * k, (r1 - r0) * k)?;
                let b = quantize_par(&pool, ty, &d, r1 - r0, k, None);
                w.f.write_all(&b).map_err(|e| e.to_string())?;
                w.pos += b.len() as u64;
            }
            rows += n;
            if pi % 8 == 7 {
                progress(&format!("PLE {}/{} ({:.0}s)", pi + 1, ple_parts.len(), t0.elapsed().as_secs_f64()));
            }
        }
        w.tensors.insert("ple.table".into(), json!({"dtype": ty.name(), "shape": [rows, k], "off": base, "len": w.pos - base}));
        let s = w.stats.entry(ty.name().into()).or_insert((0, 0));
        s.0 += (rows * k) as u64;
        s.1 += w.pos - base;
        w.end_region("ple")?;
    }
    let total = w.pos;
    w.f.flush().map_err(|e| e.to_string())?;
    let mut f = w.f.into_inner().map_err(|e| e.to_string())?;
    let stats: Map<String, Value> = w.stats.iter().map(|(k, (p, b))| (k.clone(), json!({"params": p, "bytes": b}))).collect();
    let mut cfg_j = cfg.to_json();
    if nl < cfg.layers {
        cfg_j["num_hidden_layers"] = json!(nl);
        cfg_j["layer_types"] = json!(cfg.linear[..nl].iter().map(|l| if *l { "linear_attention" } else { "full_attention" }).collect::<Vec<_>>());
    }
    let header = json!({
        "format": "glint/2", "family": "qwen4",
        "source": "Qwen/Qwen4-35B-A3B (BF16) -> vargfell mixed precision",
        "quant": {"experts": o.experts.name(), "ple": o.ple.name(), "group": 32, "imatrix": o.imatrix.is_some(),
                   "overrides": o.overrides.iter().map(|(p, t)| format!("{p}={}", t.name())).collect::<Vec<_>>()},
        "config": cfg_j, "tensors": w.tensors, "regions": w.regions, "stats": stats, "total_bytes": total,
    });
    let hb = serde_json::to_vec(&header).unwrap();
    if 16 + hb.len() as u64 > HEADER_RESERVE {
        return Err(format!("header too large: {}", hb.len()));
    }
    f.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    f.write_all(MAGIC).map_err(|e| e.to_string())?;
    f.write_all(&(hb.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(&hb).map_err(|e| e.to_string())?;
    f.sync_all().ok();
    let mut s = String::new();
    for (k, (p, b)) in &w.stats {
        s.push_str(&format!("  {k}: {:.2} G params, {:.2} GB ({:.2} bit)\n", *p as f64 / 1e9, *b as f64 / 1e9, *b as f64 * 8.0 / *p as f64));
    }
    progress(&format!("done: {} = {:.2} GB in {:.0}s\n{s}", out.display(), total as f64 / 1e9, t0.elapsed().as_secs_f64()));
    Ok(())
}

// On-disk tag inherited from Glint, kept byte-for-byte on purpose: files converted by Glint
// (.glint) open in Vargfell unchanged, and Vargfell (.vgf) files are the same format. See docs/FORMAT.md.
pub const PLE_MAGIC: &[u8; 8] = b"GLINTPLE";

/// (type, rows, row dim, data offset, data length) of a PLE sidecar file.
pub fn read_ple_header(p: &Path) -> Result<(QType, usize, usize, u64, u64), String> {
    use std::io::Read;
    let mut f = File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut h = [0u8; 16];
    f.read_exact(&mut h).map_err(|e| e.to_string())?;
    if &h[..8] != PLE_MAGIC {
        return Err(format!("{}: not a vargfell PLE file", p.display()));
    }
    let n = u64::from_le_bytes(h[8..16].try_into().unwrap()) as usize;
    let mut b = vec![0u8; n];
    f.read_exact(&mut b).map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_slice(&b).map_err(|e| e.to_string())?;
    if v["complete"].as_bool() != Some(true) {
        return Err(format!("{}: incomplete PLE file", p.display()));
    }
    Ok((
        QType::parse(v["dtype"].as_str().unwrap_or("")).ok_or("ple dtype")?,
        v["rows"].as_u64().unwrap() as usize,
        v["k"].as_u64().unwrap() as usize,
        v["off"].as_u64().unwrap(),
        v["len"].as_u64().unwrap(),
    ))
}

/// Write the PLE n-gram table alone (it does not depend on calibration), so it
/// can be produced while the imatrix is still being collected, and shipped as
/// its own download.
pub fn convert_ple(src_dir: &Path, out: &Path, ty: QType, threads: usize, mut progress: impl FnMut(&str)) -> Result<(), String> {
    let cfg_v: Value = serde_json::from_slice(&std::fs::read(src_dir.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let cfg = Q4Config::from_hf(&cfg_v)?;
    let src = Src::open(src_dir)?;
    let pool = Pool::new(threads.max(1));
    let pl = cfg.ple_layer.ok_or("model has no PLE layer")?;
    let mut parts: Vec<(usize, String)> = src
        .wm
        .keys()
        .filter(|k| k.starts_with(&format!("{LM}.layers.{pl}.ple.ple_embedding.ngram_embedding.shard_")))
        .map(|k| (k.rsplit("shard_").next().unwrap().split('.').next().unwrap().parse::<usize>().unwrap(), k.clone()))
        .collect();
    parts.sort();
    let k = src.shape(&parts[0].1)?[1];
    let mut f = std::io::BufWriter::with_capacity(8 << 20, File::create(out).map_err(|e| e.to_string())?);
    let data_off = REGION_ALIGN;
    f.write_all(&vec![0u8; data_off as usize]).map_err(|e| e.to_string())?;
    let t0 = std::time::Instant::now();
    let mut rows = 0usize;
    let mut len = 0u64;
    for (pi, (_, p)) in parts.iter().enumerate() {
        if let Some((_, nx)) = parts.get(pi + 1) {
            src.prefetch(nx);
        }
        let n = src.shape(p)?[0];
        for r0 in (0..n).step_by(65536) {
            let r1 = (r0 + 65536).min(n);
            let d = src.f32_range(p, r0 * k, (r1 - r0) * k)?;
            let b = quantize_par(&pool, ty, &d, r1 - r0, k, None);
            f.write_all(&b).map_err(|e| e.to_string())?;
            len += b.len() as u64;
        }
        rows += n;
        if pi % 4 == 3 {
            progress(&format!("PLE {}/{} ({:.0}s)", pi + 1, parts.len(), t0.elapsed().as_secs_f64()));
        }
    }
    let mut f = f.into_inner().map_err(|e| e.to_string())?;
    let h = serde_json::to_vec(&json!({"format": "glint-ple/1", "dtype": ty.name(), "rows": rows, "k": k, "off": data_off, "len": len, "complete": true})).unwrap();
    f.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    f.write_all(PLE_MAGIC).map_err(|e| e.to_string())?;
    f.write_all(&(h.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(&h).map_err(|e| e.to_string())?;
    f.sync_all().ok();
    progress(&format!("PLE done: {rows} rows, {:.2} GB in {:.0}s", (data_off + len) as f64 / 1e9, t0.elapsed().as_secs_f64()));
    Ok(())
}

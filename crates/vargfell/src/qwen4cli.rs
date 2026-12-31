//! Qwen4 commands: convert (HF BF16 -> mixed-precision .vgf) and eval
//! (KL / top-1 against the BF16 reference written by tools/qwen4_ref.py).

use vargfell_core::qwen4::convert::{convert, ConvertOpts};
use vargfell_core::qwen4::model::{Model, MtpState, State};
use vargfell_core::qwen4::quant::QType;
use vargfell_core::qwen4::store::Store;
use std::io::Read;
use std::path::{Path, PathBuf};

fn arg<'a>(a: &'a [String], k: &str) -> Option<&'a str> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).map(|s| s.as_str())
}

pub fn cmd_convert(rest: &[String]) {
    if rest.len() < 2 {
        eprintln!("vargfell qwen4-convert <Qwen4 HF dir> <out.vgf> [--imatrix DIR] [--experts q4a|q4s|q8] [--ple q8|q4a|q4s] [--set PATTERN=TYPE]... [--threads N] [--layers N]");
        std::process::exit(2);
    }
    let mut o = ConvertOpts::default();
    o.imatrix = arg(rest, "--imatrix").map(PathBuf::from);
    if let Some(t) = arg(rest, "--experts") {
        o.experts = QType::parse(t).expect("--experts type");
    }
    if let Some(t) = arg(rest, "--ple") {
        o.ple = QType::parse(t).expect("--ple type");
    }
    o.threads = arg(rest, "--threads").and_then(|x| x.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2));
    o.max_layers = arg(rest, "--layers").and_then(|x| x.parse().ok());
    o.ple_file = arg(rest, "--ple-file").map(PathBuf::from);
    o.imatrix_wait = arg(rest, "--imatrix-wait").and_then(|x| x.parse().ok()).unwrap_or(0);
    let mut i = 0;
    while i < rest.len() {
        if rest[i] == "--set" {
            let (p, t) = rest[i + 1].split_once('=').expect("--set PATTERN=TYPE");
            o.overrides.push((p.to_string(), QType::parse(t).expect("type")));
        }
        i += 1;
    }
    if let Err(e) = convert(Path::new(&rest[0]), Path::new(&rest[1]), &o, |m| eprintln!("[convert] {m}")) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
    // the tokenizer files travel with the model
    let dst = Path::new(&rest[1]).parent().unwrap_or(Path::new("."));
    for f in ["tiktoken.model", "tokenizer_config.json"] {
        let s = Path::new(&rest[0]).join(f);
        if s.exists() && s != dst.join(f) {
            std::fs::copy(&s, dst.join(f)).ok();
        }
    }
}

fn read_tokens(p: &Path) -> Vec<u32> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(p).expect("tokens file")).expect("json");
    let a = if v.get("ids").is_some() { &v["ids"] } else { &v };
    a.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

fn log_softmax(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::MIN, f32::max);
    let s: f64 = x.iter().map(|v| ((v - m) as f64).exp()).sum();
    let l = m + s.ln() as f32;
    for v in x.iter_mut() {
        *v -= l;
    }
}

fn argmax(x: &[f32]) -> usize {
    let mut b = 0;
    for i in 1..x.len() {
        if x[i] > x[b] {
            b = i;
        }
    }
    b
}

/// vargfell qwen4-convert-ple <Qwen4 HF dir> <out.ple> [--ple q8|q4a] [--threads N]
pub fn cmd_convert_ple(rest: &[String]) {
    let ty = arg(rest, "--ple").and_then(QType::parse).unwrap_or(QType::Q8);
    let threads = arg(rest, "--threads").and_then(|x| x.parse().ok()).unwrap_or(2);
    if let Err(e) = vargfell_core::qwen4::convert::convert_ple(Path::new(&rest[0]), Path::new(&rest[1]), ty, threads, |m| eprintln!("[ple] {m}")) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// vargfell qwen4-eval <model.vgf> <tokens.json> [--ref ref_logprobs.f16] [--chunk N] [--out result.json] [--routes DIR]
pub fn cmd_eval(rest: &[String]) {
    let model_p = Path::new(&rest[0]);
    let toks = read_tokens(Path::new(&rest[1]));
    let n_lim: Option<usize> = arg(rest, "--tokens").and_then(|x| x.parse().ok());
    let toks: Vec<u32> = match n_lim {
        Some(n) => toks[..n.min(toks.len())].to_vec(),
        None => toks,
    };
    let chunk: usize = arg(rest, "--chunk").and_then(|x| x.parse().ok()).unwrap_or(toks.len());
    let threads: usize = arg(rest, "--threads").and_then(|x| x.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2));
    let budget: f64 = arg(rest, "--expert-gb").and_then(|x| x.parse().ok()).unwrap_or(0.6);
    let t0 = std::time::Instant::now();
    let store = Store::open(model_p, (budget * 1e9) as usize, |m| eprintln!("[eval] {m}")).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1)
    });
    let mut model = Model::new(store, threads);
    let cfg = model.cfg.clone();
    let v = cfg.vocab;
    let s = toks.len();
    // --routes DIR: routing replay (Gate B). DIR/routes.u8 = [layers][tokens][topk] expert ids of the
    // BF16 reference (written by qwen4_ref.py sim), DIR/routes.json = {"layers", "tokens", "topk"}.
    if let Some(rd) = arg(rest, "--routes") {
        let rd = Path::new(rd);
        let m: serde_json::Value = serde_json::from_slice(&std::fs::read(rd.join("routes.json")).expect("routes.json")).unwrap();
        let (nl, nt, k) = (m["layers"].as_u64().unwrap() as usize, m["tokens"].as_u64().unwrap() as usize, m["topk"].as_u64().unwrap() as usize);
        assert_eq!(nl, cfg.layers, "routes: layer count");
        assert_eq!(k, cfg.topk, "routes: topk");
        assert!(nt >= s, "routes cover {nt} tokens, eval has {s}");
        let b = std::fs::read(rd.join("routes.u8")).expect("routes.u8");
        assert_eq!(b.len(), nl * nt * k, "routes.u8 size");
        model.route_replay = Some(b.chunks_exact(nt * k).map(|c| c.to_vec()).collect());
        eprintln!("[eval] routing replayed from {} ({nl} layers x {nt} tokens x top-{k})", rd.display());
    }
    eprintln!("[eval] {s} tokens, chunk {chunk}, {threads} threads");
    if arg(rest, "--preload").is_some() || std::env::var_os("VARGFELL_PRELOAD_ROWS").is_some() {
        // slow random reads (network FS): fetch the embedding / PLE rows ahead in big windows
        let tp = std::time::Instant::now();
        model.store.preload_rows("embed", &toks.iter().map(|&x| x as usize).collect::<Vec<_>>());
        model.store.preload_rows("ple.table", &model.ple_rows_for(&toks));
        eprintln!("[eval] preloaded rows in {:.0}s", tp.elapsed().as_secs_f64());
    }
    let mut st = State::new(&cfg);
    let hd = cfg.hcd();
    let mut hidden = Vec::with_capacity(s * hd);
    let mut p = 0;
    while p < s {
        let e = (p + chunk).min(s);
        let tf = std::time::Instant::now();
        let o = model.forward(&mut st, &toks[p..e], 0, false);
        hidden.extend_from_slice(&o.hidden);
        eprintln!("[eval] forward {p}..{e} in {:.1}s", tf.elapsed().as_secs_f64());
        p = e;
    }
    let fwd_s = t0.elapsed().as_secs_f64();
    // per-token comparison against the reference log-probs
    // reference log-probs: one [S, V] f16 file, or a directory of per-vocab-chunk [S, b-a] files (meta.json)
    let mut refb: Option<std::fs::File> = None;
    let mut ref_chunks: Vec<(usize, usize, std::fs::File)> = Vec::new();
    if let Some(r) = arg(rest, "--ref") {
        let rp = Path::new(r);
        if rp.is_dir() {
            let m: serde_json::Value = serde_json::from_slice(&std::fs::read(rp.join("meta.json")).expect("meta.json")).unwrap();
            for c in m["chunks"].as_array().unwrap() {
                let (a, b) = (c[0].as_u64().unwrap() as usize, c[1].as_u64().unwrap() as usize);
                ref_chunks.push((a, b, std::fs::File::open(rp.join(format!("{a:06}_{b:06}.f16"))).expect("chunk")));
            }
        } else {
            refb = Some(std::fs::File::open(rp).expect("ref file"));
        }
    }
    let have_ref = refb.is_some() || !ref_chunks.is_empty();
    let mut kl = Vec::with_capacity(s);
    let mut top1 = 0usize;
    let mut hit: Vec<u8> = Vec::new(); // per position: reference argmax == engine argmax
    let mut nll = 0f64;
    let mut am_main = Vec::with_capacity(s);
    let mut rowbuf = vec![0u8; v * 2];
    let tab = vargfell_core::num::f16_table();
    for a in (0..s).step_by(32) {
        let b = (a + 32).min(s);
        let rows: Vec<usize> = (a..b).collect();
        let lg = model.logits(&hidden, &rows);
        for (i, r) in rows.iter().enumerate() {
            let mut l = lg[i * v..(i + 1) * v].to_vec();
            log_softmax(&mut l);
            let am = argmax(&l);
            am_main.push(am);
            if *r + 1 < s {
                nll -= l[toks[r + 1] as usize] as f64;
            }
            if have_ref {
                if let Some(f) = refb.as_mut() {
                    f.read_exact(&mut rowbuf).expect("ref row");
                } else {
                    use std::os::unix::fs::FileExt;
                    for (a, b, f) in &ref_chunks {
                        let w = b - a;
                        let mut tries = 0;
                        while let Err(e) = f.read_exact_at(&mut rowbuf[2 * a..2 * b], (*r * w * 2) as u64) {
                            tries += 1;
                            if tries > 50 {
                                panic!("ref chunk read: {e}");
                            }
                            std::thread::sleep(std::time::Duration::from_millis(300));
                        }
                    }
                }
                let mut k = 0f64;
                let mut ra = 0usize;
                let mut rv = f32::MIN;
                for j in 0..v {
                    let lp = tab.get(u16::from_le_bytes([rowbuf[2 * j], rowbuf[2 * j + 1]]));
                    if lp > rv {
                        rv = lp;
                        ra = j;
                    }
                    k += (lp as f64).exp() * (lp as f64 - l[j] as f64);
                }
                kl.push(k.max(0.0));
                hit.push((ra == am) as u8);
                if ra == am {
                    top1 += 1;
                }
            }
        }
    }
    let mut res = serde_json::json!({
        "tokens": s, "forward_secs": fwd_s,
        "ppl": (nll / (s - 1) as f64).exp(),
        "expert_cache": format!("{:?}", model.store.cache_stats()),
        "expert_read_gb": model.store.read_bytes.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9,
    });
    if !kl.is_empty() {
        let mut sorted = kl.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = kl.iter().sum::<f64>() / kl.len() as f64;
        res["kl_mean"] = serde_json::json!(mean);
        res["kl_p99"] = serde_json::json!(sorted[(sorted.len() * 99 / 100).min(sorted.len() - 1)]);
        res["kl_max"] = serde_json::json!(sorted[sorted.len() - 1]);
        res["top1"] = serde_json::json!(top1 as f64 / kl.len() as f64);
        // per segment (first/second/third of the sequence: code, maths, chat)
        let seg = |a: usize, b: usize| kl[a..b].iter().sum::<f64>() / (b - a).max(1) as f64;
        res["kl_thirds"] = serde_json::json!([seg(0, s / 3), seg(s / 3, 2 * s / 3), seg(2 * s / 3, s)]);
        // worst positions (position, KL, current token, next token)
        let mut idx: Vec<usize> = (0..kl.len()).collect();
        idx.sort_by(|&a, &b| kl[b].partial_cmp(&kl[a]).unwrap());
        res["kl_worst"] = serde_json::json!(idx.iter().take(12).map(|&i| serde_json::json!({
            "pos": i, "kl": kl[i], "tok": toks[i], "next": toks.get(i + 1).copied(), "argmax": am_main[i],
        })).collect::<Vec<_>>());
        let kl_out = arg(rest, "--kl-out").map(|x| x.to_string()).or_else(|| arg(rest, "--out").map(|o| format!("{o}.kl.f32")));
        if let Some(o) = kl_out.as_deref() {
            let b: Vec<u8> = kl.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect();
            std::fs::write(o, b).ok();
            std::fs::write(o.replace(".kl.f32", ".top1.u8"), &hit).ok();
        }
        res["act"] = serde_json::json!(if std::env::var_os("VARGFELL_ACT_F32").is_some() { "f32 (diagnostic)" } else if vargfell_core::qwen4::quant::act_x2() { "x2 (residual int8)" } else { "int8" });
    }
    // MTP head: (h_t, x_{t+1}) -> x_{t+2}
    if model.mtp.is_some() && arg(rest, "--no-mtp").is_none() && s > 2 {
        let mut ms = MtpState::default();
        let o = model.mtp_forward(&mut ms, &hidden[..(s - 1) * hd], &toks[1..], 0);
        let mut ok_text = 0;
        let mut ok_main = 0;
        for a in (0..s - 2).step_by(32) {
            let b = (a + 32).min(s - 2);
            let rows: Vec<usize> = (a..b).collect();
            let lg = model.mtp_logits(&o.hidden, &rows);
            for (i, r) in rows.iter().enumerate() {
                let am = argmax(&lg[i * v..(i + 1) * v]);
                if am == toks[r + 2] as usize {
                    ok_text += 1;
                }
                if am == am_main[r + 1] {
                    ok_main += 1;
                }
            }
        }
        res["mtp_top1_vs_text"] = serde_json::json!(ok_text as f64 / (s - 2) as f64);
        res["mtp_top1_vs_main_greedy"] = serde_json::json!(ok_main as f64 / (s - 2) as f64);
    }
    res["total_secs"] = serde_json::json!(t0.elapsed().as_secs_f64());
    let out = serde_json::to_string_pretty(&res).unwrap();
    println!("{out}");
    if let Some(o) = arg(rest, "--out") {
        std::fs::write(o, &out).ok();
    }
}

/// vargfell qwen4-tokcheck <dir with tiktoken.model> <tokenizer_cases.json>
pub fn cmd_tokcheck(rest: &[String]) {
    use vargfell_core::chat::Message;
    use vargfell_core::qwen4::tokenizer::Qwen4Tokenizer;
    let tok = Qwen4Tokenizer::from_dir(Path::new(&rest[0])).expect("tokenizer");
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&rest[1]).unwrap()).unwrap();
    let (mut ok, mut n) = (0, 0);
    for c in v["text"].as_array().unwrap() {
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let got = tok.encode(c["text"].as_str().unwrap());
        n += 1;
        if got == want {
            ok += 1;
        } else {
            println!("MISMATCH text {:?}\n  want {:?}\n  got  {:?}", c["text"], want, got);
        }
    }
    for c in v["chat"].as_array().unwrap() {
        let msgs: Vec<Message> = c["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| Message {
                role: m["role"].as_str().unwrap().into(),
                content: m["content"].as_str().unwrap_or("").into(),
                reasoning: m["reasoning_content"].as_str().unwrap_or("").into(),
            })
            .collect();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let got = vargfell_core::qwen4::chat::encode(&tok, &msgs, c["effort"].as_str().unwrap(), true, None);
        n += 1;
        if got == want {
            ok += 1;
        } else {
            let d = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
            println!("MISMATCH chat effort {} at {d}: want {:?} got {:?}", c["effort"], &want[d.saturating_sub(3)..(d + 8).min(want.len())], &got[d.saturating_sub(3)..(d + 8).min(got.len())]);
        }
    }
    println!("tokenizer check: {ok}/{n} identical to the official Qwen4 tokenizer");
}

/// vargfell qwen4-gen <model.vgf> "<prompt>" [--max N] [--draft K] [--effort off|low|high] [--expert-gb G]
/// Greedy generation; with --draft 0 vs K the token streams must be identical (lossless MTP speculation).
pub fn cmd_gen(rest: &[String]) {
    use vargfell_core::chat::{ChatOptions, Event, Message};
    use vargfell_core::engine::GenParams;
    use vargfell_core::qwen4::{engine::Q4Engine, tokenizer::Qwen4Tokenizer};
    use vargfell_core::sampler::SamplerCfg;
    let model_p = Path::new(&rest[0]);
    let prompt = rest[1].clone();
    let max: usize = arg(rest, "--max").and_then(|x| x.parse().ok()).unwrap_or(48);
    let draft: usize = arg(rest, "--draft").and_then(|x| x.parse().ok()).unwrap_or(2);
    let effort = arg(rest, "--effort").unwrap_or("off").to_string();
    let threads: usize = arg(rest, "--threads").and_then(|x| x.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2));
    let budget: f64 = arg(rest, "--expert-gb").and_then(|x| x.parse().ok()).unwrap_or(1.0);
    let store = Store::open(model_p, (budget * 1e9) as usize, |m| eprintln!("[gen] {m}")).expect("open");
    let model = Model::new(store, threads);
    let tok = Qwen4Tokenizer::from_dir(model_p.parent().unwrap_or(Path::new("."))).expect("tokenizer");
    let mut e = Q4Engine::new(model, tok, 8192);
    e.draft_max = draft;
    let msgs = vec![Message { role: "user".into(), content: prompt, ..Default::default() }];
    let opt = ChatOptions { reasoning_effort: effort.clone(), think: effort != "off", ..Default::default() };
    let params = GenParams { max_new: max, sampler: SamplerCfg { temperature: 0.0, top_k: 1, top_p: 1.0, seed: 1 } };
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let mut text = String::new();
    let st = e.chat(&msgs, &opt, &params, &cancel, &mut |_, _| {}, &mut |ev, _| {
        if let Event::Text { text: t, .. } = ev {
            text.push_str(t);
            eprint!("{t}");
        }
        true
    });
    let gen: Vec<u32> = e.ctx[st.prompt_tokens..].to_vec();
    println!(
        "{}",
        serde_json::json!({"draft": draft, "tokens": gen, "text": text, "gen_tokens": st.gen_tokens, "passes": st.passes,
            "drafted": st.drafted, "accepted": st.accepted, "prefill_s": st.prefill_secs, "gen_s": st.gen_secs,
            "tok_s": st.tok_per_sec(), "expert_cache": format!("{:?}", e.model.store.cache_stats())})
    );
}

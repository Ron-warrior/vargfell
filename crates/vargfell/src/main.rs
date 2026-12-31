mod qwen4cli;
mod server;
mod zcli;

use vargfell_core::chat::{ChatOptions, Event, Message};
use vargfell_core::engine::{Engine, GenParams};
use vargfell_core::model::Model;
use vargfell_core::sampler::SamplerCfg;
use vargfell_core::store::{auto_budget, Store};
use vargfell_core::tokenizer::Tokenizer;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

const USAGE: &str = "vargfell — on-device inference engine for Qwen4-35B-A3B (dsq163, default) and Muse Glimmer 1.5 30B

USAGE:
  vargfell convert <Muse-Glimmer-1.5-30B-INT4 dir> <out.vgf>
  vargfell chat    <model.vgf> [options]
  vargfell serve   <model.vgf> [options] [--port 8378] [--host 127.0.0.1]
  vargfell bench   <model.vgf> [options]
  vargfell plan    <model.vgf> [--budget-gb N]
  vargfell fetchplan <meta dir> <out.vgf>   (phone install: ranges to download)
  vargfell qwen4-convert <Qwen4 HF dir> <out.vgf> [--imatrix DIR] [--experts q4a|q6s|q8] [--ple q8] [--ple-file out.ple] [--set PAT=TYPE]
  vargfell qwen4-convert-ple <Qwen4 HF dir> <out.ple> [--ple q8]
      Vargfell d16 recipe: qwen4-convert-ple first, then
      qwen4-convert ... --experts q8 --set _proj=bf16 --set input_mix_weight=bf16 --ple-file <out.ple>
  vargfell qwen4-eval <qwen4.vgf> <tokens.json> [--ref ref_logprobs.f16]   (KL / top-1 vs BF16)

OPTIONS:
  --tokenizer <path>    tokenizer.json (default: next to the model)
  --budget-gb <N>       RAM for weights (default: MemAvailable - 1.5 GB)
  --ring <N>            streaming buffers (default 3)
  --threads <N>         compute threads (default: one per big core)
  --ctx <N>             max context tokens (default 32768)
  --effort <e>          reasoning effort off|low|medium|high|xhigh (default high)
  --draft <N>           max speculative tokens per pass (default 15, 0 = off)
  --drafter <dir|none>  DFlash-2 drafter dir (default: <model dir>/assistant)
  --sessions <dir>      where parked chats' caches go (default: <model dir>/sessions)
  --gpu <share|off>     share of each multi-token matmul on the GPU (default: from vargfell-tune.json)
  --temp/--top-k/--top-p  sampling (defaults 1.0 / 64 / 0.95)

ENV:
  VARGFELL_ACT_X2=0     turn off residual int8 (x2) activations for Qwen4 models (default on)
";

pub struct Opts {
    pub model: PathBuf,
    pub tokenizer: PathBuf,
    pub budget: u64,
    pub ring: usize,
    pub threads: usize,
    pub ctx: usize,
    pub effort: String,
    pub draft: usize,
    pub sampler: SamplerCfg,
    pub port: u16,
    pub host: String,
    pub drafter: Option<PathBuf>,
    pub sessions: Option<PathBuf>,
    /// GPU share of each matmul (0 = off); from vargfell-tune.json unless --gpu is given
    pub gpu: f32,
}

fn parse(args: &[String]) -> Opts {
    let model = PathBuf::from(args.first().expect("model path"));
    let mut o = Opts {
        tokenizer: model.parent().unwrap_or(Path::new(".")).join("tokenizer.json"),
        model,
        budget: auto_budget(3 << 29),
        ring: 3,
        threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).saturating_sub(1).max(1),
        ctx: 32768,
        effort: "high".into(),
        draft: 15,
        sampler: SamplerCfg::default(),
        port: 8378,
        host: "127.0.0.1".into(),
        drafter: None,
        sessions: None,
        gpu: 0.0,
    };
    let dir = o.model.parent().unwrap_or(Path::new(".")).to_path_buf();
    if dir.join("assistant/model.safetensors").exists() {
        o.drafter = Some(dir.join("assistant"));
    }
    o.sessions = Some(dir.join("sessions"));
    o.threads = vargfell_core::cpu::default_threads();
    // settings measured on this phone by `vargfell tune` / the app's speed test
    if let Some(t) = vargfell_core::diag::Tune::load(&o.model) {
        t.apply_io();
        o.threads = t.threads.max(1);
        o.gpu = t.gpu_share;
        if let Some(b) = t.budget_gb {
            o.budget = (b * 1e9) as u64;
        }
    }
    let mut i = 1;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--tokenizer" => o.tokenizer = v.into(),
            "--budget-gb" => o.budget = (v.parse::<f64>().unwrap() * 1e9) as u64,
            "--ring" => o.ring = v.parse().unwrap(),
            "--threads" => o.threads = v.parse().unwrap(),
            "--ctx" => o.ctx = v.parse().unwrap(),
            "--effort" => o.effort = v,
            "--draft" => o.draft = v.parse().unwrap(),
            "--temp" => o.sampler.temperature = v.parse().unwrap(),
            "--top-k" => o.sampler.top_k = v.parse().unwrap(),
            "--top-p" => o.sampler.top_p = v.parse().unwrap(),
            "--seed" => o.sampler.seed = v.parse().unwrap(),
            "--port" => o.port = v.parse().unwrap(),
            "--host" => o.host = v,
            "--drafter" => o.drafter = if v == "none" { None } else { Some(v.into()) },
            "--sessions" => o.sessions = Some(v.into()),
            "--gpu" => o.gpu = if v == "off" { 0.0 } else { v.parse().unwrap() },
            x => {
                eprintln!("unknown option {x}\n{USAGE}");
                std::process::exit(2);
            }
        }
        i += 2;
    }
    o
}

pub fn load_engine(o: &Opts, log: &mut dyn FnMut(&str)) -> Result<Engine, String> {
    let tok = Tokenizer::from_file(&o.tokenizer)?;
    log("tokenizer ready");
    log(&format!("cpu: {}, {} compute threads", vargfell_core::cpu::describe(), o.threads));
    if o.gpu > 0.0 && vargfell_core::gpu::enable(o.gpu) {
        log(&format!("GPU on: {} takes {:.0}% of each verify matmul", vargfell_core::gpu::describe(), o.gpu * 100.0));
    } else {
        log(&format!("GPU off ({})", vargfell_core::gpu::describe()));
    }
    let mut budget = o.budget;
    let drafter = match &o.drafter {
        Some(d) if o.draft > 0 => {
            log("loading DFlash-2 drafter");
            let t = std::time::Instant::now();
            match vargfell_core::draft::Drafter::load(d, vargfell_core::q4::MAX_T) {
                Ok(dr) => {
                    let b = dr.resident_bytes() as u64;
                    log(&format!("drafter ready: {:.2} GB in {:.1}s", b as f64 / 1e9, t.elapsed().as_secs_f64()));
                    budget = budget.saturating_sub(b);
                    Some(dr)
                }
                Err(e) => {
                    log(&format!("drafter unavailable ({e}); using n-gram drafting"));
                    None
                }
            }
        }
        _ => None,
    };
    let store = Store::open(&o.model, budget, o.ring, |m| log(m))?;
    let model = Model::new(store, o.threads);
    let mut e = Engine::new(model, tok, o.ctx);
    e.draft_max = o.draft;
    e.session_dir = o.sessions.clone();
    if let Some(d) = drafter {
        e.attach_drafter(d);
    }
    Ok(e)
}

/// Load whichever model family the .vgf holds (vgf/2 header = Qwen4).
pub fn load_any(o: &Opts, log: &mut dyn FnMut(&str)) -> Result<vargfell_core::engine_any::AnyEngine, String> {
    use vargfell_core::engine_any::AnyEngine;
    if !vargfell_core::qwen4::store::is_vargfell2(&o.model) {
        return load_engine(o, log).map(AnyEngine::Glimmer);
    }
    use vargfell_core::qwen4::{engine::Q4Engine, model::Model as Q4Model, store::Store as Q4Store, tokenizer::Qwen4Tokenizer};
    let dir = o.model.parent().unwrap_or(Path::new("."));
    let tok = Qwen4Tokenizer::from_dir(dir)?;
    log("Qwen4 tokenizer ready");
    log(&format!("cpu: {}, {} compute threads", vargfell_core::cpu::describe(), o.threads));
    let h = vargfell_core::qwen4::store::read_header(&o.model)?;
    let core = h.regions.get("core").map(|r| r.1).unwrap_or(0);
    // RAM for weights = resident core + expert cache (KV and states come on top)
    let experts = o.budget.saturating_sub(core).max(512 << 20) as usize;
    log(&format!("core {:.2} GB resident, expert cache {:.2} GB", core as f64 / 1e9, experts as f64 / 1e9));
    let store = Q4Store::open(&o.model, experts, |m| log(m))?;
    let model = Q4Model::new(store, o.threads);
    let mut e = Q4Engine::new(model, tok, o.ctx);
    // the MTP head is trained for one step; chained steps are cheap proposals
    e.draft_max = o.draft.min(std::env::var("VARGFELL_MTP_DRAFTS").ok().and_then(|x| x.parse().ok()).unwrap_or(2));
    e.session_dir = o.sessions.clone();
    log(&format!("Qwen4-35B-A3B ready (MTP drafts per step: {})", e.draft_max));
    Ok(AnyEngine::Qwen4(Box::new(e)))
}

fn today() -> String {
    // civil date from unix time (UTC)
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    let z = secs / 86400 + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{:04}-{:02}-{:02}", if m <= 2 { y + 1 } else { y }, m, d)
}

pub fn chat_options(effort: &str) -> ChatOptions {
    let off = matches!(effort, "off" | "none" | "no");
    ChatOptions {
        reasoning_effort: if off { "low".into() } else { effort.into() },
        think: !off,
        current_date: Some(today()),
        ..Default::default()
    }
}

#[allow(dead_code)]
fn main() {
    run(std::env::args().skip(1).collect());
}

/// Entry point shared by the CLI and the in-app library (jni.rs).
pub fn run(args: Vec<String>) {
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    match cmd {
        "convert" => {
            if rest.len() < 2 {
                eprintln!("{USAGE}");
                std::process::exit(2);
            }
            vargfell_core::format::convert(Path::new(&rest[0]), Path::new(&rest[1]), |m| eprintln!("{m}"))
                .unwrap_or_else(|e| {
                    eprintln!("error: {e}");
                    std::process::exit(1)
                });
            let tk = Path::new(&rest[0]).join("tokenizer.json");
            if tk.exists() {
                let dst = Path::new(&rest[1]).parent().unwrap_or(Path::new(".")).join("tokenizer.json");
                if dst != tk {
                    std::fs::copy(&tk, &dst).ok();
                }
            }
        }
        "qwen4-convert" => qwen4cli::cmd_convert(rest),
        "qwen4-eval" => qwen4cli::cmd_eval(rest),
        "qwen4-tokcheck" => qwen4cli::cmd_tokcheck(rest),
        "qwen4-gen" => qwen4cli::cmd_gen(rest),
        "qwen4-convert-ple" => qwen4cli::cmd_convert_ple(rest),
        "zpack" => zcli::cmd_zpack(rest),
        "zcat" => zcli::cmd_zcat(rest),
        "zverify" => zcli::cmd_zverify(rest),
        "zbench" => zcli::cmd_zbench(rest),
        "fetchplan" => {
            // vargfell fetchplan <meta dir with config/index/*.header> <out.vgf>
            let lay = vargfell_core::format::fetch_plan(Path::new(&rest[0]), Path::new(&rest[1])).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1)
            });
            for c in &lay.copies {
                println!("{}", serde_json::json!({"file": c.file, "start": c.src_start, "end": c.src_end, "dst": c.dst}));
            }
        }
        "plan" => {
            let o = parse(rest);
            let h = vargfell_core::format::read_header(&o.model).unwrap();
            let p = vargfell_core::store::make_plan(&h, o.budget, o.ring);
            println!("{}", p.describe());
        }
        "chat" => cmd_chat(parse(rest)),
        "bench" => cmd_bench(parse(rest)),
        "kbench" => {
            // synthetic kernel benchmark: one decoder layer's matmuls from RAM
            use vargfell_core::q4::{matmul, QAct, Q4};
            let threads: usize = rest.first().and_then(|x| x.parse().ok()).unwrap_or(2);
            let pool = vargfell_core::pool::Pool::new(threads);
            let shapes = [(4096usize, 6656usize), (256, 6656), (256, 6656), (4096, 6656), (6656, 4096), (19968, 6656), (19968, 6656), (6656, 19968)];
            let bufs: Vec<(Vec<u8>, Vec<u16>)> = shapes.iter().map(|&(n, k)| (vec![0x5au8; n * k / 2], vec![0x2000u16; n * k / 256])).collect();
            let ws: Vec<Q4> = shapes.iter().zip(&bufs).map(|(&(n, k), b)| Q4 { n, k, packed: b.0.as_ptr(), scale: b.1.as_ptr(), offset: b.1.as_ptr() }).collect();
            let bytes: usize = ws.iter().map(|w| w.bytes()).sum();
            for t in [1usize, 4, 9, 16, 64] {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let st = std::time::Instant::now();
                    for w in &ws {
                        let x = vec![0.3f32; t * w.k];
                        let mut a = QAct::new();
                        a.quantize(&x, t, w.k);
                        let mut out = vec![0f32; t * w.n];
                        matmul(&pool, w, &a, &mut out);
                    }
                    best = best.min(st.elapsed().as_secs_f64());
                }
                let macs = (bytes as f64 * 2.0 / 1.03) * t as f64;
                println!("T={t:3}: {:.1} ms/layer  -> x52 = {:.2} s/pass  ({:.1} GB/s weights, {:.0} GMAC/s)", best * 1e3, best * 52.0, bytes as f64 / best / 1e9, macs / best / 1e9);
            }
        }
        "tune" => {
            // vargfell tune <model.vgf> : measure flash/cores/GPU and write vargfell-tune.json
            let model = PathBuf::from(&rest[0]);
            let prev = vargfell_core::diag::Tune::load(&model).unwrap_or_default();
            match vargfell_core::diag::tune(&model, &prev, 0.0, |m| eprintln!("[tune] {m}")) {
                Ok(r) => println!("{}", vargfell_core::diag::text_report(&r.report)),
                Err(e) => eprintln!("tune failed: {e}"),
            }
        }
        "diag" => println!("{}", serde_json::to_string_pretty(&vargfell_core::diag::system()).unwrap()),
        "gputest" => {
            let t: usize = rest.first().and_then(|x| x.parse().ok()).unwrap_or(16);
            let share: f32 = rest.get(1).and_then(|x| x.parse().ok()).unwrap_or(0.3);
            match vargfell_core::diag::gpu_selftest(vargfell_core::cpu::default_threads(), share, t) {
                Ok((e, c, g)) => println!("{}\nmax rel error {e:.3e} | layer cpu {:.1} ms, cpu+gpu({share}) {:.1} ms | gpu launches {}", vargfell_core::gpu::describe(), c * 1e3, g * 1e3, vargfell_core::gpu::LAUNCHES.load(std::sync::atomic::Ordering::Relaxed)),
                Err(e) => println!("GPU {e}"),
            }
        }
        "tokenize" => {
            // vargfell tokenize <tokenizer.json>  (reads lines of JSON strings on stdin)
            let t = Tokenizer::from_file(Path::new(&rest[0])).unwrap();
            for line in std::io::stdin().lock().lines() {
                let s: String = serde_json::from_str(&line.unwrap()).unwrap();
                let ids = t.encode(&s);
                println!("{}", serde_json::to_string(&ids).unwrap());
            }
        }
        "logits" => {
            // vargfell logits <model> --text "..." : raw-text top-10 next-token logits (validation)
            let text = std::env::var("VARGFELL_TEXT").unwrap_or_else(|_| "The capital of France is".into());
            let o = parse(rest);
            let mut e = load_engine(&o, &mut |m| eprintln!("[vargfell] {m}")).unwrap();
            let mut ids = vec![e.model.cfg.bos];
            ids.extend(e.tok.encode(&text));
            println!("ids {:?}", ids);
            let f = e.model.forward(&ids, &mut e.kv, ids.len());
            let v = e.model.cfg.vocab;
            for p in 0..f.n {
                let row = &f.logits[p * v..(p + 1) * v];
                let mut idx: Vec<usize> = (0..v).collect();
                idx.sort_by(|a, b| row[*b].partial_cmp(&row[*a]).unwrap());
                let top: Vec<String> = idx[..5].iter().map(|&i| format!("{}:{:?}={:.3}", i, e.tok.decode(&[i as u32]), row[i])).collect();
                println!("pos {p}: {}", top.join("  "));
            }
        }
        "serve" => {
            let o = parse(rest);
            server::serve(o);
        }
        _ => eprint!("{USAGE}"),
    }
}

fn cmd_chat(o: Opts) {
    let mut e = load_any(&o, &mut |m| eprintln!("[vargfell] {m}")).unwrap_or_else(|err| {
        eprintln!("error: {err}");
        std::process::exit(1)
    });
    let mut history: Vec<Message> = Vec::new();
    let cancel = AtomicBool::new(false);
    let stdin = std::io::stdin();
    loop {
        print!("\n\x1b[1myou ›\x1b[0m ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }
        if line == "/reset" {
            history.clear();
            continue;
        }
        history.push(Message { role: "user".into(), content: line, ..Default::default() });
        let mut reply = String::new();
        let mut thought = String::new();
        let params = GenParams { max_new: 4096, sampler: o.sampler.clone() };
        let st = e.chat(
            &history,
            &chat_options(&o.effort),
            &params,
            &cancel,
            &mut |done, total| eprint!("\r\x1b[2mreading prompt {done}/{total}\x1b[0m"),
            &mut |ev, _| {
                match ev {
                    Event::ChannelStart(c) if c == "self" => print!("\n\x1b[2m"),
                    Event::ChannelStart(_) => print!("\x1b[0m\n"),
                    Event::Text { channel, text } => {
                        print!("{text}");
                        if channel == "user" {
                            reply.push_str(text);
                        } else if channel == "self" {
                            thought.push_str(text);
                        }
                    }
                    Event::End => print!("\x1b[0m"),
                }
                std::io::stdout().flush().ok();
                true
            },
        );
        history.push(Message { role: "assistant".into(), content: reply, reasoning: thought });
        eprintln!(
            "\n\x1b[2m[{} tok, {:.2} tok/s, prefill {} tok in {:.1}s, reused {}, {} passes, draft acc {}/{}]\x1b[0m",
            st.gen_tokens, st.tok_per_sec(), st.prompt_tokens - st.reused_tokens, st.prefill_secs,
            st.reused_tokens, st.passes, st.accepted, st.drafted
        );
    }
}

fn cmd_bench(o: Opts) {
    let mut e = load_any(&o, &mut |m| eprintln!("[vargfell] {m}")).unwrap();
    let cancel = AtomicBool::new(false);
    let msgs = vec![Message { role: "user".into(), content: "Write a haiku about a phone that thinks.".into(), ..Default::default() }];
    let params = GenParams { max_new: 64, sampler: o.sampler.clone() };
    let st = e.chat(&msgs, &chat_options("low"), &params, &cancel, &mut |_, _| {}, &mut |ev, _| {
        if let Event::Text { text, .. } = ev {
            print!("{text}");
            std::io::stdout().flush().ok();
        }
        true
    });
    println!(
        "\nprefill: {} tok in {:.1}s ({:.2} tok/s)\ndecode: {} tok in {:.1}s = {:.3} tok/s over {} passes (draft accepted {}/{})",
        st.prompt_tokens, st.prefill_secs, st.prompt_tokens as f64 / st.prefill_secs,
        st.gen_tokens, st.gen_secs, st.tok_per_sec(), st.passes, st.accepted, st.drafted,
    );
    match &e {
        vargfell_core::engine_any::AnyEngine::Glimmer(g) => {
            let (io_s, io_b) = g.model.store.io_stats();
            println!("streaming: {:.2} GB in {:.1}s busy ({:.2} GB/s)\nKV cache: {:.1} MB", io_b as f64 / 1e9, io_s, if io_s > 0.0 { io_b as f64 / 1e9 / io_s } else { 0.0 }, g.kv.bytes() as f64 / 1e6);
        }
        vargfell_core::engine_any::AnyEngine::Qwen4(q) => {
            println!("{}", q.model.store.cache_stats().2);
            println!("plan: {}", e.plan_json(o.threads));
        }
    }
}

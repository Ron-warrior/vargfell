mod qwen4cli;
mod server;
mod zcli;

use vargfell_core::chat::{ChatOptions, Event, Message};
use vargfell_core::engine::GenParams;
use vargfell_core::mmap::auto_budget;
use vargfell_core::qwen4::engine::Q4Engine;
use vargfell_core::sampler::SamplerCfg;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

const USAGE: &str = "vargfell — on-device inference engine for dsq163's Qwen4-35B-A3B (d16 format)

USAGE:
  vargfell chat    <model.vgf> [options]
  vargfell serve   <model.vgf> [options] [--port 8378] [--host 127.0.0.1]
  vargfell bench   <model.vgf> [options]
  vargfell diag                                (phone memory / clocks / thermal report)
  vargfell npu-check [--skel-dir DIR] [--out FILE] [--big-mem]
                                               (Hexagon NPU phase-0 probe; DIR holds libvargfell_skel.so)
  vargfell qwen4-convert <Qwen4 HF dir> <out.vgf> [--imatrix DIR] [--experts q4a|q6s|q8] [--ple q8] [--ple-file out.ple] [--set PAT=TYPE]
  vargfell qwen4-convert-ple <Qwen4 HF dir> <out.ple> [--ple q8]
      Vargfell d16 recipe: qwen4-convert-ple first, then
      qwen4-convert ... --experts q8 --set _proj=bf16 --set input_mix_weight=bf16 --ple-file <out.ple>
  vargfell qwen4-eval <qwen4.vgf> <tokens.json> [--ref ref_logprobs.f16]   (KL / top-1 vs BF16)
  vargfell zpack|zcat|zverify|zbench ...       (lossless container tools)

OPTIONS:
  --budget-gb <N>       RAM for weights: resident core + expert cache (default: MemAvailable - 1.5 GB)
  --threads <N>         compute threads (default: one per big core)
  --ctx <N>             max context tokens (default 32768)
  --effort <e>          reasoning effort off|low|high|xhigh (default high)
  --draft <N>           max MTP speculative tokens per step (default 2, 0 = off)
  --sessions <dir>      where parked chats' caches go (default: <model dir>/sessions)
  --temp/--top-k/--top-p  sampling (defaults 1.0 / 64 / 0.95)

ENV:
  VARGFELL_ACT_X2=0     turn off residual int8 (x2) activations (default on)
  VARGFELL_MTP_DRAFTS   cap on MTP drafts per step (default 2)
";

pub struct Opts {
    pub model: PathBuf,
    pub budget: u64,
    pub threads: usize,
    pub ctx: usize,
    pub effort: String,
    pub draft: usize,
    pub sampler: SamplerCfg,
    pub port: u16,
    pub host: String,
    pub sessions: Option<PathBuf>,
}

fn parse(args: &[String]) -> Opts {
    let model = PathBuf::from(args.first().expect("model path"));
    let mut o = Opts {
        model,
        budget: auto_budget(3 << 29),
        threads: vargfell_core::cpu::default_threads(),
        ctx: 32768,
        effort: "high".into(),
        draft: 2,
        sampler: SamplerCfg::default(),
        port: 8378,
        host: "127.0.0.1".into(),
        sessions: None,
    };
    o.sessions = Some(o.model.parent().unwrap_or(Path::new(".")).join("sessions"));
    let mut i = 1;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--budget-gb" => o.budget = (v.parse::<f64>().unwrap() * 1e9) as u64,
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
            "--sessions" => o.sessions = Some(v.into()),
            x => {
                eprintln!("unknown option {x}\n{USAGE}");
                std::process::exit(2);
            }
        }
        i += 2;
    }
    o
}

/// Load the Qwen4-35B-A3B model (a vgf/2 file) with its tokenizer from the same directory.
pub fn load_engine(o: &Opts, log: &mut dyn FnMut(&str)) -> Result<Q4Engine, String> {
    use vargfell_core::qwen4::{model::Model, store::Store, tokenizer::Qwen4Tokenizer};
    if !vargfell_core::qwen4::store::is_vargfell2(&o.model) {
        return Err(format!("{} is not a Qwen4 (vgf/2) model file", o.model.display()));
    }
    let dir = o.model.parent().unwrap_or(Path::new("."));
    let tok = Qwen4Tokenizer::from_dir(dir)?;
    log("Qwen4 tokenizer ready");
    log(&format!("cpu: {}, {} compute threads", vargfell_core::cpu::describe(), o.threads));
    let h = vargfell_core::qwen4::store::read_header(&o.model)?;
    let core = h.regions.get("core").map(|r| r.1).unwrap_or(0);
    // RAM for weights = resident core + expert cache (KV and states come on top)
    let experts = o.budget.saturating_sub(core).max(512 << 20) as usize;
    log(&format!("core {:.2} GB resident, expert cache {:.2} GB", core as f64 / 1e9, experts as f64 / 1e9));
    let store = Store::open(&o.model, experts, |m| log(m))?;
    let model = Model::new(store, o.threads);
    let mut e = Q4Engine::new(model, tok, o.ctx);
    // the MTP head is trained for one step; chained steps are cheap proposals
    e.draft_max = o.draft.min(std::env::var("VARGFELL_MTP_DRAFTS").ok().and_then(|x| x.parse().ok()).unwrap_or(2));
    e.session_dir = o.sessions.clone();
    log(&format!("Qwen4-35B-A3B ready (MTP drafts per step: {})", e.draft_max));
    Ok(e)
}

pub fn chat_options(effort: &str) -> ChatOptions {
    let off = matches!(effort, "off" | "none" | "no");
    ChatOptions {
        reasoning_effort: if off { "low".into() } else { effort.into() },
        think: !off,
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
        "qwen4-convert" => qwen4cli::cmd_convert(rest),
        "qwen4-eval" => qwen4cli::cmd_eval(rest),
        "qwen4-tokcheck" => qwen4cli::cmd_tokcheck(rest),
        "qwen4-gen" => qwen4cli::cmd_gen(rest),
        "qwen4-convert-ple" => qwen4cli::cmd_convert_ple(rest),
        "zpack" => zcli::cmd_zpack(rest),
        "zcat" => zcli::cmd_zcat(rest),
        "zverify" => zcli::cmd_zverify(rest),
        "zbench" => zcli::cmd_zbench(rest),
        "chat" => cmd_chat(parse(rest)),
        "bench" => cmd_bench(parse(rest)),
        "diag" => println!("{}", serde_json::to_string_pretty(&vargfell_core::diag::system()).unwrap()),
        "npu-check" => cmd_npu_check(rest),
        "serve" => {
            let o = parse(rest);
            server::serve(o);
        }
        _ => eprint!("{USAGE}"),
    }
}

/// Same probes as the app's NPU screen, for adb shell / Termux:
///   ADSP_LIBRARY_PATH is set from --skel-dir (default: the current directory).
fn cmd_npu_check(args: &[String]) {
    let mut o = vargfell_core::npu::CheckOpts { skel_dir: ".".into(), report_path: String::new(), big_mem: false };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--skel-dir" if i + 1 < args.len() => { o.skel_dir = args[i + 1].clone(); i += 1; }
            "--out" if i + 1 < args.len() => { o.report_path = args[i + 1].clone(); i += 1; }
            "--big-mem" => o.big_mem = true,
            x => { eprintln!("npu-check: unknown argument {x}"); return; }
        }
        i += 1;
    }
    if let Ok(p) = std::fs::canonicalize(&o.skel_dir) { o.skel_dir = p.to_string_lossy().into_owned(); }
    print!("{}", vargfell_core::npu::run_check(&o));
}

fn cmd_chat(o: Opts) {
    let mut e = load_engine(&o, &mut |m| eprintln!("[vargfell] {m}")).unwrap_or_else(|err| {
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
    let mut e = load_engine(&o, &mut |m| eprintln!("[vargfell] {m}")).unwrap();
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
    println!("expert cache hits: {}", e.model.store.cache_stats().2);
    println!("plan: {}", e.plan_json(o.threads));
}

//! In-app engine: the Android app loads this library inside its own `:engine`
//! process (instead of spawning an executable). Android only schedules an
//! app's *own* processes on the big cores: a spawned child inherits whatever
//! cpuset it started in, which on HyperOS was 3x A520 + 1x A720.

#![allow(dead_code)]
#[path = "main.rs"]
mod app;

use jni::objects::{JClass, JString};
use jni::JNIEnv;

/// `NativeEngine.run(args: String, log: String)`: args separated by \u0001.
/// Blocks for as long as the engine serves.
#[no_mangle]
pub extern "system" fn Java_dev_vargfell_app_engine_NativeEngine_run(mut env: JNIEnv, _c: JClass, args: JString, log: JString) {
    let args: String = env.get_string(&args).map(|s| s.into()).unwrap_or_default();
    let log: String = env.get_string(&log).map(|s| s.into()).unwrap_or_default();
    if !log.is_empty() {
        use std::os::unix::io::IntoRawFd;
        if let Ok(f) = std::fs::OpenOptions::new().create(true).write(true).truncate(true).open(&log) {
            let fd = f.into_raw_fd();
            unsafe {
                libc::dup2(fd, 2);
                libc::dup2(fd, 1);
            }
        }
    }
    let argv: Vec<String> = args.split('\u{1}').filter(|s| !s.is_empty()).map(String::from).collect();
    let r = std::panic::catch_unwind(|| app::run(argv));
    if r.is_err() {
        eprintln!("[vargfell] engine panicked");
    }
}

/// `NpuNative.runCheck(skelDir, reportPath, flags)`: the NPU check, report v2 (vargfell_core::npu).
/// Called in the app's separate `:npu` process, so a DSP or driver fault can never take the app down.
/// flags bit 0 = run the 1.5 GB / 2 GB / 3 GB / 3.75 GB shared-buffer tests. Returns the plain-text report.
#[no_mangle]
pub extern "system" fn Java_dev_vargfell_app_npu_NpuNative_runCheck(
    mut env: JNIEnv,
    _c: JClass,
    skel_dir: JString,
    report: JString,
    flags: jni::sys::jint,
) -> jni::sys::jstring {
    let skel_dir: String = env.get_string(&skel_dir).map(|s| s.into()).unwrap_or_default();
    let report_path: String = env.get_string(&report).map(|s| s.into()).unwrap_or_default();
    let opts = vargfell_core::npu::CheckOpts { skel_dir, report_path, big_mem: flags & 1 != 0 };
    let txt = std::panic::catch_unwind(|| vargfell_core::npu::run_check(&opts))
        .unwrap_or_else(|_| "Vargfell NPU check: internal error (panic)\nEND\n".into());
    env.new_string(txt).map(|s| s.into_raw()).unwrap_or(std::ptr::null_mut())
}

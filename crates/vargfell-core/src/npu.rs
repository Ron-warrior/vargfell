//! Hexagon cDSP ("NPU") host side over FastRPC: the foundation of Vargfell's NPU backend, and the
//! phase-0 "NPU check" that the app's NPU screen and `vargfell npu-check` run (docs/NPU.md).
//!
//! * [`Fastrpc`]: `dlopen("libcdsprpc.so")` (the phone's own vendor library; the APK declares it with
//!   `<uses-native-library android:name="libcdsprpc.so" android:required="false"/>`) and every entry point
//!   we use, each optional so a missing one is reported, never a crash.
//! * [`Session`]: an *unsigned* protection domain on the compute DSP
//!   (`remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE)` then `remote_handle64_open` on our skel URI),
//!   closed on drop.
//! * [`RpcBuf`]: rpcmem / dma-buf shared memory (zero-copy for FastRPC arguments; `fastrpc_mmap` + DSP
//!   `HAP_mmap2` for persistent mappings), freed on drop.
//! * [`run_check`]: the phase-0 probe list, written line by line to a report file (so a report survives the
//!   process being killed half way) and returned as plain text.
//!
//! The DSP side is `npu/skel.c` + `npu/vgf_npu.h` (built with upstream clang for Hexagon v73, no SDK).
//! Constants below mirror `npu/vgf_npu.h`: keep them in sync. No external crates, so this file also
//! compiles standalone (`rustc --test`).

#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt::Write as _;
use std::io::Write as _;
use std::time::Instant;

// ---- protocol (npu/vgf_npu.h) -------------------------------------------------------------------
pub const SKEL_FILE: &str = "libvargfell_skel.so";
pub const SKEL_URI: &str = "file:///libvargfell_skel.so?vargfell_skel_handle_invoke&_modver=1.0&_dom=cdsp";
pub const VGF_NPU_MAGIC: u32 = 0x5647_464e;
pub const VGF_NPU_PROTO: u32 = 1;
pub const M_PING: u32 = 2;
pub const M_INFO: u32 = 3;
pub const M_POWER: u32 = 4;
pub const M_BW: u32 = 5;
pub const M_MAP: u32 = 6;
pub const M_X2DOT: u32 = 7;
pub const M_INT8: u32 = 8;
pub const M_FP16: u32 = 9;
pub const VGF_E_ARGS: u32 = 0xE000_0001;
pub const VGF_E_ALIGN: u32 = 0xE000_0002;
pub const VGF_E_NOSYM: u32 = 0xE000_0003;
pub const VGF_E_MMAP: u32 = 0xE000_0004;
pub const VGF_E_MODE: u32 = 0xE000_0005;
/// Golden values of the fixed x2dot test vector (64 rows x 2048, NpuRng seed 12345); the same numbers
/// are checked by npu/test_kernels.c under qemu-hexagon.
pub const X2_GOLDEN_GCHK: u32 = 0x6b26_4d37;
pub const X2_GOLDEN_F32CHK: u32 = 0x14ae_b850;
pub const X2_ROWS: usize = 64;
pub const X2_K: usize = 2048;

// ---- FastRPC ABI (quic/fastrpc inc/remote.h, BSD-3) ---------------------------------------------
pub const CDSP_DOMAIN_ID: c_int = 3;
const DSPRPC_CONTROL_UNSIGNED_MODULE: u32 = 2; // enum session_control_req_id
const DSPRPC_GET_DSP_INFO: u32 = 2; // enum handle_control_req_id
const FASTRPC_MAP_FD_DELAYED: c_int = 3; // enum fastrpc_map_flags: DSP maps it with HAP_mmap2
const RPCMEM_HEAP_ID_SYSTEM: c_int = 25;
const RPCMEM_DEFAULT_FLAGS: u32 = 1;
const DMA_BUF_IOCTL_SYNC: u64 = 0x4008_6200; // _IOW('b', 0, struct dma_buf_sync)
const DMA_BUF_SYNC_RW: u64 = 3;
const DMA_BUF_SYNC_END: u64 = 4;
pub const DSP_ATTRS: [(&str, u32); 11] = [
    ("DOMAIN_SUPPORT", 0),
    ("UNSIGNED_PD_SUPPORT", 1),
    ("HVX_SUPPORT_64B", 2),
    ("HVX_SUPPORT_128B", 3),
    ("VTCM_PAGE", 4),
    ("VTCM_COUNT", 5),
    ("ARCH_VER", 6),
    ("HMX_SUPPORT_DEPTH", 7),
    ("HMX_SUPPORT_SPATIAL", 8),
    ("ASYNC_FASTRPC_SUPPORT", 9),
    ("STATUS_NOTIFICATION_SUPPORT", 10),
];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RemoteBuf {
    pub pv: *mut c_void,
    pub len: usize,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub union RemoteArg {
    pub buf: RemoteBuf,
    pub h64: u64,
}
#[repr(C)]
struct UnsignedModule {
    domain: c_int,
    enable: c_int,
}
#[repr(C)]
struct DspCapability {
    domain: u32,
    attribute_id: u32,
    capability: u32,
}

pub const fn scalars(method: u32, n_in: u32, n_out: u32) -> u32 {
    ((method & 0x1f) << 24) | ((n_in & 0xff) << 16) | ((n_out & 0xff) << 8)
}

extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(h: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
    fn ioctl(fd: c_int, req: u64, ...) -> c_int;
}
#[cfg(target_os = "android")]
extern "C" {
    fn __system_property_get(name: *const c_char, value: *mut c_char) -> c_int;
}
const RTLD_NOW: c_int = 2;

type FnCtl = unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int;
type FnOpen = unsafe extern "C" fn(*const c_char, *mut u64) -> c_int;
type FnInvoke = unsafe extern "C" fn(u64, u32, *mut RemoteArg) -> c_int;
type FnClose = unsafe extern "C" fn(u64) -> c_int;
type FnVoid = unsafe extern "C" fn();
type FnAlloc = unsafe extern "C" fn(c_int, u32, c_int) -> *mut c_void;
type FnAlloc2 = unsafe extern "C" fn(c_int, u32, usize) -> *mut c_void;
type FnFree = unsafe extern "C" fn(*mut c_void);
type FnToFd = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnMmap = unsafe extern "C" fn(c_int, c_int, *mut c_void, c_int, usize, c_int) -> c_int;
type FnMunmap = unsafe extern "C" fn(c_int, c_int, *mut c_void, usize) -> c_int;

/// The phone's FastRPC client library and the entry points Vargfell uses.
pub struct Fastrpc {
    pub path: String,
    session_control: Option<FnCtl>,
    handle_control: Option<FnCtl>,
    h64_open: Option<FnOpen>,
    h64_invoke: Option<FnInvoke>,
    h64_close: Option<FnClose>,
    rpcmem_init: Option<FnVoid>,
    rpcmem_alloc: Option<FnAlloc>,
    rpcmem_alloc2: Option<FnAlloc2>,
    rpcmem_free: Option<FnFree>,
    rpcmem_to_fd: Option<FnToFd>,
    fastrpc_mmap: Option<FnMmap>,
    fastrpc_munmap: Option<FnMunmap>,
}

unsafe fn sym<T>(lib: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let p = dlsym(lib, c.as_ptr());
    if p.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }
}

fn last_dlerror() -> String {
    unsafe {
        let e = dlerror();
        if e.is_null() {
            "unknown".into()
        } else {
            CStr::from_ptr(e).to_string_lossy().into_owned()
        }
    }
}

impl Fastrpc {
    /// Load libcdsprpc.so (the app's linker namespace first, then the vendor path used from adb shell).
    pub fn load() -> Result<Fastrpc, String> {
        let mut errs = Vec::new();
        for path in ["libcdsprpc.so", "/vendor/lib64/libcdsprpc.so", "libcdsprpc.so.1"] {
            let c = CString::new(path).unwrap();
            let lib = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
            if lib.is_null() {
                errs.push(format!("{path}: {}", last_dlerror()));
                continue;
            }
            let f = unsafe {
                Fastrpc {
                    path: path.into(),
                    session_control: sym(lib, "remote_session_control"),
                    handle_control: sym(lib, "remote_handle_control"),
                    h64_open: sym(lib, "remote_handle64_open"),
                    h64_invoke: sym(lib, "remote_handle64_invoke"),
                    h64_close: sym(lib, "remote_handle64_close"),
                    rpcmem_init: sym(lib, "rpcmem_init"),
                    rpcmem_alloc: sym(lib, "rpcmem_alloc"),
                    rpcmem_alloc2: sym(lib, "rpcmem_alloc2"),
                    rpcmem_free: sym(lib, "rpcmem_free"),
                    rpcmem_to_fd: sym(lib, "rpcmem_to_fd"),
                    fastrpc_mmap: sym(lib, "fastrpc_mmap"),
                    fastrpc_munmap: sym(lib, "fastrpc_munmap"),
                }
            };
            if let Some(init) = f.rpcmem_init {
                unsafe { init() }; // legacy libs need it; newer ones treat it as a no-op
            }
            return Ok(f);
        }
        Err(errs.join("; "))
    }

    /// Which entry points this firmware's library exports.
    pub fn symbols(&self) -> String {
        let s = [
            ("remote_session_control", self.session_control.is_some()),
            ("remote_handle_control", self.handle_control.is_some()),
            ("remote_handle64_open", self.h64_open.is_some()),
            ("remote_handle64_invoke", self.h64_invoke.is_some()),
            ("rpcmem_alloc", self.rpcmem_alloc.is_some()),
            ("rpcmem_alloc2", self.rpcmem_alloc2.is_some()),
            ("rpcmem_to_fd", self.rpcmem_to_fd.is_some()),
            ("fastrpc_mmap", self.fastrpc_mmap.is_some()),
            ("fastrpc_munmap", self.fastrpc_munmap.is_some()),
        ];
        s.iter().map(|(n, ok)| format!("{n}{}", if *ok { "" } else { "(missing)" })).collect::<Vec<_>>().join(" ")
    }

    /// DSPRPC_GET_DSP_INFO for one attribute of the compute DSP: (rc, value).
    pub fn dsp_info(&self, attr: u32) -> (i32, u32) {
        let Some(ctl) = self.handle_control else { return (-1, 0) };
        let mut cap = DspCapability { domain: CDSP_DOMAIN_ID as u32, attribute_id: attr, capability: 0 };
        let rc = unsafe { ctl(DSPRPC_GET_DSP_INFO, &mut cap as *mut _ as *mut c_void, std::mem::size_of::<DspCapability>() as u32) };
        (rc, cap.capability)
    }

    /// Allow unsigned modules on the compute DSP (must precede the handle open).
    pub fn enable_unsigned(&self) -> i32 {
        let Some(ctl) = self.session_control else { return -1 };
        let mut m = UnsignedModule { domain: CDSP_DOMAIN_ID, enable: 1 };
        unsafe { ctl(DSPRPC_CONTROL_UNSIGNED_MODULE, &mut m as *mut _ as *mut c_void, std::mem::size_of::<UnsignedModule>() as u32) }
    }

    pub fn has_rpcmem(&self) -> bool {
        (self.rpcmem_alloc.is_some() || self.rpcmem_alloc2.is_some()) && self.rpcmem_free.is_some() && self.rpcmem_to_fd.is_some()
    }
}

/// Points the DSP loader at the directory holding libvargfell_skel.so (call before opening a session).
pub fn set_skel_dir(dir: &str) {
    let v = format!("{dir};/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/vendor/dsp");
    std::env::set_var("ADSP_LIBRARY_PATH", &v);
    std::env::set_var("DSP_LIBRARY_PATH", &v);
}

/// An open handle on our skel in an unsigned PD on the compute DSP.
pub struct Session<'a> {
    fr: &'a Fastrpc,
    pub handle: u64,
}

impl<'a> Session<'a> {
    /// Opens the skel; Err((step, rc)) names the failing call.
    pub fn open(fr: &'a Fastrpc) -> Result<Session<'a>, (&'static str, i32)> {
        let rc = fr.enable_unsigned();
        if rc != 0 {
            return Err(("remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE)", rc));
        }
        let Some(open) = fr.h64_open else { return Err(("remote_handle64_open missing", -1)) };
        if fr.h64_invoke.is_none() {
            return Err(("remote_handle64_invoke missing", -1));
        }
        let uri = CString::new(SKEL_URI).unwrap();
        let mut h = 0u64;
        let rc = unsafe { open(uri.as_ptr(), &mut h) };
        if rc != 0 {
            return Err(("remote_handle64_open(skel URI)", rc));
        }
        Ok(Session { fr, handle: h })
    }

    /// Raw invoke: `args` = inputs then outputs, as (pointer, length).
    pub fn invoke(&self, method: u32, n_in: u32, n_out: u32, args: &mut [RemoteArg]) -> i32 {
        debug_assert_eq!(args.len(), (n_in + n_out) as usize);
        let f = self.fr.h64_invoke.unwrap();
        let p = if args.is_empty() { std::ptr::null_mut() } else { args.as_mut_ptr() };
        unsafe { f(self.handle, scalars(method, n_in, n_out), p) }
    }
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        if let Some(c) = self.fr.h64_close {
            unsafe { c(self.handle) };
        }
    }
}

pub fn arg<T>(p: *const T, bytes: usize) -> RemoteArg {
    RemoteArg { buf: RemoteBuf { pv: p as *mut c_void, len: bytes } }
}

/// rpcmem (dma-buf) shared memory: page-aligned, zero-copy when passed as a FastRPC argument.
pub struct RpcBuf<'a> {
    fr: &'a Fastrpc,
    pub ptr: *mut u8,
    pub len: usize,
    pub fd: i32,
    mapped: bool,
}

impl<'a> RpcBuf<'a> {
    pub fn new(fr: &'a Fastrpc, len: usize) -> Result<RpcBuf<'a>, String> {
        if !fr.has_rpcmem() {
            return Err("rpcmem API missing".into());
        }
        let p = unsafe {
            if let Some(a2) = fr.rpcmem_alloc2 {
                a2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, len)
            } else if len <= i32::MAX as usize {
                (fr.rpcmem_alloc.unwrap())(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, len as c_int)
            } else {
                return Err("rpcmem_alloc2 missing (needed above 2 GB)".into());
            }
        };
        if p.is_null() {
            return Err("rpcmem_alloc returned NULL".into());
        }
        let fd = unsafe { (fr.rpcmem_to_fd.unwrap())(p) };
        Ok(RpcBuf { fr, ptr: p as *mut u8, len, fd, mapped: false })
    }
    pub fn bytes(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    pub fn arg(&self) -> RemoteArg {
        arg(self.ptr, self.len)
    }
    pub fn arg_len(&self, n: usize) -> RemoteArg {
        arg(self.ptr, n.min(self.len))
    }
    /// Flush CPU caches after host writes, before the DSP reads through its own (HAP_mmap2) mapping.
    pub fn sync_for_dsp(&self) -> i32 {
        if self.fd < 0 {
            return -1;
        }
        let flags: u64 = DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW;
        unsafe { ioctl(self.fd, DMA_BUF_IOCTL_SYNC, &flags as *const u64) }
    }
    /// Persistent mapping in the cDSP session, retrieved on the DSP with HAP_mmap2(fd).
    pub fn map_delayed(&mut self) -> i32 {
        let Some(m) = self.fr.fastrpc_mmap else { return -1 };
        let rc = unsafe { m(CDSP_DOMAIN_ID, self.fd, self.ptr as *mut c_void, 0, self.len, FASTRPC_MAP_FD_DELAYED) };
        self.mapped = rc == 0;
        rc
    }
    pub fn unmap(&mut self) -> i32 {
        if !self.mapped {
            return 0;
        }
        self.mapped = false;
        match self.fr.fastrpc_munmap {
            Some(u) => unsafe { u(CDSP_DOMAIN_ID, self.fd, self.ptr as *mut c_void, self.len) },
            None => -1,
        }
    }
}

impl Drop for RpcBuf<'_> {
    fn drop(&mut self) {
        self.unmap();
        if let Some(f) = self.fr.rpcmem_free {
            unsafe { f(self.ptr as *mut c_void) };
        }
    }
}

// ---- test data + CPU references (mirror npu/test_kernels.c) --------------------------------------

/// The LCG shared with npu/test_kernels.c.
pub struct NpuRng(pub u32);
impl NpuRng {
    pub fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
    pub fn i8(&mut self) -> i8 {
        let v = ((self.next() >> 24) & 0xff) as i32 - 128;
        if v == -128 {
            -127
        } else {
            v as i8
        }
    }
    pub fn scale(&mut self) -> f32 {
        ((self.next() >> 8) & 0xffff) as f32 / 65536.0 * 0.01 + 1e-4
    }
    pub fn half(&mut self) -> u16 {
        f32_to_f16(((self.next() >> 8) & 0xffff) as f32 / 65536.0 * 4.0 - 2.0)
    }
}

pub struct X2Data {
    pub w: Vec<i8>,
    pub q1: Vec<i8>,
    pub q2: Vec<i8>,
    pub wd: Vec<f32>,
    pub xd: Vec<f32>,
}

pub fn x2_test_data() -> X2Data {
    let (rows, k, ng) = (X2_ROWS, X2_K, X2_K / 32);
    let mut r = NpuRng(12345);
    let mut w = vec![0i8; rows * k];
    let mut wd = vec![0f32; rows * ng];
    for row in 0..rows {
        for i in 0..k {
            w[row * k + i] = r.i8();
        }
        for g in 0..ng {
            wd[row * ng + g] = r.scale();
        }
    }
    let q1 = (0..k).map(|_| r.i8()).collect();
    let q2 = (0..k).map(|_| r.i8()).collect();
    let xd = (0..ng).map(|_| r.scale()).collect();
    X2Data { w, q1, q2, wd, xd }
}

/// CPU reference of the DSP x2dot kernel (same f32 order). Returns (rows, group checksum, f32 checksum).
pub fn x2_reference(d: &X2Data, rows: usize, k: usize) -> (Vec<f32>, u32, u32) {
    let ng = k / 32;
    let mut out = vec![0f32; rows];
    let (mut chk, mut fchk) = (0u32, 0u32);
    for r in 0..rows {
        let w = &d.w[r * k..(r + 1) * k];
        let mut acc = 0f32;
        for g in 0..ng {
            let (mut d1, mut d2) = (0i32, 0i32);
            for j in 0..32 {
                let wv = w[g * 32 + j] as i32;
                d1 += wv * d.q1[g * 32 + j] as i32;
                d2 += wv * d.q2[g * 32 + j] as i32;
            }
            chk = chk.wrapping_mul(31).wrapping_add(d1 as u32).wrapping_add(7u32.wrapping_mul(d2 as u32));
            acc += d.wd[r * ng + g] * d.xd[g] * ((254 * d1 + d2) as f32);
        }
        out[r] = acc;
        fchk = fchk.wrapping_mul(31).wrapping_add(acc.to_bits());
    }
    (out, chk, fchk)
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h & 0x8000) as u32) << 16;
    let mut e = ((h >> 10) & 0x1f) as u32;
    let mut m = (h & 0x3ff) as u32;
    let u = if e == 0 {
        if m == 0 {
            s
        } else {
            e = 113;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            s | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(u)
}

pub fn f32_to_f16(f: f32) -> u16 {
    let u = f.to_bits();
    let s = (u >> 16) & 0x8000;
    let e = ((u >> 23) & 0xff) as i32 - 127 + 15;
    let m = u & 0x7f_ffff;
    if e <= 0 {
        return s as u16;
    }
    if e >= 31 {
        return (s | 0x7c00) as u16;
    }
    let mut h = s | ((e as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    h as u16
}

// ---- the phase-0 check -------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct CheckOpts {
    /// Directory holding libvargfell_skel.so (the app copies it out of its assets).
    pub skel_dir: String,
    /// Report file, rewritten line by line while the check runs ("" = none).
    pub report_path: String,
    /// Run the 2 GB / 3 GB / 3.75 GB shared-memory tests (they need that much free RAM).
    pub big_mem: bool,
}

struct Report {
    text: String,
    file: Option<std::fs::File>,
    pass: u32,
    fail: u32,
    skip: u32,
}

impl Report {
    fn line(&mut self, s: &str) {
        self.text.push_str(s);
        self.text.push('\n');
        if let Some(f) = self.file.as_mut() {
            let _ = f.write_all(s.as_bytes());
            let _ = f.write_all(b"\n");
            let _ = f.sync_data();
        }
    }
    fn result(&mut self, name: &str, verdict: Verdict, detail: &str) {
        let tag = match verdict {
            Verdict::Pass => {
                self.pass += 1;
                "PASS"
            }
            Verdict::Fail => {
                self.fail += 1;
                "FAIL"
            }
            Verdict::Skip => {
                self.skip += 1;
                "SKIP"
            }
            Verdict::Info => "INFO",
        };
        self.line(&format!("{tag} {name}: {detail}"));
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Verdict {
    Pass,
    Fail,
    Skip,
    Info,
}
use Verdict::*;

fn pf(ok: bool) -> Verdict {
    if ok {
        Pass
    } else {
        Fail
    }
}

/// Best-effort meaning of a FastRPC / DSP error code (always printed in hex next to it).
pub fn rc_name(rc: i32) -> String {
    let u = rc as u32;
    let base = if u & 0xffff_ff00 == 0x8000_0400 { u & 0xff } else if u < 0x100 { u } else { return format!("0x{u:08x}") };
    let n = match base {
        0x00 => "ok",
        0x01 => "AEE_EFAILED",
        0x02 => "AEE_ENOMEMORY",
        0x06 => "AEE_EUNABLETOLOAD (DSP could not load the library)",
        0x0e => "AEE_EBADPARM",
        0x14 => "AEE_EUNSUPPORTED (unsigned PD / request not allowed)",
        0x15 => "AEE_EPRIVLEVEL",
        0x16 => "AEE_ERESOURCENOTFOUND",
        0x27 => "AEE_ENOSUCHMOD",
        _ => "",
    };
    let dsp = if u & 0xffff_ff00 == 0x8000_0400 { "DSP-side " } else { "" };
    if n.is_empty() {
        format!("0x{u:08x}")
    } else {
        format!("0x{u:08x} = {dsp}{n}")
    }
}

fn status_name(s: u32) -> String {
    match s {
        0 => "ok".into(),
        VGF_E_ARGS => format!("0x{s:08x} bad arguments"),
        VGF_E_ALIGN => format!("0x{s:08x} misaligned buffer"),
        VGF_E_NOSYM => format!("0x{s:08x} DSP runtime symbol missing"),
        VGF_E_MMAP => format!("0x{s:08x} HAP_mmap2 failed"),
        VGF_E_MODE => format!("0x{s:08x} bad mode"),
        _ => format!("0x{s:08x}"),
    }
}

fn prop(name: &str) -> String {
    #[cfg(target_os = "android")]
    {
        let c = CString::new(name).unwrap();
        let mut buf = [0 as c_char; 96];
        let n = unsafe { __system_property_get(c.as_ptr(), buf.as_mut_ptr()) };
        if n > 0 {
            return unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned();
        }
        String::new()
    }
    #[cfg(not(target_os = "android"))]
    {
        let _ = name;
        String::new()
    }
}

fn mem_available() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
        })
        .map(|kb| kb * 1024)
        .unwrap_or(0)
}

const GB: f64 = 1e9;
const MB: usize = 1 << 20;

/// Runs the phase-0 NPU probes and returns the plain-text report (also written to `opts.report_path`).
/// Never panics on a device without FastRPC: every failing step is reported with its error code.
pub fn run_check(opts: &CheckOpts) -> String {
    let file = if opts.report_path.is_empty() { None } else { std::fs::File::create(&opts.report_path).ok() };
    let mut r = Report { text: String::new(), file, pass: 0, fail: 0, skip: 0 };
    let t_start = Instant::now();
    r.line("Vargfell NPU check (phase 0, report v1)");
    let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    r.line(&format!(
        "device: {} {} ({}) | soc {} {} | Android {} (SDK {}) | build {}",
        prop("ro.product.manufacturer"),
        prop("ro.product.model"),
        prop("ro.product.device"),
        prop("ro.soc.manufacturer"),
        prop("ro.soc.model"),
        prop("ro.build.version.release"),
        prop("ro.build.version.sdk"),
        prop("ro.build.fingerprint")
    ));
    r.line(&format!("time: unix {unix} | MemAvailable {:.2} GB | vargfell {}", mem_available() as f64 / GB, env!("CARGO_PKG_VERSION")));
    let skel = format!("{}/{}", opts.skel_dir, SKEL_FILE);
    match std::fs::metadata(&skel) {
        Ok(m) => r.result("skel file", Pass, &format!("{skel} ({} bytes)", m.len())),
        Err(e) => r.result("skel file", Fail, &format!("{skel}: {e} (the APK was built without the DSP library?)")),
    }
    set_skel_dir(&opts.skel_dir);

    // 1. FastRPC library
    let fr = match Fastrpc::load() {
        Ok(f) => {
            r.result("load libcdsprpc.so", Pass, &format!("{} | {}", f.path, f.symbols()));
            f
        }
        Err(e) => {
            r.result("load libcdsprpc.so", Fail, &e);
            return finish(r, t_start);
        }
    };

    // 2. capabilities from the kernel/DSP (no session needed)
    let mut caps = String::new();
    for (name, id) in DSP_ATTRS {
        let (rc, v) = fr.dsp_info(id);
        if rc == 0 {
            let _ = write!(caps, "{name}={v}{} ", if id == 6 { format!("(0x{v:x})") } else { String::new() });
        } else {
            let _ = write!(caps, "{name}=rc:0x{:08x} ", rc as u32);
        }
    }
    let (_, vpage) = fr.dsp_info(4);
    let (_, vcount) = fr.dsp_info(5);
    r.result("DSP capabilities (DSPRPC_GET_DSP_INFO)", Info, caps.trim_end());
    if vpage > 0 {
        r.result("VTCM (capability API)", Info, &format!("{} KB page x {vcount} = {:.2} MB", vpage / 1024, vpage as f64 * vcount.max(1) as f64 / MB as f64));
    }
    let (rc_hmx, hmx) = fr.dsp_info(7);
    r.result(
        "HMX (tensor unit)",
        Info,
        &format!("depth {} (rc 0x{:08x}); HMX kernels need the Hexagon SDK toolchain: phase 3, not tested here", hmx, rc_hmx as u32),
    );

    // 3+4. unsigned PD + our skel
    let s = match Session::open(&fr) {
        Ok(s) => {
            r.result("open unsigned PD session on cDSP", Pass, &format!("handle 0x{:x}", s.handle));
            s
        }
        Err((step, rc)) => {
            r.result("open unsigned PD session on cDSP", Fail, &format!("{step} -> {}", rc_name(rc)));
            return finish(r, t_start);
        }
    };

    // 5. DSP-side info
    let mut info = [0u32; 32];
    let rc = s.invoke(M_INFO, 0, 1, &mut [arg(info.as_mut_ptr() as *const u32, 128)]);
    if rc != 0 || info[0] != VGF_NPU_MAGIC {
        r.result("skel info", Fail, &format!("rc {} magic 0x{:08x}", rc_name(rc), info[0]));
        return finish(r, t_start);
    }
    r.result(
        "skel info",
        pf(info[5] == 1),
        &format!(
            "proto {} arch v{} | DSP symbols 0x{:02x} | qurt_hvx_lock {} | HVX self-test {}",
            info[1],
            info[2],
            info[3],
            if info[4] == 0xffff_ffff { "missing".into() } else { format!("rc 0x{:08x}", info[4]) },
            if info[5] == 1 { "ok" } else { "WRONG" }
        ),
    );
    let vq = if info[6] == VGF_E_NOSYM {
        "query API missing".to_string()
    } else {
        format!("query rc 0x{:08x}: total {} KB, available {} KB", info[6], info[7] / 1024, info[8] / 1024)
    };
    let va = match info[9] {
        0 => format!("acquired {} KB (asked 8 MB, min 256 KB)", info[10] / 1024),
        VGF_E_NOSYM => "acquire API missing".into(),
        x => format!("acquire failed (step {x})"),
    };
    r.result("VTCM (DSP side)", pf(info[9] == 0 || info[6] == 0), &format!("{vq} | {va}"));

    // 6. HVX power vote
    let pin = [1u32, 0, 0, 0];
    let mut pout = [0u32; 4];
    let rc = s.invoke(M_POWER, 1, 1, &mut [arg(pin.as_ptr(), 16), arg(pout.as_mut_ptr() as *const u32, 16)]);
    r.result("HVX power vote (HAP_power_set)", if rc == 0 && pout[0] == 0 && pout[1] == 0 { Pass } else { Info }, &format!("rc {} status {} vote rc 0x{:08x}", rc_name(rc), status_name(pout[0]), pout[1]));

    // 7. latency
    let mut lat = Vec::with_capacity(1000);
    let mut bad = 0;
    let mut first_bad = 0;
    for i in 0..1010 {
        let t = Instant::now();
        let rc = s.invoke(M_PING, 0, 0, &mut []);
        let us = t.elapsed().as_secs_f64() * 1e6;
        if rc != 0 {
            bad += 1;
            if first_bad == 0 {
                first_bad = rc;
            }
        }
        if i >= 10 {
            lat.push(us);
        }
    }
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = lat.iter().sum::<f64>() / lat.len() as f64;
    r.result(
        "FastRPC round trip (1,000 empty calls)",
        pf(bad == 0),
        &format!(
            "min {:.0} us, median {:.0} us, p99 {:.0} us, mean {:.0} us{}",
            lat[0],
            lat[lat.len() / 2],
            lat[lat.len() * 99 / 100],
            mean,
            if bad > 0 { format!(" | {bad} failed, first {}", rc_name(first_bad)) } else { String::new() }
        ),
    );

    if !fr.has_rpcmem() {
        r.result("rpcmem", Fail, "rpcmem API missing: skipping the buffer tests");
        return finish(r, t_start);
    }

    // 8. x2dot
    check_x2dot(&mut r, &fr, &s);
    // 9. INT8
    check_int8(&mut r, &fr, &s);
    // 10. FP16
    check_fp16(&mut r, &fr, &s);
    // 11. bandwidth
    check_bandwidth(&mut r, &fr, &s, info[3]);
    // 12. big shared buffers (last: the heaviest step)
    check_memory(&mut r, &fr, &s, opts.big_mem);
    drop(s);
    finish(r, t_start)
}

fn finish(mut r: Report, t0: Instant) -> String {
    r.line(&format!("SUMMARY: {} pass, {} fail, {} skip | {:.1} s", r.pass, r.fail, r.skip, t0.elapsed().as_secs_f64()));
    r.line("END");
    r.text
}

fn bufs<'a>(fr: &'a Fastrpc, sizes: &[usize]) -> Result<Vec<RpcBuf<'a>>, String> {
    sizes.iter().map(|&n| RpcBuf::new(fr, n.max(128))).collect()
}

fn check_x2dot(r: &mut Report, fr: &Fastrpc, s: &Session) {
    let (rows, k, ng) = (X2_ROWS, X2_K, X2_K / 32);
    let d = x2_test_data();
    let (cpu, cpu_chk, cpu_f) = x2_reference(&d, rows, k);
    let b = match bufs(fr, &[16, rows * k, k, k, rows * ng * 4, ng * 4, rows * 4, 32]) {
        Ok(b) => b,
        Err(e) => return r.result("x2dot q8 x x2 (HVX vrmpy)", Fail, &e),
    };
    unsafe {
        let p = b[0].ptr as *mut u32;
        *p = rows as u32;
        *p.add(1) = k as u32;
        std::ptr::copy_nonoverlapping(d.w.as_ptr() as *const u8, b[1].ptr, rows * k);
        std::ptr::copy_nonoverlapping(d.q1.as_ptr() as *const u8, b[2].ptr, k);
        std::ptr::copy_nonoverlapping(d.q2.as_ptr() as *const u8, b[3].ptr, k);
        std::ptr::copy_nonoverlapping(d.wd.as_ptr() as *const u8, b[4].ptr, rows * ng * 4);
        std::ptr::copy_nonoverlapping(d.xd.as_ptr() as *const u8, b[5].ptr, ng * 4);
        std::ptr::write_bytes(b[6].ptr, 0, rows * 4);
        std::ptr::write_bytes(b[7].ptr, 0, 32);
    }
    let sizes = [16, rows * k, k, k, rows * ng * 4, ng * 4, rows * 4, 32];
    let mut args: Vec<RemoteArg> = b.iter().zip(sizes).map(|(x, n)| x.arg_len(n)).collect();
    let t = Instant::now();
    let rc = s.invoke(M_X2DOT, 6, 2, &mut args);
    let us = t.elapsed().as_secs_f64() * 1e6;
    let st = unsafe { std::slice::from_raw_parts(b[7].ptr as *const u32, 8) };
    let out = unsafe { std::slice::from_raw_parts(b[6].ptr as *const f32, rows) };
    let exact = out.iter().zip(&cpu).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
    let mut fchk = 0u32;
    for v in out {
        fchk = fchk.wrapping_mul(31).wrapping_add(v.to_bits());
    }
    let ticks = st[2] as u64 | (st[3] as u64) << 32;
    let ok = rc == 0 && st[0] == 0 && st[1] == cpu_chk && exact == rows && cpu_chk == X2_GOLDEN_GCHK && cpu_f == X2_GOLDEN_F32CHK;
    r.result(
        "x2dot q8 x x2 (HVX vrmpy, 64x2048)",
        pf(ok),
        &format!(
            "rc {} status {} | DSP group checksum 0x{:08x} vs CPU 0x{:08x} (golden 0x{X2_GOLDEN_GCHK:08x}) | f32 rows bit-exact {exact}/{rows} (DSP f32 checksum 0x{fchk:08x}) | call {us:.0} us, kernel {:.0} us{}",
            rc_name(rc),
            status_name(st[0]),
            st[1],
            cpu_chk,
            ticks as f64 / 19.2,
            if exact < rows && exact > 0 { " (row mismatches: only f32 rounding order differs?)" } else { "" }
        ),
    );
}

fn check_int8(r: &mut Report, fr: &Fastrpc, s: &Session) {
    let n = 1024usize;
    let mut rng = NpuRng(4242);
    let mut a = vec![0i8; n];
    let mut bb = vec![0i8; n];
    for i in 0..n {
        a[i] = (rng.next() >> 24) as u8 as i8;
        bb[i] = (rng.next() >> 24) as u8 as i8;
    }
    let b = match bufs(fr, &[16, n, n, 3 * n, 32]) {
        Ok(b) => b,
        Err(e) => return r.result("INT8 HVX ops", Fail, &e),
    };
    unsafe {
        *(b[0].ptr as *mut u32) = n as u32;
        std::ptr::copy_nonoverlapping(a.as_ptr() as *const u8, b[1].ptr, n);
        std::ptr::copy_nonoverlapping(bb.as_ptr() as *const u8, b[2].ptr, n);
        std::ptr::write_bytes(b[3].ptr, 0, 3 * n);
        std::ptr::write_bytes(b[4].ptr, 0, 32);
    }
    let sizes = [16, n, n, 3 * n, 32];
    let mut args: Vec<RemoteArg> = b.iter().zip(sizes).map(|(x, n)| x.arg_len(n)).collect();
    let rc = s.invoke(M_INT8, 3, 2, &mut args);
    let o = unsafe { std::slice::from_raw_parts(b[3].ptr as *const i8, 3 * n) };
    let st = unsafe { *(b[4].ptr as *const u32) };
    let mut bad = 0;
    for i in 0..n {
        let sat = (a[i] as i32 + bb[i] as i32).clamp(-128, 127) as i8;
        if o[i] != sat || o[n + i] != a[i].max(bb[i]) {
            bad += 1;
        }
    }
    let dot = unsafe { std::slice::from_raw_parts(b[3].ptr.add(2 * n) as *const i32, n / 4) };
    for i in 0..n / 4 {
        let d: i32 = (0..4).map(|j| a[4 * i + j] as i32 * bb[4 * i + j] as i32).sum();
        if dot[i] != d {
            bad += 1;
        }
    }
    r.result(
        "INT8 HVX ops (vaddb:sat, vmaxb, vrmpy; 1024 lanes)",
        pf(rc == 0 && st == 0 && bad == 0),
        &format!("rc {} status {} | mismatches {bad}", rc_name(rc), status_name(st)),
    );
}

fn check_fp16(r: &mut Report, fr: &Fastrpc, s: &Session) {
    let n = 1024usize;
    let mut rng = NpuRng(999);
    let mut h = vec![0u16; 3 * n];
    for i in 0..n {
        h[i] = rng.half();
        h[n + i] = rng.half();
        h[2 * n + i] = rng.half();
    }
    let b = match bufs(fr, &[16, 2 * n, 2 * n, 2 * n, 4 * n, 32]) {
        Ok(b) => b,
        Err(e) => return r.result("FP16 HVX ops (qf16)", Fail, &e),
    };
    unsafe {
        *(b[0].ptr as *mut u32) = n as u32;
        for j in 0..3 {
            std::ptr::copy_nonoverlapping(h[j * n..].as_ptr() as *const u8, b[1 + j].ptr, 2 * n);
        }
        std::ptr::write_bytes(b[4].ptr, 0, 4 * n);
        std::ptr::write_bytes(b[5].ptr, 0, 32);
    }
    let sizes = [16, 2 * n, 2 * n, 2 * n, 4 * n, 32];
    let mut args: Vec<RemoteArg> = b.iter().zip(sizes).map(|(x, n)| x.arg_len(n)).collect();
    let rc = s.invoke(M_FP16, 4, 2, &mut args);
    let o = unsafe { std::slice::from_raw_parts(b[4].ptr as *const u16, 2 * n) };
    let st = unsafe { *(b[5].ptr as *const u32) };
    let (mut bad, mut worst) = (0, 0u32);
    for i in 0..n {
        let (a, bv, c) = (f16_to_f32(h[i]), f16_to_f32(h[n + i]), f16_to_f32(h[2 * n + i]));
        for (got, want) in [(o[i], a * bv + c), (o[n + i], a + bv)] {
            let g = f16_to_f32(got);
            let tol = want.abs() * (4.0 / 1024.0) + 1.0 / 4096.0;
            if !((g - want).abs() <= tol) {
                bad += 1;
            }
            let ulp = (got as i32 - f32_to_f16(want) as i32).unsigned_abs();
            if ulp < 1000 {
                worst = worst.max(ulp);
            }
        }
    }
    r.result(
        "FP16 HVX ops (qf16 a*b+c and a+b; 1024 lanes)",
        pf(rc == 0 && st == 0 && bad == 0),
        &format!("rc {} status {} | out of tolerance {bad}/2048 | worst {worst} ulp", rc_name(rc), status_name(st)),
    );
}

fn check_bandwidth(r: &mut Report, fr: &Fastrpc, s: &Session, dsp_syms: u32) {
    let len = 256 * MB;
    let mut b = match RpcBuf::new(fr, len) {
        Ok(b) => b,
        Err(e) => return r.result("DSP read bandwidth", Fail, &e),
    };
    let mut want = 0u32;
    {
        let words = unsafe { std::slice::from_raw_parts_mut(b.ptr as *mut u32, len / 4) };
        let mut g = NpuRng(31337);
        for w in words.iter_mut() {
            *w = g.next();
            want = want.wrapping_add(*w);
        }
    }
    b.sync_for_dsp();
    let mapped = dsp_syms & 3 == 3 && b.map_delayed() == 0;
    let mode = if mapped { 1u32 } else { 0 };
    let run = |passes: u32| -> (i32, [u32; 8], f64) {
        let p = [mode, passes, len as u32, b.fd as u32];
        let mut o = [0u32; 8];
        let t = Instant::now();
        let rc = if mapped {
            s.invoke(M_BW, 1, 1, &mut [arg(p.as_ptr(), 16), arg(o.as_mut_ptr() as *const u32, 32)])
        } else {
            s.invoke(M_BW, 2, 1, &mut [arg(p.as_ptr(), 16), b.arg(), arg(o.as_mut_ptr() as *const u32, 32)])
        };
        (rc, o, t.elapsed().as_secs_f64())
    };
    for label in ["default clocks", "after turbo vote"] {
        if label == "after turbo vote" {
            let pin = [2u32, 0, 0, 0];
            let mut pout = [0u32; 4];
            let rc = s.invoke(M_POWER, 1, 1, &mut [arg(pin.as_ptr(), 16), arg(pout.as_mut_ptr() as *const u32, 16)]);
            r.result("turbo clock vote (DCVS v3 + bus)", Info, &format!("rc {} status {} dcvs rc 0x{:08x} bus rc 0x{:08x}", rc_name(rc), status_name(pout[0]), pout[1], pout[2]));
        }
        let (rc1, o1, t1) = run(1);
        let (rc5, o5, t5) = run(5);
        let ok = rc1 == 0 && rc5 == 0 && o1[0] == 0 && o5[0] == 0 && o1[1] == want && o5[1] == want.wrapping_mul(5);
        let host = if t5 > t1 { 4.0 * len as f64 / (t5 - t1) / GB } else { 0.0 };
        let ticks = o5[2] as u64 | (o5[3] as u64) << 32;
        let dsp = if ticks > 0 { 5.0 * len as f64 / (ticks as f64 / 19.2e6) / GB } else { 0.0 };
        r.result(
            &format!("DSP read bandwidth, HVX, 256 MB ({label})"),
            pf(ok),
            &format!(
                "{} | host-timed {host:.1} GB/s, DSP-timed {} | checksum {} | rc {} / {} status {}",
                if mapped { "fastrpc_mmap + HAP_mmap2" } else { "FastRPC argument buffer" },
                if dsp > 0.0 { format!("{dsp:.1} GB/s") } else { "n/a".into() },
                if o5[1] == want.wrapping_mul(5) { "ok" } else { "WRONG" },
                rc_name(rc1),
                rc_name(rc5),
                status_name(o5[0])
            ),
        );
    }
}

fn check_memory(r: &mut Report, fr: &Fastrpc, s: &Session, big: bool) {
    let sizes: [(usize, &str); 5] = [(256 * MB, "256 MB"), (1024 * MB, "1 GB"), (2048 * MB, "2 GB"), (3072 * MB, "3 GB"), (3840 * MB, "3.75 GB")];
    for (len, label) in sizes {
        let name = format!("shared buffer {label} (rpcmem + fastrpc_mmap + DSP read)");
        if len > 1024 * MB && !big {
            r.result(&name, Skip, "big-memory tests turned off");
            continue;
        }
        let avail = mem_available();
        if (avail as usize) < len + 1536 * MB {
            r.result(&name, Skip, &format!("only {:.2} GB RAM available (needs size + 1.5 GB)", avail as f64 / GB));
            continue;
        }
        let t = Instant::now();
        let mut b = match RpcBuf::new(fr, len) {
            Ok(b) => b,
            Err(e) => {
                r.result(&name, Fail, &format!("alloc: {e}"));
                continue;
            }
        };
        let alloc_ms = t.elapsed().as_secs_f64() * 1e3;
        let stride = MB;
        let mut want = 0u32;
        let n = len / stride;
        for i in 0..n {
            let v = (i as u32).wrapping_mul(0x9E37_79B1) ^ 0x5A5A_5A5A;
            unsafe { *(b.ptr.add(i * stride) as *mut u32) = v };
            want = want.wrapping_add(v);
        }
        let sync = b.sync_for_dsp();
        let mrc = b.map_delayed();
        if mrc != 0 {
            r.result(&name, Fail, &format!("allocated in {alloc_ms:.0} ms (fd {}), fastrpc_mmap -> {}", b.fd, rc_name(mrc)));
            continue;
        }
        let p = [1u32, b.fd as u32, len as u32, stride as u32];
        let mut o = [0u32; 8];
        let t2 = Instant::now();
        let rc = s.invoke(M_MAP, 1, 1, &mut [arg(p.as_ptr(), 16), arg(o.as_mut_ptr() as *const u32, 32)]);
        let map_ms = t2.elapsed().as_secs_f64() * 1e3;
        let urc = b.unmap();
        let ok = rc == 0 && o[0] == 0 && o[1] == want && o[2] as usize == n;
        r.result(
            &name,
            pf(ok),
            &format!(
                "alloc {alloc_ms:.0} ms | DSP map+read {map_ms:.0} ms, {} reads, checksum {} | DSP va 0x{:08x} | rc {} status {} | sync {sync} munmap {urc}",
                o[2],
                if o[1] == want { "ok" } else { "WRONG" },
                o[3],
                rc_name(rc),
                status_name(o[0])
            ),
        );
        drop(b);
        if !ok {
            // larger sizes will not map either; keep the report short and the phone's RAM free
            for (_, l2) in sizes.iter().filter(|(l, _)| *l > len) {
                r.result(&format!("shared buffer {l2} (rpcmem + fastrpc_mmap + DSP read)"), Skip, &format!("{label} already failed"));
            }
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x2_golden_matches_qemu() {
        let d = x2_test_data();
        let (_, chk, fchk) = x2_reference(&d, X2_ROWS, X2_K);
        assert_eq!(chk, X2_GOLDEN_GCHK);
        assert_eq!(fchk, X2_GOLDEN_F32CHK);
    }

    #[test]
    fn f16_roundtrip() {
        for h in [0x3c00u16, 0xc000, 0x3555, 0x0400, 0x7bff, 0x8001, 0x0001] {
            assert_eq!(f32_to_f16(f16_to_f32(h)), if h & 0x7c00 == 0 { h & 0x8000 } else { h });
        }
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
    }

    #[test]
    fn scalars_layout() {
        assert_eq!(scalars(0, 2, 0) | 1, 0x0002_0001);
        assert_eq!(scalars(M_X2DOT, 6, 2), 0x0706_0200);
        assert_eq!(std::mem::size_of::<RemoteArg>(), 2 * std::mem::size_of::<usize>());
    }

    #[test]
    fn check_without_fastrpc_reports_instead_of_crashing() {
        // on a host without libcdsprpc.so the report must end cleanly with a FAIL line
        let txt = run_check(&CheckOpts { skel_dir: "/nonexistent".into(), report_path: String::new(), big_mem: false });
        assert!(txt.contains("SUMMARY:"));
        assert!(txt.contains("FAIL"));
        assert!(txt.ends_with("END\n"));
    }

    #[test]
    fn rc_names() {
        assert!(rc_name(0x8000_0414u32 as i32).contains("UNSUPPORTED"));
        assert!(rc_name(0x8000_0406u32 as i32).contains("UNABLETOLOAD"));
        assert_eq!(rc_name(0x1234_5678), "0x12345678");
    }
}

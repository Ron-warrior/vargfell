//! Hexagon cDSP ("NPU") host side over FastRPC: the foundation of Vargfell's NPU backend, and the
//! "NPU check" that the app's NPU screen and `vargfell npu-check` run (docs/NPU.md).
//!
//! * [`Fastrpc`]: `dlopen("libcdsprpc.so")` (the phone's own vendor library; the APK declares it with
//!   `<uses-native-library android:name="libcdsprpc.so" android:required="false"/>`) and every entry point
//!   we use, each optional so a missing one is reported, never a crash.
//! * [`Session`]: an *unsigned* protection domain on the compute DSP
//!   (`remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE)` then `remote_handle64_open` on our skel URI),
//!   closed on drop.
//! * [`RpcBuf`]: rpcmem / dma-buf shared memory (zero-copy for FastRPC arguments; `fastrpc_mmap` + DSP
//!   `HAP_mmap2` for persistent mappings), freed on drop.
//! * [`run_check`]: the probe list (report v2), written line by line to a report file (so a report survives
//!   the process being killed half way) and returned as plain text.
//!
//! Report v2 answers "can NPU decode beat the CPU": multi-threaded DSP bandwidth under four power votes,
//! FastRPC latency after the votes, a persistent shared-memory doorbell (round trip without FastRPC), VTCM
//! acquire + staging, and a Qwen4 expert matvec benchmark (q8 x x2, 1 GB pool of random experts) on the
//! DSP (1-4 HVX threads) and on the CPU (the engine's own NEON kernel, 1+ big cores), timed in the same run.
//!
//! The DSP side is `npu/skel.c` + `npu/vgf_npu.h` (built with upstream clang for Hexagon v73, no SDK).
//! Constants below mirror `npu/vgf_npu.h`: keep them in sync.

#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt::Write as _;
use std::io::Write as _;
use std::time::{Duration, Instant};

use crate::qwen4::quant::{rows_kernel, Act, QMat, QType};

// ---- protocol (npu/vgf_npu.h) -------------------------------------------------------------------
pub const SKEL_FILE: &str = "libvargfell_skel.so";
pub const SKEL_URI: &str = "file:///libvargfell_skel.so?vargfell_skel_handle_invoke&_modver=1.0&_dom=cdsp";
pub const VGF_NPU_MAGIC: u32 = 0x5647_464e;
pub const VGF_NPU_PROTO: u32 = 2;
pub const M_PING: u32 = 2;
pub const M_INFO: u32 = 3;
pub const M_POWER: u32 = 4;
pub const M_BW: u32 = 5;
pub const M_MAP: u32 = 6;
pub const M_X2DOT: u32 = 7;
pub const M_INT8: u32 = 8;
pub const M_FP16: u32 = 9;
pub const M_DOORBELL: u32 = 10;
pub const M_VTCM: u32 = 11;
pub const M_EXPERT: u32 = 12;
pub const VGF_E_ARGS: u32 = 0xE000_0001;
pub const VGF_E_ALIGN: u32 = 0xE000_0002;
pub const VGF_E_NOSYM: u32 = 0xE000_0003;
pub const VGF_E_MMAP: u32 = 0xE000_0004;
pub const VGF_E_MODE: u32 = 0xE000_0005;
pub const VGF_E_BUSY: u32 = 0xE000_0006;
pub const VGF_E_THREAD: u32 = 0xE000_0007;
pub const VGF_E_VTCM: u32 = 0xE000_0008;
pub const VGF_E_TIMEOUT: u32 = 0xE000_0009;
pub const SYM_THREAD: u32 = 1 << 7;
pub const PWR_HVX: u32 = 1;
pub const PWR_TURBO: u32 = 2;
pub const PWR_MAX: u32 = 3;
pub const PWR_BURST: u32 = 4;
pub const BW_L2FETCH: u32 = 1;
pub const MAXTH: u32 = 4;
pub const DB_REQ: usize = 0;
pub const DB_ACK: usize = 256;
pub const DB_STATE: usize = 512;
pub const DB_STOP: u32 = 0xffff_ffff;
pub const DB_CACHEOPS: u32 = 1;
pub const VTCM_STRATEGIES: usize = 6;
/// Expert matvec flags.
pub const MV_HVX: u32 = 1;
pub const MV_L2FETCH: u32 = 2;
pub const EX_VERIFY: u32 = 4;
pub const EX_INLINE: u32 = 8;
/// DSP weight layout: per 32-row block and 32-column group, 8 vectors of +128 weights then 32 f32 scales.
pub const BLK: usize = 1152;
pub const EX_HID: usize = 2048;
pub const EX_INTER: usize = 512;
pub const EX_GU_ROWS: usize = 2 * EX_INTER;
pub const EX_GU_BYTES: usize = (EX_GU_ROWS / 32) * (EX_HID / 32) * BLK;
pub const EX_DN_BYTES: usize = (EX_HID / 32) * (EX_INTER / 32) * BLK;
pub const EX_BYTES: usize = EX_GU_BYTES + EX_DN_BYTES;
/// The same expert in the engine's own q8 format (34-byte blocks: f16 scale + 32 int8), as the CPU reads it.
pub const CPU_GU_BYTES: usize = EX_GU_ROWS * (EX_HID / 32) * 34;
pub const CPU_DN_BYTES: usize = EX_HID * (EX_INTER / 32) * 34;
pub const CPU_EX_BYTES: usize = CPU_GU_BYTES + CPU_DN_BYTES;
pub const fn xact_bytes(k: usize) -> usize {
    2 * k + 16 * (k / 32)
}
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

/// A copy of a session's invoke entry point + handle that can move to another thread (the doorbell server
/// call blocks in its own thread while the main thread talks to it through shared memory).
#[derive(Clone, Copy)]
pub struct Invoker {
    f: FnInvoke,
    pub handle: u64,
}

impl Invoker {
    pub fn invoke(&self, method: u32, n_in: u32, n_out: u32, args: &mut [RemoteArg]) -> i32 {
        let p = if args.is_empty() { std::ptr::null_mut() } else { args.as_mut_ptr() };
        unsafe { (self.f)(self.handle, scalars(method, n_in, n_out), p) }
    }
}

impl Session<'_> {
    pub fn invoker(&self) -> Invoker {
        Invoker { f: self.fr.h64_invoke.unwrap(), handle: self.handle }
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

// ---- the check (report v2) ----------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct CheckOpts {
    /// Directory holding libvargfell_skel.so (the app copies it out of its assets).
    pub skel_dir: String,
    /// Report file, rewritten line by line while the check runs ("" = none).
    pub report_path: String,
    /// Run the 1.5 GB / 2 GB / 3 GB / 3.75 GB shared-memory tests (they need that much free RAM).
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

#[derive(Clone, Copy, PartialEq, Debug)]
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
        VGF_E_BUSY => format!("0x{s:08x} worker threads busy"),
        VGF_E_THREAD => format!("0x{s:08x} qurt_thread_create failed"),
        VGF_E_VTCM => format!("0x{s:08x} VTCM not acquired / too small"),
        VGF_E_TIMEOUT => format!("0x{s:08x} timeout"),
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
const TICK_HZ: f64 = 19.2e6;
/// RAM that must stay free on top of a buffer before a big allocation is attempted.
const HEADROOM: usize = 768 * MB;

fn u64w(lo: u32, hi: u32) -> u64 {
    lo as u64 | (hi as u64) << 32
}

/// (min, median, p99, mean, max) of a sample (sorted in place).
fn stats(v: &mut [f64]) -> (f64, f64, f64, f64, f64) {
    if v.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    let mean = v.iter().sum::<f64>() / n as f64;
    (v[0], v[n / 2], v[(n * 99 / 100).min(n - 1)], mean, v[n - 1])
}

/// Runs the NPU probes and returns the plain-text report (also written to `opts.report_path`).
/// Never panics on a device without FastRPC: every failing step is reported with its error code.
pub fn run_check(opts: &CheckOpts) -> String {
    let file = if opts.report_path.is_empty() { None } else { std::fs::File::create(&opts.report_path).ok() };
    let mut r = Report { text: String::new(), file, pass: 0, fail: 0, skip: 0 };
    let t_start = Instant::now();
    r.line("Vargfell NPU check (report v2)");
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
    r.line(&format!(
        "time: unix {unix} | MemAvailable {:.2} GB | vargfell {} | cpus {}",
        mem_available() as f64 / GB,
        env!("CARGO_PKG_VERSION"),
        crate::cpu::describe()
    ));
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
        &format!("depth {} (rc 0x{:08x}); HMX kernels need the Hexagon SDK toolchain: not tested here", hmx, rc_hmx as u32),
    );

    // 3+4. unsigned PD + our skel
    let mut s = match Session::open(&fr) {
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
        pf(info[5] == 1 && info[1] == VGF_NPU_PROTO),
        &format!(
            "proto {} (host expects {VGF_NPU_PROTO}) arch v{} | DSP symbols 0x{:03x} | qurt_hvx_lock {} | HVX self-test {} | worker threads {} | FastRPC thread priority {}",
            info[1],
            info[2],
            info[3],
            if info[4] == 0xffff_ffff { "missing".into() } else { format!("rc 0x{:08x}", info[4]) },
            if info[5] == 1 { "ok" } else { "WRONG" },
            info[13],
            if info[14] == 0xffff_ffff { "unknown".into() } else { format!("0x{:x}", info[14]) }
        ),
    );
    if info[1] != VGF_NPU_PROTO {
        r.result("skel protocol", Fail, "the DSP library does not match this app version (reinstall the APK)");
        return finish(r, t_start);
    }
    let dsp_syms = info[3];
    let vq = if info[6] == VGF_E_NOSYM {
        "query API missing".to_string()
    } else {
        format!("query rc 0x{:08x}: total {} KB, available {} KB", info[6], info[7] / 1024, info[8] / 1024)
    };
    let (vv, va) = match info[9] {
        0 => (Pass, format!("acquired {} KB (asked {} KB, single page, compute_resource v2)", info[10] / 1024, info[15] / 1024)),
        VGF_E_NOSYM => (Fail, "acquire API (compute_resource v2) missing".into()),
        x => (Fail, format!("acquire of {} KB failed (step {x}: {})", info[15] / 1024, if x == 1 { "acquire returned 0" } else { "no pointer" })),
    };
    r.result("VTCM (DSP side)", vv, &format!("{vq} | {va}"));

    // 6. HVX power vote
    let (prc, pout) = power(&s, PWR_HVX);
    r.result("HVX power vote (HAP_power_set)", if prc == 0 && pout[0] == 0 && pout[1] == 0 { Pass } else { Info }, &format!("rc {} status {} vote rc 0x{:08x}", rc_name(prc), status_name(pout[0]), pout[1]));

    // 7. latency at default clocks
    check_rtt(&mut r, &s, "FastRPC round trip (1,000 empty calls, default clocks)");

    if !fr.has_rpcmem() {
        r.result("rpcmem", Fail, "rpcmem API missing: skipping the buffer tests");
        return finish(r, t_start);
    }

    // 8-10. kernels
    check_x2dot(&mut r, &fr, &s);
    check_int8(&mut r, &fr, &s);
    check_fp16(&mut r, &fr, &s);

    // 11. bandwidth: 1-4 DSP threads under default, turbo, max and burst votes
    check_bandwidth(&mut r, &fr, &s, dsp_syms);
    if !revive(&mut r, &fr, &mut s) {
        return finish(r, t_start);
    }

    // 12. latency after the votes: FastRPC, then the persistent doorbell (with and without cache maintenance)
    check_rtt(&mut r, &s, "FastRPC round trip (1,000 empty calls, after the votes)");
    check_doorbell(&mut r, &fr, &s, true, 10_000);
    check_doorbell(&mut r, &fr, &s, false, 1_000);
    if !revive(&mut r, &fr, &mut s) {
        return finish(r, t_start);
    }

    // 13. expert matvec: CPU (NEON, big cores) then DSP (1-4 HVX threads) on 1 GB pools; VTCM on the DSP pool
    check_experts(&mut r, &fr, &s);
    if !revive(&mut r, &fr, &mut s) {
        return finish(r, t_start);
    }

    // 14. big shared buffers (last: the heaviest step)
    check_memory(&mut r, &fr, &s, opts.big_mem);
    drop(s);
    finish(r, t_start)
}

fn finish(mut r: Report, t0: Instant) -> String {
    r.line(&format!("SUMMARY: {} pass, {} fail, {} skip | {:.1} s", r.pass, r.fail, r.skip, t0.elapsed().as_secs_f64()));
    r.line("END");
    r.text
}

/// After a risky step: if the DSP no longer answers a ping (its process crashed), open a fresh session and
/// re-issue the votes. Returns false when even that fails.
fn revive<'a>(r: &mut Report, fr: &'a Fastrpc, s: &mut Session<'a>) -> bool {
    if s.invoke(M_PING, 0, 0, &mut []) == 0 {
        return true;
    }
    match Session::open(fr) {
        Ok(n) => {
            *s = n;
            power(s, PWR_HVX);
            power(s, PWR_BURST);
            r.result("DSP session", Fail, "lost after the previous step (DSP process crashed?); reopened a new session and re-voted HVX + burst");
            true
        }
        Err((step, rc)) => {
            r.result("DSP session", Fail, &format!("lost after the previous step; reopening failed: {step} -> {}", rc_name(rc)));
            false
        }
    }
}

fn power(s: &Session, mode: u32) -> (i32, [u32; 4]) {
    let pin = [mode, 0, 0, 0];
    let mut pout = [0u32; 4];
    let rc = s.invoke(M_POWER, 1, 1, &mut [arg(pin.as_ptr(), 16), arg(pout.as_mut_ptr() as *const u32, 16)]);
    (rc, pout)
}

fn check_rtt(r: &mut Report, s: &Session, name: &str) {
    let mut lat = Vec::with_capacity(1000);
    let (mut bad, mut first_bad) = (0, 0);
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
    let (mn, med, p99, mean, _) = stats(&mut lat);
    r.result(
        name,
        pf(bad == 0),
        &format!(
            "min {mn:.0} us, median {med:.0} us, p99 {p99:.0} us, mean {mean:.0} us{}",
            if bad > 0 { format!(" | {bad} failed, first {}", rc_name(first_bad)) } else { String::new() }
        ),
    );
}

fn bufs<'a>(fr: &'a Fastrpc, sizes: &[usize]) -> Result<Vec<RpcBuf<'a>>, String> {
    sizes.iter().map(|&n| RpcBuf::new(fr, n.max(128))).collect()
}

fn check_x2dot(r: &mut Report, fr: &Fastrpc, s: &Session) {
    let (rows, k, ng) = (X2_ROWS, X2_K, X2_K / 32);
    let d = x2_test_data();
    let (cpu, cpu_chk, cpu_f) = x2_reference(&d, rows, k);
    let sizes = [16, rows * k, k, k, rows * ng * 4, ng * 4, rows * 4, 32];
    let b = match bufs(fr, &sizes) {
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
    let ticks = u64w(st[2], st[3]);
    let ok = rc == 0 && st[0] == 0 && st[1] == cpu_chk && exact == rows && cpu_chk == X2_GOLDEN_GCHK && cpu_f == X2_GOLDEN_F32CHK;
    r.result(
        "x2dot q8 x x2 (HVX vrmpy, 64x2048, report-v1 golden kernel)",
        pf(ok),
        &format!(
            "rc {} status {} | DSP group checksum 0x{:08x} vs CPU 0x{:08x} (golden 0x{X2_GOLDEN_GCHK:08x}) | f32 rows bit-exact {exact}/{rows} (DSP f32 checksum 0x{fchk:08x}) | call {us:.0} us, kernel {:.0} us",
            rc_name(rc),
            status_name(st[0]),
            st[1],
            cpu_chk,
            ticks as f64 / 19.2,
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
    let sizes = [16, n, n, 3 * n, 32];
    let b = match bufs(fr, &sizes) {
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

/// fp16 unit in the last place at |x| (subnormal spacing below 2^-14).
pub fn ulp16(x: f32) -> f32 {
    let e = (((x.to_bits() >> 23) & 0xff) as i32 - 127).max(-14);
    f32::from_bits(((e - 10 + 127) as u32) << 23)
}

/// qf16 rounds twice for a*b+c (the product, then the sum), so the reference is the two-step fp16
/// computation and the bound is one ulp per rounding: |got - exact| <= ulp(a*b) + ulp(result); a+b rounds once.
/// Report v1 used a single-rounding 4-ulp tolerance, which cancellation near zero breaks (28/2048 on the F6).
fn check_fp16(r: &mut Report, fr: &Fastrpc, s: &Session) {
    let n = 1024usize;
    let mut rng = NpuRng(999);
    let mut h = vec![0u16; 3 * n];
    for i in 0..n {
        h[i] = rng.half();
        h[n + i] = rng.half();
        h[2 * n + i] = rng.half();
    }
    let sizes = [16, 2 * n, 2 * n, 2 * n, 4 * n, 32];
    let b = match bufs(fr, &sizes) {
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
    let mut args: Vec<RemoteArg> = b.iter().zip(sizes).map(|(x, n)| x.arg_len(n)).collect();
    let rc = s.invoke(M_FP16, 4, 2, &mut args);
    let o = unsafe { std::slice::from_raw_parts(b[4].ptr as *const u16, 2 * n) };
    let st = unsafe { *(b[5].ptr as *const u32) };
    let (mut bad1, mut bad2, mut exact, mut worst) = (0, 0, 0, 0f32);
    for i in 0..n {
        let (a, bv, c) = (f16_to_f32(h[i]), f16_to_f32(h[n + i]), f16_to_f32(h[2 * n + i]));
        let p = a * bv; // exact in f32 (11 x 11 bits)
        let (r1, r2) = (p + c, a + bv);
        let (g1, g2) = (f16_to_f32(o[i]), f16_to_f32(o[n + i]));
        let (b1, b2) = (ulp16(p) + ulp16(r1), ulp16(r2));
        if !((g1 - r1).abs() <= b1) {
            bad1 += 1;
        }
        if !((g2 - r2).abs() <= b2) {
            bad2 += 1;
        }
        if b1 > 0.0 {
            worst = worst.max((g1 - r1).abs() / b1);
        }
        let two = f32_to_f16(f16_to_f32(f32_to_f16(p)) + c);
        if o[i] == two && o[n + i] == f32_to_f16(r2) {
            exact += 1;
        }
    }
    let ok = rc == 0 && st == 0 && bad1 == 0 && bad2 == 0;
    // FP16 is not on the decode path (x2 matvec is int8 + f32): out-of-bound results are reported, not failed.
    r.result(
        "FP16 HVX ops (qf16 a*b+c and a+b; 1024 lanes; two-rounding bound)",
        if ok { Pass } else if rc == 0 && st == 0 { Info } else { Fail },
        &format!(
            "rc {} status {} | outside bound: a*b+c {bad1}/1024, a+b {bad2}/1024 | worst error {worst:.2}x the bound | lanes equal to IEEE fp16 two-step {exact}/1024{}",
            rc_name(rc),
            status_name(st),
            if ok || rc != 0 || st != 0 { "" } else { " | INFO: hardware qf16 rounding differs; FP16 is not on the decode path" }
        ),
    );
}

// ---- bandwidth -----------------------------------------------------------------------------------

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
    let threads_ok = dsp_syms & SYM_THREAD != 0;
    let passes = 2u32;
    // one run: (rc, out words, host seconds)
    let run = |nth: u32, flags: u32| -> (i32, [u32; 16], f64) {
        let p = [if mapped { 1u32 } else { 0 }, passes, len as u32, b.fd as u32, nth, flags, 0, 0];
        let mut o = [0u32; 16];
        let t = Instant::now();
        let rc = if mapped {
            s.invoke(M_BW, 1, 1, &mut [arg(p.as_ptr(), 32), arg(o.as_mut_ptr() as *const u32, 64)])
        } else {
            s.invoke(M_BW, 2, 1, &mut [arg(p.as_ptr(), 32), b.arg(), arg(o.as_mut_ptr() as *const u32, 64)])
        };
        (rc, o, t.elapsed().as_secs_f64())
    };
    let expect = want.wrapping_mul(passes);
    let gbs = |o: &[u32; 16]| -> f64 {
        let t = u64w(o[2], o[3]);
        if t > 0 {
            passes as f64 * len as f64 / (t as f64 / TICK_HZ) / GB
        } else {
            0.0
        }
    };
    let mut best = (0.0f64, String::new());
    let configs: [(u32, &str); 4] = [(0, "default clocks"), (PWR_TURBO, "turbo vote"), (PWR_MAX, "max vote"), (PWR_BURST, "burst vote")];
    for (mode, label) in configs {
        if mode != 0 {
            let (rc, po) = power(s, mode);
            r.result(
                &format!("power: {label}"),
                Info,
                &format!(
                    "{} | rc {} status {} | dcvs_v3 rc 0x{:08x} mips/bus rc 0x{:08x} apptype rc 0x{:08x}",
                    match mode {
                        PWR_TURBO => "DCVS off, core+bus TURBO_PLUS, sleep off, 60 GB/s bus vote",
                        PWR_MAX => "apptype compute, DCVS off, latency 10 us, core NOM_PLUS..TURBO_PLUS, bus MAX, sleep off, mips 4000/16000",
                        _ => "DCVS off, core + bus MAX corner, latency 10 us, sleep off",
                    },
                    rc_name(rc),
                    status_name(po[0]),
                    po[1],
                    po[2],
                    po[3]
                ),
            );
        }
        let mut parts = Vec::new();
        let mut ok = true;
        let mut err = String::new();
        let nths: &[u32] = if threads_ok { &[0, 1, 2, 3, 4] } else { &[0] };
        for &nth in nths {
            run(nth, 0); // warm-up (maps, clocks ramp)
            let (rc, o, host) = run(nth, 0);
            let good = rc == 0 && o[0] == 0 && o[1] == expect;
            ok &= good;
            let g = gbs(&o);
            let host_gbs = passes as f64 * len as f64 / host / GB;
            let name = if nth == 0 { "call thread".to_string() } else { format!("{nth}T") };
            parts.push(format!("{name} {g:.1}{}", if good { "" } else { " (WRONG)" }));
            if !good && err.is_empty() {
                err = format!(" | {name}: rc {} status {} sum 0x{:08x} vs 0x{expect:08x} created {} ready {}", rc_name(rc), status_name(o[0]), o[1], o[7], o[6]);
            }
            if nth == 4 {
                let per: Vec<String> = (0..4).map(|i| format!("{:.1}", passes as f64 * (len / 4) as f64 / (o[8 + i] as f64 / TICK_HZ).max(1e-9) / GB)).collect();
                parts.push(format!("[4T per thread {} GB/s; host-timed {host_gbs:.1}; hvx lock rc 0x{:x}]", per.join("/"), o[4]));
            }
            if good && g > best.0 {
                best = (g, format!("{name}, {label}"));
            }
        }
        r.result(
            &format!("DSP read bandwidth, HVX, 256 MB x {passes} ({label})"),
            pf(ok),
            &format!("{} | GB/s DSP-timed: {}{err}", if mapped { "fastrpc_mmap + HAP_mmap2" } else { "FastRPC argument buffer" }, parts.join(", ")),
        );
    }
    if threads_ok {
        let mut parts = Vec::new();
        let mut ok = true;
        for nth in [1u32, 2, 4] {
            run(nth, BW_L2FETCH);
            let (rc, o, _) = run(nth, BW_L2FETCH);
            let good = rc == 0 && o[0] == 0 && o[1] == expect;
            ok &= good;
            let g = gbs(&o);
            parts.push(format!("{nth}T {g:.1}{}", if good { "" } else { " (WRONG)" }));
            if good && g > best.0 {
                best = (g, format!("{nth}T + l2fetch, burst vote"));
            }
        }
        r.result("DSP read bandwidth with l2fetch prefetch (burst vote)", pf(ok), &format!("GB/s DSP-timed: {}", parts.join(", ")));
    } else {
        r.result("DSP worker threads", Fail, "qurt_thread_create/join missing on this DSP: only the FastRPC thread was measured");
    }
    r.result("DSP read bandwidth, best", Info, &format!("{:.1} GB/s ({})", best.0, best.1));
}

// ---- doorbell --------------------------------------------------------------------------------------

#[inline(always)]
fn dc_civac(p: *const u8) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("dc civac, {0}", "dsb sy", in(reg) p, options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = p;
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }
}

/// Persistent-kernel latency: one long FastRPC call keeps a DSP thread polling a shared rpcmem word; the host
/// writes a sequence number and spins until the DSP echoes it. `cacheops`: both sides clean/invalidate the
/// lines (DSP dccleaninva/dccleana, host dc civac); without them this measures whether the path is coherent.
fn check_doorbell(r: &mut Report, fr: &Fastrpc, s: &Session, cacheops: bool, n: usize) {
    let name = if cacheops {
        format!("doorbell round trip (persistent DSP thread, shared rpcmem word, cache maintenance, {n} trips)")
    } else {
        format!("doorbell round trip without cache maintenance ({n} trips: is the shared buffer coherent?)")
    };
    let mut b = match RpcBuf::new(fr, 64 * 1024) {
        Ok(b) => b,
        Err(e) => return r.result(&name, Fail, &e),
    };
    unsafe { std::ptr::write_bytes(b.ptr, 0, b.len) };
    b.sync_for_dsp();
    let mrc = b.map_delayed();
    if mrc != 0 {
        return r.result(&name, Fail, &format!("fastrpc_mmap -> {}", rc_name(mrc)));
    }
    let (idle_ms, max_ms) = if cacheops { (500u32, 30_000u32) } else { (300, 10_000) };
    let inv = s.invoker();
    let (fd, len) = (b.fd as u32, b.len as u32);
    let flags = if cacheops { DB_CACHEOPS } else { 0 };
    let (tx, rx) = std::sync::mpsc::channel::<(i32, [u32; 8])>();
    std::thread::spawn(move || {
        let p = [fd, len, idle_ms, max_ms, flags, 0, 0, 0];
        let mut o = [0u32; 8];
        let rc = inv.invoke(M_DOORBELL, 1, 1, &mut [arg(p.as_ptr(), 32), arg(o.as_mut_ptr() as *const u32, 32)]);
        let _ = tx.send((rc, o));
    });
    let base = b.ptr;
    let req = unsafe { base.add(DB_REQ) as *mut u32 };
    let ack = unsafe { base.add(DB_ACK) as *const u32 };
    let state = unsafe { base.add(DB_STATE) as *const u32 };
    let read = |p: *const u32| -> u32 {
        if cacheops {
            dc_civac(p as *const u8);
        }
        unsafe { std::ptr::read_volatile(p) }
    };
    let write = |v: u32| {
        unsafe { std::ptr::write_volatile(req, v) };
        if cacheops {
            dc_civac(req as *const u8);
        }
    };
    // wait for the server to come up (FastRPC call + HAP_mmap2); state is read with maintenance either way
    let t0 = Instant::now();
    let mut up = false;
    let mut early: Option<(i32, [u32; 8])> = None;
    while t0.elapsed() < Duration::from_secs(3) {
        dc_civac(state as *const u8);
        if unsafe { std::ptr::read_volatile(state) } == 1 {
            up = true;
            break;
        }
        if let Ok(x) = rx.try_recv() {
            early = Some(x);
            break;
        }
        std::thread::sleep(Duration::from_micros(200));
    }
    let startup_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut lat = Vec::with_capacity(n);
    let mut timeouts = 0usize;
    if up {
        let warm = 200usize;
        for i in 0..warm + n {
            let seq = (i + 1) as u32;
            write(seq);
            let t = Instant::now();
            let mut ok = false;
            loop {
                if read(ack) == seq {
                    ok = true;
                    break;
                }
                if t.elapsed() > Duration::from_millis(20) {
                    break;
                }
            }
            let us = t.elapsed().as_secs_f64() * 1e6;
            if !ok {
                timeouts += 1;
                if timeouts >= 3 {
                    break;
                }
            } else if i >= warm {
                lat.push(us);
            }
        }
        write(DB_STOP);
        dc_civac(req as *const u8); // make sure the stop word leaves the CPU cache even without maintenance
    }
    let done = match early {
        Some(x) => Some(x),
        None => rx.recv_timeout(Duration::from_millis(idle_ms as u64 + 5000)).ok(),
    };
    let Some((rc, o)) = done else {
        // the DSP is still inside the call: keep the buffer alive (leak it) rather than unmap under it
        std::mem::forget(b);
        return r.result(&name, Fail, "the DSP server call did not return within its timeout (buffer leaked on purpose)");
    };
    let (mn, med, p99, mean, mx) = stats(&mut lat);
    let reason = match o[2] {
        1 => "stop",
        2 => "idle timeout",
        3 => "max time",
        _ => "?",
    };
    let detail = format!(
        "{} | min {mn:.2} us, median {med:.2} us, p99 {p99:.2} us, mean {mean:.2} us, max {mx:.0} us | timeouts {timeouts} | server up after {startup_ms:.1} ms, served {}, exit {reason}, rc {} status {}",
        if up { format!("{} trips", lat.len()) } else { "server never signalled ready".into() },
        o[1],
        rc_name(rc),
        status_name(o[0])
    );
    let ok = up && rc == 0 && o[0] == 0 && lat.len() == n && timeouts == 0;
    // without cache maintenance a timeout is an answer (not coherent), not a failure
    r.result(&name, if ok { Pass } else if cacheops { Fail } else { Info }, &detail);
}

// ---- expert matvec: CPU vs DSP ---------------------------------------------------------------------

/// One q8 block of the synthetic expert pool: 32 weights in -127..127 and an f16 scale (deterministic per
/// expert / matrix / row / group, so the CPU and DSP pools hold the same model).
fn gen_block(e: u32, m: u32, row: u32, g: u32, w: &mut [i8; 32]) -> u16 {
    let mut rng = NpuRng(
        e.wrapping_mul(0x9E37_79B1) ^ m.wrapping_mul(0x85EB_CA77) ^ row.wrapping_mul(0xC2B2_AE3D) ^ g.wrapping_mul(0x27D4_EB2F) ^ 0x5EED,
    );
    rng.next();
    for c in w.chunks_mut(4) {
        let v = rng.next();
        for (j, x) in c.iter_mut().enumerate() {
            let b = (v >> (8 * j)) as u8 as i8;
            *x = if b == -128 { -127 } else { b };
        }
    }
    f32_to_f16(0.002 + ((rng.next() >> 8) & 0xffff) as f32 / 65536.0 * 0.006)
}

/// Expert `e` in the engine's q8 format (gate_up rows then down rows, 34-byte blocks) into `dst`.
fn gen_cpu_expert(e: u32, dst: &mut [u8]) {
    let mut w = [0i8; 32];
    let mut off = 0;
    for (m, rows, k) in [(0u32, EX_GU_ROWS, EX_HID), (1, EX_HID, EX_INTER)] {
        for row in 0..rows {
            for g in 0..k / 32 {
                let h = gen_block(e, m, row as u32, g as u32, &mut w);
                dst[off..off + 2].copy_from_slice(&h.to_le_bytes());
                for j in 0..32 {
                    dst[off + 2 + j] = w[j] as u8;
                }
                off += 34;
            }
        }
    }
}

/// Expert `e` in the DSP layout (BLK blocks: +128 weights interleaved by 32 rows, f32 scales) into `dst`.
fn gen_dsp_expert(e: u32, dst: &mut [u8]) {
    let mut w = [0i8; 32];
    let mut off = 0;
    for (m, rows, k) in [(0u32, EX_GU_ROWS, EX_HID), (1, EX_HID, EX_INTER)] {
        for rb in 0..rows / 32 {
            for g in 0..k / 32 {
                let blk = &mut dst[off..off + BLK];
                for rr in 0..32 {
                    let h = gen_block(e, m, (rb * 32 + rr) as u32, g as u32, &mut w);
                    for (i, &x) in w.iter().enumerate() {
                        // byte i = 4*j + c of the row's group goes to vector j, lane rr, byte c
                        blk[(i / 4) * 128 + 4 * rr + (i % 4)] = (x as i32 + 128) as u8;
                    }
                    blk[1024 + 4 * rr..1024 + 4 * rr + 4].copy_from_slice(&f16_to_f32(h).to_le_bytes());
                }
                off += BLK;
            }
        }
    }
}

/// x2 activations of one token in the DSP "xact" layout, from the engine's own quantised activations.
fn put_xact(dst: &mut [u8], a: &Act, t: usize) {
    let k = a.k;
    let ng = k / 32;
    let q1 = &a.xq[t * k..(t + 1) * k];
    let q2 = &a.xq2[t * k..(t + 1) * k];
    for i in 0..k {
        dst[i] = q1[i] as u8;
        dst[k + i] = q2[i] as u8;
    }
    for g in 0..ng {
        let s1: i32 = q1[g * 32..g * 32 + 32].iter().map(|&v| v as i32).sum();
        let s2: i32 = q2[g * 32..g * 32 + 32].iter().map(|&v| v as i32).sum();
        let xd2 = a.xd2[t * ng + g];
        dst[2 * k + 4 * g..2 * k + 4 * g + 4].copy_from_slice(&(128 * s1).to_le_bytes());
        dst[2 * k + 4 * ng + 4 * g..2 * k + 4 * ng + 4 * g + 4].copy_from_slice(&(128 * s2).to_le_bytes());
        dst[2 * k + 8 * ng + 4 * g..2 * k + 8 * ng + 4 * g + 4].copy_from_slice(&(254.0f32 * xd2).to_le_bytes());
        dst[2 * k + 12 * ng + 4 * g..2 * k + 12 * ng + 4 * g + 4].copy_from_slice(&xd2.to_le_bytes());
    }
}

fn rand_act(seed: u32, t: usize, k: usize) -> Act {
    let mut rng = NpuRng(seed);
    let x: Vec<f32> = (0..t * k).map(|_| ((rng.next() >> 8) & 0xffff) as f32 / 65536.0 * 4.0 - 2.0).collect();
    let mut a = Act::new();
    a.x2 = true;
    a.quantize(&x, t, k);
    a
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Job stride through the pool that visits every expert once (coprime with the pool size).
fn perm_mul(n: usize) -> usize {
    [97usize, 89, 83, 79, 73, 71, 67, 61, 59, 53, 47, 43, 41, 37, 31, 29, 23, 19, 17, 13, 11, 7, 5, 3, 1]
        .into_iter()
        .find(|&m| m < n.max(2) && gcd(m, n) == 1)
        .unwrap_or(1)
}

/// Same NEON kernel as decode (rows_kernel, q8 x x2), one expert per thread at a time, threads pinned to big
/// cores fastest first. Jobs 0..njobs visit experts (j * perm_mul) % n_pool. Returns (wall seconds, experts done).
fn cpu_run(pool: &[u8], n_pool: usize, njobs: usize, ag: &Act, ad: &Act, threads: usize, cores: &[usize]) -> (f64, usize) {
    let t = ag.t;
    let mul = perm_mul(n_pool);
    let threads = threads.max(1);
    let barrier = std::sync::Barrier::new(threads);
    let times: Vec<(Instant, Instant, usize)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|i| {
                let barrier = &barrier;
                let core = if cores.is_empty() { None } else { Some(cores[i % cores.len()]) };
                sc.spawn(move || {
                    if let Some(c) = core {
                        crate::cpu::pin_current_to(&[c]);
                    }
                    let mut ogu = vec![0f32; t * EX_GU_ROWS];
                    let mut odn = vec![0f32; t * EX_HID];
                    barrier.wait();
                    let t0 = Instant::now();
                    let mut done = 0;
                    let mut j = i;
                    while j < njobs {
                        let e = (j * mul) % n_pool;
                        let base = pool[e * CPU_EX_BYTES..(e + 1) * CPU_EX_BYTES].as_ptr();
                        let gu = QMat { ty: QType::Q8, n: EX_GU_ROWS, k: EX_HID, ptr: base };
                        let dn = QMat { ty: QType::Q8, n: EX_HID, k: EX_INTER, ptr: unsafe { base.add(CPU_GU_BYTES) } };
                        unsafe {
                            rows_kernel(&gu, ag, 0, EX_GU_ROWS, ogu.as_mut_ptr(), EX_GU_ROWS);
                            rows_kernel(&dn, ad, 0, EX_HID, odn.as_mut_ptr(), EX_HID);
                        }
                        std::hint::black_box(&ogu);
                        std::hint::black_box(&odn);
                        done += 1;
                        j += threads;
                    }
                    (t0, Instant::now(), done)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| (Instant::now(), Instant::now(), 0))).collect()
    });
    let start = times.iter().map(|x| x.0).min().unwrap_or_else(Instant::now);
    let end = times.iter().map(|x| x.1).max().unwrap_or(start);
    (end.duration_since(start).as_secs_f64(), times.iter().map(|x| x.2).sum())
}

/// Expert-equivalent matvecs per decoded token: 40 layers x (8 routed + 1 shared expert of the same shape).
const EXPERTS_PER_TOKEN: f64 = 40.0 * 9.0;

fn check_experts(r: &mut Report, fr: &Fastrpc, s: &Session) {
    let avail = mem_available() as usize;
    let mut pool_bytes = 1024 * MB;
    if avail < pool_bytes + HEADROOM {
        pool_bytes = avail.saturating_sub(HEADROOM) / (64 * MB) * (64 * MB);
    }
    if pool_bytes < 256 * MB {
        r.result("expert matvec benchmark", Skip, &format!("only {:.2} GB RAM available (needs at least 256 MB + 0.75 GB)", avail as f64 / GB));
        return;
    }
    let pool_note = if pool_bytes < 1024 * MB { format!(" (pool cut to {} MB: low RAM)", pool_bytes / MB) } else { String::new() };
    let ag3 = rand_act(777, 3, EX_HID);
    let ad3 = rand_act(778, 3, EX_INTER);
    let ag1 = rand_act(777, 1, EX_HID);
    let ad1 = rand_act(778, 1, EX_INTER);

    // --- CPU: the engine's NEON q8 x x2 kernel on the engine's own format
    let n_cpu = pool_bytes / CPU_EX_BYTES;
    let t = Instant::now();
    let mut cpool = vec![0u8; n_cpu * CPU_EX_BYTES];
    for e in 0..n_cpu {
        gen_cpu_expert(e as u32, &mut cpool[e * CPU_EX_BYTES..(e + 1) * CPU_EX_BYTES]);
    }
    let gen_s = t.elapsed().as_secs_f64();
    let big = crate::cpu::by_capacity(&crate::cpu::topology().big);
    let mut counts: Vec<usize> = vec![1, 2, 4, big.len().max(1)];
    counts.retain(|&c| c <= big.len().max(1));
    counts.sort();
    counts.dedup();
    r.line(&format!(
        "expert = Qwen4 routed/shared expert: gate_up 1024x2048 + down 2048x512, q8 weights x x2 activations; CPU format {:.2} MB, DSP format {:.2} MB; pool {} experts CPU / {} DSP{pool_note}; generated in {gen_s:.1} s; big cores fastest first {:?}",
        CPU_EX_BYTES as f64 / MB as f64,
        EX_BYTES as f64 / MB as f64,
        n_cpu,
        pool_bytes / EX_BYTES,
        big
    ));
    let mut cpu_best: (f64, String) = (f64::MAX, String::new());
    let mut cpu_best3: (f64, String) = (f64::MAX, String::new());
    for (ag, ad, tk) in [(&ag1, &ad1, 1usize), (&ag3, &ad3, 3)] {
        let mut parts = Vec::new();
        for &c in &counts {
            cpu_run(&cpool, n_cpu, 16.min(n_cpu), ag, ad, c, &big); // warm-up (thread start, clocks)
            let (sec, done) = cpu_run(&cpool, n_cpu, n_cpu, ag, ad, c, &big);
            if done == 0 {
                continue;
            }
            let us = sec * 1e6 / done as f64;
            let gbs = done as f64 * CPU_EX_BYTES as f64 / sec / GB;
            parts.push(format!("{c} core{} {us:.0} us/expert ({gbs:.1} GB/s)", if c == 1 { "" } else { "s" }));
            let best = if tk == 1 { &mut cpu_best } else { &mut cpu_best3 };
            if us < best.0 {
                *best = (us, format!("{c} big core{}", if c == 1 { "" } else { "s" }));
            }
        }
        r.result(&format!("CPU expert matvec, NEON q8 x x2, T={tk} token{}", if tk == 1 { "" } else { "s (MTP verify)" }), Info, &parts.join(" | "));
    }
    // CPU reference outputs of one expert for the DSP check
    let ve = 5u32.min(n_cpu as u32 - 1);
    let mut cpu_ref = vec![0f32; 3 * (EX_GU_ROWS + EX_HID)];
    {
        let base = cpool[ve as usize * CPU_EX_BYTES..].as_ptr();
        let gu = QMat { ty: QType::Q8, n: EX_GU_ROWS, k: EX_HID, ptr: base };
        let dn = QMat { ty: QType::Q8, n: EX_HID, k: EX_INTER, ptr: unsafe { base.add(CPU_GU_BYTES) } };
        let (a, b) = cpu_ref.split_at_mut(3 * EX_GU_ROWS);
        unsafe {
            rows_kernel(&gu, &ag3, 0, EX_GU_ROWS, a.as_mut_ptr(), EX_GU_ROWS);
            rows_kernel(&dn, &ad3, 0, EX_HID, b.as_mut_ptr(), EX_HID);
        }
    }
    drop(cpool);

    // --- DSP
    let n_dsp = pool_bytes / EX_BYTES;
    let mut pool = match RpcBuf::new(fr, n_dsp * EX_BYTES) {
        Ok(b) => b,
        Err(e) => return r.result("NPU expert matvec", Fail, &format!("pool alloc: {e}")),
    };
    {
        let bytes = pool.bytes();
        for e in 0..n_dsp {
            gen_dsp_expert(e as u32, &mut bytes[e * EX_BYTES..(e + 1) * EX_BYTES]);
        }
    }
    pool.sync_for_dsp();
    let mrc = pool.map_delayed();
    if mrc != 0 {
        return r.result("NPU expert matvec", Fail, &format!("fastrpc_mmap of the {} MB pool -> {}", pool.len / MB, rc_name(mrc)));
    }
    let act_len = 3 * (xact_bytes(EX_HID) + xact_bytes(EX_INTER));
    let bufs3 = match bufs(fr, &[64, act_len, 3 * (EX_GU_ROWS + EX_HID) * 4, 64, act_len]) {
        Ok(b) => b,
        Err(e) => return r.result("NPU expert matvec", Fail, &e),
    };
    // act buffers: [3] = T=3 layout, [4] = T=1 layout (token 0 only)
    let fill_act = |dst: *mut u8, tk: usize| {
        let d = unsafe { std::slice::from_raw_parts_mut(dst, act_len) };
        for ti in 0..tk {
            put_xact(&mut d[ti * xact_bytes(EX_HID)..(ti + 1) * xact_bytes(EX_HID)], &ag3, ti);
        }
        let off = tk * xact_bytes(EX_HID);
        for ti in 0..tk {
            put_xact(&mut d[off + ti * xact_bytes(EX_INTER)..off + (ti + 1) * xact_bytes(EX_INTER)], &ad3, ti);
        }
    };
    fill_act(bufs3[1].ptr, 3);
    fill_act(bufs3[4].ptr, 1);
    let dsp_mul = perm_mul(n_dsp) as u32;
    let invoke_ex = |flags: u32, nth: u32, tk: u32, njobs: u32, verify_e: u32| -> (i32, [u32; 16], f64) {
        let p = unsafe { std::slice::from_raw_parts_mut(bufs3[0].ptr as *mut u32, 16) };
        p.fill(0);
        p[0] = flags;
        p[1] = nth;
        p[2] = tk;
        p[3] = njobs;
        p[4] = pool.fd as u32;
        p[5] = pool.len as u32;
        p[6] = EX_BYTES as u32;
        p[7] = n_dsp as u32;
        p[8] = verify_e;
        p[9] = dsp_mul;
        p[10] = 0;
        let actb = if tk == 1 { &bufs3[4] } else { &bufs3[1] };
        let mut args = [bufs3[0].arg_len(64), actb.arg_len(act_len), bufs3[2].arg_len(3 * (EX_GU_ROWS + EX_HID) * 4), bufs3[3].arg_len(64)];
        let t = Instant::now();
        let rc = s.invoke(M_EXPERT, 2, 2, &mut args);
        let host = t.elapsed().as_secs_f64();
        let mut o = [0u32; 16];
        o.copy_from_slice(unsafe { std::slice::from_raw_parts(bufs3[3].ptr as *const u32, 16) });
        (rc, o, host)
    };
    // verification: expert ve, T=3, both combine paths, against the CPU kernel
    let mut verified_hvx = false;
    for (flags, label) in [(MV_HVX, "HVX qf32 combine"), (0, "scalar f32 combine")] {
        let (rc, o, _) = invoke_ex(EX_VERIFY | flags, 0, 3, 1, ve);
        let out = unsafe { std::slice::from_raw_parts(bufs3[2].ptr as *const f32, 3 * (EX_GU_ROWS + EX_HID)) };
        let (mut e2, mut n2, mut emax, mut amax) = (0f64, 0f64, 0f64, 0f64);
        for (a, b) in out.iter().zip(&cpu_ref) {
            let d = (*a as f64 - *b as f64).abs();
            e2 += d * d;
            n2 += (*b as f64) * (*b as f64);
            emax = emax.max(d);
            amax = amax.max((*b as f64).abs());
        }
        let rel = (e2 / n2.max(1e-30)).sqrt();
        let ok = rc == 0 && o[0] == 0 && rel < 1e-5 && out.iter().all(|v| v.is_finite());
        if ok && flags == MV_HVX {
            verified_hvx = true;
        }
        r.result(
            &format!("NPU expert matvec = CPU kernel ({label}, expert {ve}, T=3)"),
            pf(ok),
            &format!(
                "rc {} status {} | rel L2 error {rel:.2e}, max abs error {emax:.3e} (max |out| {amax:.3e}) | one expert on the call thread: {:.0} us",
                rc_name(rc),
                status_name(o[0]),
                u64w(o[1], o[2]) as f64 / 19.2
            ),
        );
    }
    let combine = if verified_hvx { MV_HVX } else { 0 };
    let comb_label = if verified_hvx { "HVX combine" } else { "scalar combine (HVX combine failed verification)" };
    let njobs = n_dsp as u32;
    let mut npu_best: (f64, String) = (f64::MAX, String::new());
    let mut npu_best3: (f64, String) = (f64::MAX, String::new());
    let run_cfg = |r: &mut Report, flags: u32, nth: u32, tk: u32| -> Option<f64> {
        invoke_ex(flags, nth, tk, njobs.min(16), 0); // warm-up
        let (rc, o, _host) = invoke_ex(flags, nth, tk, njobs, 0);
        let ticks = u64w(o[1], o[2]);
        if rc != 0 || o[0] != 0 || o[6] != njobs || ticks == 0 {
            r.result(
                &format!("NPU expert matvec T={tk}, {nth} thread{}", if nth == 1 { "" } else { "s" }),
                Fail,
                &format!("rc {} status {} jobs {}/{njobs} created {} ready {}", rc_name(rc), status_name(o[0]), o[6], o[4], o[5]),
            );
            return None;
        }
        let sec = ticks as f64 / TICK_HZ;
        Some(sec * 1e6 / njobs as f64)
    };
    for tk in [1u32, 3] {
        let mut parts = Vec::new();
        for nth in 1..=MAXTH {
            if let Some(us) = run_cfg(&mut *r, combine, nth, tk) {
                let gbs = EX_BYTES as f64 / (us * 1e-6) / GB;
                parts.push(format!("{nth}T {us:.0} us/expert ({gbs:.1} GB/s)"));
                let best = if tk == 1 { &mut npu_best } else { &mut npu_best3 };
                if us < best.0 {
                    *best = (us, format!("{nth} HVX thread{}, {comb_label}", if nth == 1 { "" } else { "s" }));
                }
            }
        }
        if !parts.is_empty() {
            r.result(
                &format!("NPU expert matvec, HVX q8 x x2, T={tk} token{} ({comb_label}, burst vote)", if tk == 1 { "" } else { "s (MTP verify)" }),
                Info,
                &parts.join(" | "),
            );
        }
    }
    // variants at 4 threads, T=1: l2fetch, and the other combine path
    let mut parts = Vec::new();
    for (flags, label) in [(combine | MV_L2FETCH, "+ l2fetch"), (combine ^ MV_HVX, if verified_hvx { "scalar combine" } else { "HVX combine (unverified)" })] {
        if let Some(us) = run_cfg(&mut *r, flags, 4, 1) {
            parts.push(format!("{label}: {us:.0} us/expert ({:.1} GB/s)", EX_BYTES as f64 / (us * 1e-6) / GB));
            if us < npu_best.0 && (flags & MV_HVX == 0 || verified_hvx) {
                npu_best = (us, format!("4 HVX threads, {label}"));
            }
        }
    }
    if !parts.is_empty() {
        r.result("NPU expert matvec variants (4 threads, T=1)", Info, &parts.join(" | "));
    }

    // VTCM: strategies, then staging of gate_up matrices (2.25 MB each) with the best strategy
    check_vtcm(r, s, &pool, n_dsp, &bufs3[4], act_len, combine);

    // verdict
    if npu_best.0 < f64::MAX && cpu_best.0 < f64::MAX {
        let ratio = cpu_best.0 / npu_best.0;
        let ms_n = npu_best.0 * EXPERTS_PER_TOKEN / 1e3;
        let ms_c = cpu_best.0 * EXPERTS_PER_TOKEN / 1e3;
        let mut v = format!(
            "T=1: NPU {:.0} us/expert ({}) vs CPU {:.0} us/expert ({}) -> NPU {ratio:.2}x the CPU's speed | experts alone at 40x9 per token: NPU {ms_n:.0} ms/token ({:.1} tok/s cap) vs CPU {ms_c:.0} ms/token ({:.1} tok/s cap)",
            npu_best.0,
            npu_best.1,
            cpu_best.0,
            cpu_best.1,
            1e3 / ms_n,
            1e3 / ms_c
        );
        if npu_best3.0 < f64::MAX && cpu_best3.0 < f64::MAX {
            let _ = write!(v, " | T=3 (MTP verify): NPU {:.0} us vs CPU {:.0} us -> {:.2}x", npu_best3.0, cpu_best3.0, cpu_best3.0 / npu_best3.0);
        }
        v.push_str(" | weights from RAM (1 GB pool, no cache reuse); GPU not measured (Vargfell has no GPU path)");
        r.result("VERDICT expert decode, NPU vs CPU", Info, &v);
    }
}

fn check_vtcm(r: &mut Report, s: &Session, pool: &RpcBuf, n_dsp: usize, act1: &RpcBuf, act_len: usize, combine: u32) {
    let mut p = [0u32; 16];
    let mut o = [0u32; 32];
    p[0] = 1;
    let rc = s.invoke(M_VTCM, 2, 1, &mut [arg(p.as_ptr(), 64), act1.arg_len(act_len), arg(o.as_mut_ptr() as *const u32, 128)]);
    let mut first_ok = 0usize;
    let mut parts = Vec::new();
    let names = ["v2 single page", "v2 any page", "v1 single page", "v1", "v2 >= 256 KB", "HAP_request_VTCM"];
    for st in 1..=VTCM_STRATEGIES {
        let (src, sz) = (o[1 + 2 * st], o[2 + 2 * st]);
        let txt = match src {
            0 => {
                if first_ok == 0 {
                    first_ok = st;
                }
                format!("{} KB", sz / 1024)
            }
            1 => "refused".into(),
            2 => "no pointer".into(),
            VGF_E_NOSYM => "API missing".into(),
            x => format!("0x{x:x}"),
        };
        parts.push(format!("{st} {}: {txt}", names[st - 1]));
    }
    r.result(
        "VTCM acquire strategies (size = available)",
        if rc == 0 && first_ok > 0 { Pass } else { Fail },
        &format!("rc {} | total {} KB, available {} KB | {}", rc_name(rc), o[1] / 1024, o[2] / 1024, parts.join(", ")),
    );
    if rc != 0 || first_ok == 0 {
        return;
    }
    let reps = 32u32;
    p = [0u32; 16];
    p[0] = 2;
    p[1] = first_ok as u32;
    p[2] = pool.fd as u32;
    p[3] = pool.len as u32;
    p[4] = 0;
    p[5] = EX_GU_ROWS as u32;
    p[6] = EX_HID as u32;
    p[7] = 1;
    p[8] = reps;
    p[9] = combine;
    p[10] = n_dsp.min(64) as u32;
    p[11] = EX_BYTES as u32;
    p[12] = 0;
    o = [0u32; 32];
    let rc = s.invoke(M_VTCM, 2, 1, &mut [arg(p.as_ptr(), 64), act1.arg_len(act_len), arg(o.as_mut_ptr() as *const u32, 128)]);
    let us = |lo: u32, hi: u32| u64w(lo, hi) as f64 / 19.2 / reps as f64;
    let (a, b, c) = (us(o[3], o[4]), us(o[5], o[6]), us(o[7], o[8]));
    let mb = o[11] as f64;
    r.result(
        "VTCM staging, gate_up matvec 1024x2048 (one HVX thread, T=1)",
        pf(rc == 0 && o[0] == 0 && o[12] == 1),
        &format!(
            "strategy {first_ok}, got {} KB | from DDR {a:.0} us ({:.1} GB/s) | resident in VTCM {b:.0} us ({:.1} GB/s, compute ceiling) | HVX copy to VTCM + compute {c:.0} us | DDR and VTCM outputs {} | rc {} status {}",
            o[2] / 1024,
            mb / (a * 1e-6).max(1e-12) / GB,
            mb / (b * 1e-6).max(1e-12) / GB,
            if o[12] == 1 { "bit-identical" } else { "DIFFER" },
            rc_name(rc),
            status_name(o[0])
        ),
    );
}

// ---- big shared buffers ------------------------------------------------------------------------------

fn check_memory(r: &mut Report, fr: &Fastrpc, s: &Session, big: bool) {
    let sizes: [(usize, &str); 6] =
        [(256 * MB, "256 MB"), (1024 * MB, "1 GB"), (1536 * MB, "1.5 GB"), (2048 * MB, "2 GB"), (3072 * MB, "3 GB"), (3840 * MB, "3.75 GB")];
    for (len, label) in sizes {
        let name = format!("shared buffer {label} (rpcmem + fastrpc_mmap + DSP read)");
        if len > 1024 * MB && !big {
            r.result(&name, Skip, "big-memory tests turned off");
            continue;
        }
        let avail = mem_available();
        if (avail as usize) < len + HEADROOM {
            r.result(&name, Skip, &format!("only {:.2} GB RAM available (needs size + 0.75 GB)", avail as f64 / GB));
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
        assert_eq!(ulp16(1.0), 1.0 / 1024.0);
        assert_eq!(ulp16(-3.0), 2.0 / 1024.0);
        assert_eq!(ulp16(1e-7), f32::from_bits(((-24i32 + 127) as u32) << 23));
    }

    #[test]
    fn scalars_layout() {
        assert_eq!(scalars(0, 2, 0) | 1, 0x0002_0001);
        assert_eq!(scalars(M_X2DOT, 6, 2), 0x0706_0200);
        assert_eq!(std::mem::size_of::<RemoteArg>(), 2 * std::mem::size_of::<usize>());
        assert_eq!(EX_GU_BYTES, 2_359_296);
        assert_eq!(EX_DN_BYTES, 1_179_648);
        assert_eq!(CPU_EX_BYTES, 3_342_336);
        assert_eq!(xact_bytes(2048), 5120);
    }

    /// The DSP layout, read back row by row, must hold the same weights and scales as the CPU format, and the
    /// DSP formula (scalar path) must match the CPU kernel on them.
    #[test]
    fn dsp_layout_matches_cpu_format() {
        let mut c = vec![0u8; CPU_EX_BYTES];
        let mut d = vec![0u8; EX_BYTES];
        gen_cpu_expert(3, &mut c);
        gen_dsp_expert(3, &mut d);
        let ag = rand_act(1, 2, EX_HID);
        let mut x = vec![0u8; xact_bytes(EX_HID)];
        put_xact(&mut x, &ag, 1);
        let ng = EX_HID / 32;
        for row in [0usize, 31, 32, 517, 1023] {
            let (rb, rr) = (row / 32, row % 32);
            let mut acc = 0f32;
            let mut acc_cpu = 0f64;
            let mut mag = 0f64;
            for g in 0..ng {
                let cb = &c[(row * ng + g) * 34..(row * ng + g + 1) * 34];
                let blk = &d[(rb * ng + g) * BLK..(rb * ng + g + 1) * BLK];
                let sc_cpu = f16_to_f32(u16::from_le_bytes([cb[0], cb[1]]));
                let sc = f32::from_le_bytes([blk[1024 + 4 * rr], blk[1025 + 4 * rr], blk[1026 + 4 * rr], blk[1027 + 4 * rr]]);
                assert_eq!(sc.to_bits(), sc_cpu.to_bits());
                let (mut d1, mut d2) = (0i32, 0i32);
                for i in 0..32 {
                    let w = (blk[(i / 4) * 128 + 4 * rr + i % 4] as i32) - 128;
                    assert_eq!(w, cb[2 + i] as i8 as i32);
                    d1 += w * x[g * 32 + i] as i8 as i32;
                    d2 += w * x[EX_HID + g * 32 + i] as i8 as i32;
                }
                let xb = f32::from_le_bytes(x[2 * EX_HID + 12 * ng + 4 * g..2 * EX_HID + 12 * ng + 4 * g + 4].try_into().unwrap());
                acc += sc * (xb * (254 * d1 + d2) as f32);
                let term = sc_cpu as f64 * ag.xd2[ng + g] as f64 * (254 * d1 + d2) as f64;
                acc_cpu += term;
                mag += term.abs();
            }
            assert!(((acc as f64) - acc_cpu).abs() <= 2e-6 * mag + 1e-9, "row {row}: {acc} vs {acc_cpu} (sum |terms| {mag})");
        }
    }

    #[test]
    fn perm_visits_every_expert() {
        for n in [1usize, 2, 97, 300, 303, 321] {
            let m = perm_mul(n);
            let mut seen = vec![false; n];
            for j in 0..n {
                seen[(j * m) % n] = true;
            }
            assert!(seen.iter().all(|&x| x), "n {n} mul {m}");
        }
    }

    #[test]
    fn check_without_fastrpc_reports_instead_of_crashing() {
        // on a host without libcdsprpc.so the report must end cleanly with a FAIL line
        let txt = run_check(&CheckOpts { skel_dir: "/nonexistent".into(), report_path: String::new(), big_mem: false });
        assert!(txt.starts_with("Vargfell NPU check (report v2)"));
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

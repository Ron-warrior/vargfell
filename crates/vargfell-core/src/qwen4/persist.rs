//! Park / restore a Qwen4 conversation state (KV + indexer caches, DeltaNet
//! states, PLE history, MTP cache) so switching chats doesn't re-read history.

use super::config::Q4Config;
use super::model::{AttCache, LinCache, MtpState, PleCache, State};
use std::io::{Read, Result, Write};

const MAGIC: &[u8; 8] = b"GLQ4KV01";

fn wu(w: &mut impl Write, v: u64) -> Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn ru(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn wf(w: &mut impl Write, v: &[f32]) -> Result<()> {
    wu(w, v.len() as u64)?;
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    w.write_all(b)
}
fn rf(r: &mut impl Read) -> Result<Vec<f32>> {
    let n = ru(r)? as usize;
    let mut v = vec![0f32; n];
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
    r.read_exact(b)?;
    Ok(v)
}
fn wh(w: &mut impl Write, v: &[u16]) -> Result<()> {
    wu(w, v.len() as u64)?;
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) };
    w.write_all(b)
}
fn rh(r: &mut impl Read) -> Result<Vec<u16>> {
    let n = ru(r)? as usize;
    let mut v = vec![0u16; n];
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 2) };
    r.read_exact(b)?;
    Ok(v)
}
fn watt(w: &mut impl Write, a: &AttCache) -> Result<()> {
    wu(w, a.len as u64)?;
    wh(w, &a.k)?;
    wh(w, &a.v)?;
    wf(w, &a.ik)?;
    wf(w, &a.ck)
}
fn ratt(r: &mut impl Read) -> Result<AttCache> {
    let len = ru(r)? as usize;
    Ok(AttCache { len, k: rh(r)?, v: rh(r)?, ik: rf(r)?, ck: rf(r)? })
}

pub fn save(w: &mut impl Write, ctx: &[u32], st: &State, ms: &MtpState, pending: &[f32]) -> Result<()> {
    w.write_all(MAGIC)?;
    wu(w, ctx.len() as u64)?;
    for t in ctx {
        w.write_all(&t.to_le_bytes())?;
    }
    wu(w, st.len as u64)?;
    wu(w, st.att.len() as u64)?;
    for a in &st.att {
        watt(w, a)?;
    }
    for l in &st.lin {
        wf(w, &l.s)?;
        wf(w, &l.conv)?;
    }
    wu(w, st.ple.hist_pos as u64)?;
    wu(w, st.ple.hist.len() as u64)?;
    for h in &st.ple.hist {
        wf(w, h)?;
    }
    wu(w, ms.base as u64)?;
    wu(w, ms.len as u64)?;
    watt(w, &ms.att)?;
    wf(w, pending)?;
    w.flush()
}

pub fn load(r: &mut impl Read, cfg: &Q4Config) -> Result<(Vec<u32>, State, MtpState, Vec<f32>)> {
    let mut m = [0u8; 8];
    r.read_exact(&mut m)?;
    if &m != MAGIC {
        return Err(std::io::Error::other("bad session file"));
    }
    let n = ru(r)? as usize;
    let mut ctx = vec![0u32; n];
    for t in ctx.iter_mut() {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        *t = u32::from_le_bytes(b);
    }
    let mut st = State::new(cfg);
    st.len = ru(r)? as usize;
    let na = ru(r)? as usize;
    if na != cfg.layers {
        return Err(std::io::Error::other("layer count mismatch"));
    }
    for i in 0..na {
        st.att[i] = ratt(r)?;
    }
    for i in 0..na {
        st.lin[i] = LinCache { s: rf(r)?, conv: rf(r)?, snaps: Vec::new() };
    }
    let hist_pos = ru(r)? as usize;
    let nh = ru(r)? as usize;
    let mut hist = Vec::with_capacity(nh);
    for _ in 0..nh {
        hist.push(rf(r)?);
    }
    st.ple = PleCache { hist, hist_pos };
    st.tokens = ctx.clone();
    st.pass_start = st.len;
    let base = ru(r)? as usize;
    let len = ru(r)? as usize;
    let att = ratt(r)?;
    let ms = MtpState { att, len, base };
    let pending = rf(r)?;
    if st.len != ctx.len() {
        return Err(std::io::Error::other("inconsistent session"));
    }
    Ok((ctx, st, ms, pending))
}

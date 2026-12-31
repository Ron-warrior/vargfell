//! vargfell — a from-scratch Rust inference engine for a 12 GB Android phone
//! (Xiaomi Poco F6 / Redmi Turbo 3, Snapdragon 8s Gen 3) running dsq163's
//! Qwen4-35B-A3B Uncensored-Abliterated in the "d16" format (`qwen4/`).

pub mod chat;
pub mod cpu;
pub mod diag;
pub mod engine;
pub mod mmap;
pub mod npu;
pub mod num;
pub mod pool;
pub mod qwen4;
pub mod safetensors;
pub mod sampler;
pub mod zfile;

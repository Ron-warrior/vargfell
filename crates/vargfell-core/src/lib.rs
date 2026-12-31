//! vargfell — a from-scratch Rust inference engine for a 12 GB Android phone
//! (Xiaomi Poco F6 / Redmi Turbo 3, Snapdragon 8s Gen 3). Default model: dsq163's
//! Qwen4-35B-A3B Uncensored-Abliterated in the "d16" format (`qwen4/`); also runs
//! Meta's Muse Glimmer 1.5 30B from its exact quantization-aware-trained INT4 weights.

pub mod chat;
pub mod config;
pub mod cpu;
pub mod diag;
pub mod gpu;
pub mod draft;
pub mod engine;
pub mod engine_any;
pub mod format;
pub mod mmap;
pub mod model;
pub mod num;
pub mod pool;
pub mod q4;
pub mod qwen4;
pub mod safetensors;
pub mod sampler;
pub mod store;
pub mod tokenizer;
pub mod zfile;

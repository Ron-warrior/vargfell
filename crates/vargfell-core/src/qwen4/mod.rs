//! Qwen4-35B-A3B (qwen4_moe) — the model vargfell runs (dsq163's
//! Uncensored-Abliterated weights in the d16 format).
//!
//! Gated DeltaNet linear attention (3 of every 4 layers), gated full attention
//! with a sparse QSA indexer, 256-expert MoE (8 routed + 1 shared),
//! 4-stream hyper-connections, a hashed 3-gram PLE embedding at layer 2, and an
//! MTP head used as the lossless speculative drafter.

pub mod quant;
pub mod config;
pub mod convert;
pub mod model;
pub mod store;
pub mod chat;
pub mod engine;
pub mod persist;
pub mod tokenizer;

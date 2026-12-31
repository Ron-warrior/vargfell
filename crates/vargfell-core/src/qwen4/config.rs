//! Qwen4 (qwen4_moe) text-model hyper-parameters.

use serde_json::{json, Value};

#[derive(Clone, Debug)]
pub struct Q4Config {
    pub hidden: usize,
    pub layers: usize,
    /// per layer: true = Gated DeltaNet, false = gated full attention + QSA indexer
    pub linear: Vec<bool>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f64,
    pub lin_k_heads: usize,
    pub lin_v_heads: usize,
    pub lin_kd: usize,
    pub lin_vd: usize,
    pub conv_k: usize,
    pub experts: usize,
    pub topk: usize,
    pub moe_inter: usize,
    pub shared_inter: usize,
    pub norm_topk: bool,
    pub hc: usize,
    pub hc_lowrank: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_budget: usize,
    pub idx_ratio: usize,
    /// 0-based decoder layer that adds the PLE n-gram features (HF ple_layer_ids is 1-based)
    pub ple_layer: Option<usize>,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub ple_dim: usize,
    pub ple_conv_k: usize,
    pub ple_row_dim: usize,
    pub ple_rows: usize,
    pub ple_multipliers: Vec<u64>,
    pub ple_offsets: Vec<u64>,
    pub ple_vocab_sizes: Vec<u64>,
    pub vocab: usize,
    pub eps: f32,
    /// the token the n-gram hash resets on (text_config.eos_token_id)
    pub eos: u32,
    pub mtp_layers: usize,
}

impl Q4Config {
    /// From HF config.json (`text_config` or the text config itself). PLE hash
    /// constants come from the checkpoint and are filled in by the converter.
    pub fn from_hf(v: &Value) -> Result<Q4Config, String> {
        let t = if v.get("text_config").is_some() { &v["text_config"] } else { v };
        let gu = |k: &str| t[k].as_u64().map(|x| x as usize).ok_or(format!("config: missing {k}"));
        let layers = gu("num_hidden_layers")?;
        let linear: Vec<bool> = t["layer_types"]
            .as_array()
            .ok_or("layer_types")?
            .iter()
            .map(|x| x.as_str() == Some("linear_attention"))
            .collect();
        if linear.len() != layers {
            return Err("layer_types length".into());
        }
        let head_dim = gu("head_dim")?;
        let rp = &t["rope_parameters"];
        let prf = rp["partial_rotary_factor"].as_f64().or(t["partial_rotary_factor"].as_f64()).unwrap_or(0.25);
        let theta = rp["rope_theta"].as_f64().or(t["rope_theta"].as_f64()).unwrap_or(1e7);
        let ple_layer = t["ple_layer_ids"].as_array().and_then(|a| a.first()).and_then(|x| x.as_u64()).map(|x| x as usize - 1);
        let eos = match &t["eos_token_id"] {
            Value::Array(a) => a[0].as_u64().unwrap_or(248044) as u32,
            x => x.as_u64().unwrap_or(248044) as u32,
        };
        let arr = |k: &str| -> Vec<u64> { t[k].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default() };
        Ok(Q4Config {
            hidden: gu("hidden_size")?,
            layers,
            linear,
            heads: gu("num_attention_heads")?,
            kv_heads: gu("num_key_value_heads")?,
            head_dim,
            rope_dim: (head_dim as f64 * prf) as usize,
            rope_theta: theta,
            lin_k_heads: gu("linear_num_key_heads")?,
            lin_v_heads: gu("linear_num_value_heads")?,
            lin_kd: gu("linear_key_head_dim")?,
            lin_vd: gu("linear_value_head_dim")?,
            conv_k: gu("linear_conv_kernel_dim")?,
            experts: gu("num_experts")?,
            topk: gu("num_experts_per_tok")?,
            moe_inter: gu("moe_intermediate_size")?,
            shared_inter: gu("shared_expert_intermediate_size")?,
            norm_topk: t["norm_topk_prob"].as_bool().unwrap_or(true),
            hc: gu("hc_count")?,
            hc_lowrank: gu("hc_lowrank")?,
            idx_heads: gu("indexer_n_heads")?,
            idx_dim: gu("indexer_head_dim")?,
            idx_budget: gu("indexer_budget")?,
            idx_ratio: gu("indexer_compress_ratio")?,
            ple_layer,
            ngram: gu("ngram_size").unwrap_or(3),
            heads_per_ngram: gu("heads_per_ngram").unwrap_or(8),
            ple_dim: t["ple_embed_dim"].as_u64().map(|x| x as usize).unwrap_or(t["hidden_size"].as_u64().unwrap_or(2048) as usize),
            ple_conv_k: gu("ple_conv_kernel_size").unwrap_or(4),
            ple_row_dim: t["ple_row_dim"].as_u64().unwrap_or(128) as usize,
            ple_rows: t["ple_rows"].as_u64().unwrap_or(0) as usize,
            ple_multipliers: arr("ple_multipliers"),
            ple_offsets: arr("ple_offsets"),
            ple_vocab_sizes: arr("ple_vocab_sizes"),
            vocab: gu("vocab_size")?,
            eps: t["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            eos,
            mtp_layers: t["mtp_num_hidden_layers"].as_u64().unwrap_or(0) as usize,
        })
    }

    pub fn ngram_heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }
    pub fn hcd(&self) -> usize {
        self.hc * self.hidden
    }
    pub fn lin_qkv(&self) -> usize {
        2 * self.lin_k_heads * self.lin_kd + self.lin_v_heads * self.lin_vd
    }

    pub fn to_json(&self) -> Value {
        json!({
            "hidden_size": self.hidden, "num_hidden_layers": self.layers,
            "layer_types": self.linear.iter().map(|l| if *l {"linear_attention"} else {"full_attention"}).collect::<Vec<_>>(),
            "num_attention_heads": self.heads, "num_key_value_heads": self.kv_heads, "head_dim": self.head_dim,
            "partial_rotary_factor": self.rope_dim as f64 / self.head_dim as f64, "rope_theta": self.rope_theta,
            "linear_num_key_heads": self.lin_k_heads, "linear_num_value_heads": self.lin_v_heads,
            "linear_key_head_dim": self.lin_kd, "linear_value_head_dim": self.lin_vd, "linear_conv_kernel_dim": self.conv_k,
            "num_experts": self.experts, "num_experts_per_tok": self.topk, "moe_intermediate_size": self.moe_inter,
            "shared_expert_intermediate_size": self.shared_inter, "norm_topk_prob": self.norm_topk,
            "hc_count": self.hc, "hc_lowrank": self.hc_lowrank,
            "indexer_n_heads": self.idx_heads, "indexer_head_dim": self.idx_dim, "indexer_budget": self.idx_budget, "indexer_compress_ratio": self.idx_ratio,
            "ple_layer_ids": self.ple_layer.map(|l| vec![l + 1]).unwrap_or_default(), "ngram_size": self.ngram, "heads_per_ngram": self.heads_per_ngram,
            "ple_embed_dim": self.ple_dim, "ple_conv_kernel_size": self.ple_conv_k, "ple_row_dim": self.ple_row_dim, "ple_rows": self.ple_rows,
            "ple_multipliers": self.ple_multipliers, "ple_offsets": self.ple_offsets, "ple_vocab_sizes": self.ple_vocab_sizes,
            "vocab_size": self.vocab, "rms_norm_eps": self.eps, "eos_token_id": self.eos, "mtp_num_hidden_layers": self.mtp_layers,
        })
    }
}

//! What a checkpoint needs from Evelyn, and which of those needs Evelyn
//! meets today.
//!
//! Two separate questions are answered:
//! * **conversion**: can the feed-forward knowledge be imported and turned
//!   into AARNN meshes? Dense gated FFNs and mixture-of-experts banks (one
//!   mesh per expert) both can.
//! * **runtime**: can `evelyn-serve` run the rest of the transformer
//!   (embeddings, attention, residual stream) around those meshes? The
//!   runtime covers Llama/Qwen3-style dense layers, the Qwen3.5 hybrid
//!   (gated-delta + full attention) and Qwen4 (`qwen4exp`: mixture of
//!   experts, hyper-connections, QSA sparse attention, PLE n-gram
//!   embeddings, fused gated-delta projections). Every other feature found
//!   in the checkpoint is listed as a gap, and
//!   [`crate::runtime::Model::load`] refuses the checkpoint with that list
//!   instead of failing on a missing tensor halfway through loading.
//!
//! Features are detected by tensor names and metadata keys. The Qwen4
//! features are runtime-ready only in the `qwen4exp` architecture, whose
//! semantics the runtime follows (llama.cpp b13141); the same tensor names
//! in another architecture are still reported as gaps.

use crate::gguf::{Gguf, Value};
use crate::import::{MoeLayout, moe_layout};

/// How the feed-forward knowledge of a checkpoint can be converted.
#[derive(Clone, Debug, PartialEq)]
pub enum Conversion {
    /// Every layer has a dense gated FFN: one mesh per layer.
    DenseLayers,
    /// Mixture-of-experts layers: one mesh per expert (and shared expert).
    ExpertBanks(MoeLayout),
    /// No convertible FFN was found.
    None,
}

#[derive(Clone, Debug)]
pub struct Compat {
    pub arch: String,
    pub layers: usize,
    pub dense_layers: usize,
    pub moe_layers: usize,
    pub conversion: Conversion,
    /// Features the Evelyn runtime does not implement yet. Empty means
    /// `evelyn-serve` can load the checkpoint.
    pub runtime_gaps: Vec<String>,
}

impl Compat {
    pub fn runtime_ready(&self) -> bool {
        self.runtime_gaps.is_empty()
    }
}

fn any_tensor(g: &Gguf, f: impl Fn(&str) -> bool) -> bool {
    g.tensors.keys().any(|n| f(n))
}

fn arch_value<'a>(g: &'a Gguf, arch: &str, key: &str) -> Option<&'a Value> {
    g.meta(&format!("{arch}.{key}"))
}

/// Assess a checkpoint (header only: no tensor data is read).
pub fn assess(g: &Gguf) -> Compat {
    let arch = g.architecture().unwrap_or("unknown").to_string();
    let layers = g.arch_u64("block_count").unwrap_or(0) as usize;
    let mut dense_layers = 0;
    let mut moe_layers = 0;
    let mut first_moe = None;
    for i in 0..layers {
        if g.tensors.contains_key(&format!("blk.{i}.ffn_gate.weight")) {
            dense_layers += 1;
        } else if let Some(m) = moe_layout(g, i) {
            moe_layers += 1;
            first_moe.get_or_insert(m);
        }
    }
    let conversion = match first_moe {
        Some(m) => Conversion::ExpertBanks(m),
        None if dense_layers > 0 => Conversion::DenseLayers,
        None => Conversion::None,
    };

    let qwen4 = arch == "qwen4exp";
    let mut gaps = Vec::new();
    if let Conversion::ExpertBanks(m) = &conversion
        && !qwen4
    {
        gaps.push(format!(
            "mixture-of-experts FFN routing ({} experts, top-{}, {} hidden each{})",
            m.experts,
            m.experts_used,
            m.expert_hidden,
            if m.shared_hidden.is_some() {
                ", plus a gated shared expert"
            } else {
                ""
            }
        ));
    }
    if any_tensor(g, |n| n.ends_with(".ffn_gate_up_exps.weight")) {
        gaps.push("fused gate/up expert banks (ffn_gate_up_exps)".into());
    }
    if moe_layers + dense_layers < layers {
        gaps.push(format!(
            "{} of {layers} layers have neither a dense nor an expert-bank FFN",
            layers - moe_layers - dense_layers
        ));
    }
    if !qwen4
        && (any_tensor(g, |n| n.contains(".hc_") || n.starts_with("output_hc_"))
            || arch_value(g, &arch, "hyper_connection.count").is_some())
    {
        let streams = g.arch_u64("hyper_connection.count").unwrap_or(0);
        gaps.push(format!(
            "hyper-connection residual streams ({streams} streams instead of one residual)"
        ));
    }
    if !qwen4 && any_tensor(g, |n| n.contains(".indexer.")) {
        let top_k = g.arch_u64("attention.indexer.top_k").unwrap_or(0);
        gaps.push(format!(
            "sparse-attention indexer on the full-attention layers (top-{top_k} keys)"
        ));
    }
    let ple_tensors = any_tensor(g, |n| {
        n.starts_with("per_layer_token_embd") || n.contains(".ple_")
    });
    if ple_tensors && !qwen4 {
        gaps.push(
            "per-layer n-gram embeddings (PLE table read lazily from disk, conv mixing)".into(),
        );
    }
    if qwen4
        && let Some(Value::Array(l)) = arch_value(g, &arch, "ple.layers")
        && l.len() > 1
    {
        gaps.push(format!("PLE on {} layers (one is supported)", l.len()));
    }
    if !qwen4
        && any_tensor(g, |n| {
            n.contains(".attn_qkv_gate.") || n.contains(".ssm_beta_alpha.")
        })
    {
        gaps.push("fused gated-delta projections (attn_qkv_gate, ssm_beta_alpha)".into());
    }
    let ssm_tensors = any_tensor(g, |n| n.contains(".ssm_"));
    if ssm_tensors
        && arch != "qwen35"
        && !qwen4
        && !gaps.iter().any(|g| g.starts_with("fused gated-delta"))
    {
        gaps.push(format!(
            "gated-delta (linear attention) layers outside the qwen35 and qwen4exp architectures ({arch})"
        ));
    }
    Compat {
        arch,
        layers,
        dense_layers,
        moe_layers,
        conversion,
        runtime_gaps: gaps,
    }
}

//! Stage 2 importer: extract one transformer layer's feed-forward
//! ("perceptron") block from an open-weights checkpoint, architecture-agnostic.
//!
//! The FFN layout is discovered from tensor names, not from per-model code:
//! * gated FFN: `blk.N.ffn_gate` + `blk.N.ffn_up` + `blk.N.ffn_down` (Llama,
//!   Qwen, Mistral, Gemma, ...)
//! * plain FFN: `blk.N.ffn_up` + `blk.N.ffn_down` (GPT-2/Falcon style)
//! * mixture of experts (Qwen3/3.5-MoE, Qwen4): a router `blk.N.ffn_gate_inp`
//!   and expert banks `blk.N.ffn_{gate,up,down}_exps` of shape
//!   `[inner, rows, experts]`, plus an optional shared expert
//!   `blk.N.ffn_{gate,up,down}_shexp` with a scalar gate
//!   `blk.N.ffn_gate_inp_shexp`. Each expert is an ordinary gated FFN, so the
//!   conversion method is unchanged: one expert becomes one knowledge mesh.
//!
//! The activation comes from metadata when the checkpoint declares it, otherwise
//! from the architecture family's documented default.

use crate::activation::Activation;
use crate::dense::{Dense, SwiGluMlp};
use crate::gguf::{Gguf, Value};
use crate::hc::{self, HcMixer};
use std::io;

pub struct ImportedFfn {
    pub arch: String,
    pub layer: usize,
    pub mlp: SwiGluMlp,
    pub activation: Activation,
    pub activation_name: String,
    /// The pre-FFN RMSNorm weight (used to build realistic layer inputs).
    pub norm: Option<Vec<f32>>,
    pub norm_eps: f32,
}

/// Documented FFN activation per architecture family (used only when the
/// checkpoint does not say). Gemma uses tanh-GELU; the Llama/Qwen/Mistral
/// families use SiLU (SwiGLU).
pub fn default_activation(arch: &str) -> (&'static str, Activation) {
    let a = arch.to_ascii_lowercase();
    if a.starts_with("gemma") {
        ("gelu_pytorch_tanh", Activation::GeluTanh)
    } else if a.starts_with("gpt2") || a.starts_with("falcon") || a.starts_with("bloom") {
        ("gelu", Activation::Gelu)
    } else {
        ("silu", Activation::Silu)
    }
}

fn dense(g: &mut Gguf, name: &str) -> io::Result<Dense> {
    let t = g
        .tensors
        .get(name)
        .cloned()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, name.to_string()))?;
    if t.dims.len() != 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: expected 2-D"),
        ));
    }
    let (inputs, outputs) = (t.dims[0] as usize, t.dims[1] as usize);
    let w = g.tensor_f32(name)?;
    let bias_name = name.replace(".weight", ".bias");
    let bias = if g.tensors.contains_key(&bias_name) {
        g.tensor_f32(&bias_name)?
    } else {
        vec![0.0; outputs]
    };
    Ok(Dense::new(inputs, outputs, w, bias))
}

/// Declared or family-default FFN activation of a checkpoint.
fn activation_of(g: &Gguf, arch: &str) -> (String, Activation) {
    let declared = g
        .meta(&format!("{arch}.feed_forward_activation"))
        .and_then(Value::as_str)
        .map(str::to_string);
    match declared
        .as_deref()
        .and_then(|n| Activation::from_name(n).map(|a| (n.to_string(), a)))
    {
        Some(x) => x,
        None => {
            let (n, a) = default_activation(arch);
            (n.to_string(), a)
        }
    }
}

/// Pre-FFN RMSNorm weight and epsilon of a layer. Qwen4 has no per-layer
/// FFN norm (its hyper-connection mixer normalises each residual stream), so
/// the weight is `None` there; [`ffn_input_proxy`] uses the mixer instead.
fn ffn_norm_of(g: &mut Gguf, arch: &str, layer: usize) -> io::Result<(Option<Vec<f32>>, f32)> {
    let p = format!("blk.{layer}.");
    let norm_name = ["post_attention_norm.weight", "ffn_norm.weight"]
        .iter()
        .map(|n| format!("{p}{n}"))
        .find(|n| g.tensors.contains_key(n));
    let norm = match norm_name {
        Some(n) => Some(g.tensor_f32(&n)?),
        None => None,
    };
    let eps = g
        .meta(&format!("{arch}.attention.layer_norm_rms_epsilon"))
        .and_then(Value::as_f64)
        .unwrap_or(1e-6) as f32;
    Ok((norm, eps))
}

pub fn import_ffn(g: &mut Gguf, layer: usize) -> io::Result<ImportedFfn> {
    let arch = g.architecture().unwrap_or("unknown").to_string();
    let p = format!("blk.{layer}.");
    let (name, activation) = activation_of(g, &arch);
    let gate_name = format!("{p}ffn_gate.weight");
    if !g.tensors.contains_key(&gate_name) {
        let hint = if moe_layout(g, layer).is_some() {
            "it is a mixture-of-experts layer: import one expert with import_expert"
        } else {
            "plain FFNs are converted in a later stage"
        };
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("layer {layer}: no {gate_name}; {hint}"),
        ));
    }
    let gate = dense(g, &gate_name)?;
    let up = dense(g, &format!("{p}ffn_up.weight"))?;
    let down = dense(g, &format!("{p}ffn_down.weight"))?;
    let (norm, norm_eps) = ffn_norm_of(g, &arch, layer)?;
    Ok(ImportedFfn {
        arch,
        layer,
        mlp: SwiGluMlp { gate, up, down },
        activation,
        activation_name: name,
        norm,
        norm_eps,
    })
}

/// Mixture-of-experts layout of one layer, read from its tensor shapes.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeLayout {
    /// Model (residual) width.
    pub model: usize,
    pub experts: usize,
    /// Experts chosen per token (`<arch>.expert_used_count`).
    pub experts_used: usize,
    /// Hidden width of one routed expert.
    pub expert_hidden: usize,
    /// Hidden width of the shared expert, if the layer has one.
    pub shared_hidden: Option<usize>,
    /// The shared expert's output is scaled by `sigmoid(gate_inp_shexp . x)`.
    pub shared_gated: bool,
}

impl MoeLayout {
    /// f32 values one routed expert's gate, up and down weights hold.
    pub fn expert_weights(&self) -> u64 {
        3 * self.model as u64 * self.expert_hidden as u64
    }

    /// f32 values of every expert of the layer (routed and shared): the
    /// size of the layer's knowledge meshes before neuron state.
    pub fn layer_weights(&self) -> u64 {
        self.experts as u64 * self.expert_weights()
            + self
                .shared_hidden
                .map_or(0, |h| 3 * self.model as u64 * h as u64)
    }

    /// Hidden units that compute for one token: the chosen experts plus
    /// the shared expert. This is the per-token spiking load of the layer.
    pub fn active_hidden(&self) -> usize {
        self.experts_used * self.expert_hidden + self.shared_hidden.unwrap_or(0)
    }
}

/// The layer's MoE layout, or `None` for a dense (or absent) FFN. Separate
/// gate/up banks are required; a fused `ffn_gate_up_exps` is reported by
/// [`import_block`] as unsupported.
pub fn moe_layout(g: &Gguf, layer: usize) -> Option<MoeLayout> {
    let p = format!("blk.{layer}.");
    let router = g.tensors.get(&format!("{p}ffn_gate_inp.weight"))?;
    let down = g.tensors.get(&format!("{p}ffn_down_exps.weight"))?;
    if router.dims.len() != 2 || down.dims.len() != 3 {
        return None;
    }
    let model = router.dims[0] as usize;
    let experts = router.dims[1] as usize;
    let expert_hidden = down.dims[0] as usize;
    let experts_used = g
        .arch_u64("expert_used_count")
        .map_or(experts.min(8), |v| v as usize);
    let shared_hidden = g
        .tensors
        .get(&format!("{p}ffn_down_shexp.weight"))
        .map(|t| t.dims[0] as usize);
    let shared_gated = g
        .tensors
        .contains_key(&format!("{p}ffn_gate_inp_shexp.weight"));
    Some(MoeLayout {
        model,
        experts,
        experts_used,
        expert_hidden,
        shared_hidden,
        shared_gated,
    })
}

/// Which feed-forward block of a layer to import.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnBlock {
    /// The layer's dense FFN.
    Dense,
    /// One routed expert of a mixture-of-experts layer.
    Expert(usize),
    /// The shared expert of a mixture-of-experts layer.
    Shared,
}

impl FfnBlock {
    /// Parse a CLI layer selector: `N` (dense), `N:E` (routed expert E) or
    /// `N:shared`.
    pub fn parse_selector(s: &str) -> Result<(usize, Self), String> {
        let (layer, block) = match s.split_once(':') {
            None => (s, None),
            Some((l, b)) => (l, Some(b)),
        };
        let layer = layer
            .parse()
            .map_err(|_| format!("invalid layer in {s:?}"))?;
        let block = match block {
            None => Self::Dense,
            Some("shared") => Self::Shared,
            Some(e) => Self::Expert(e.parse().map_err(|_| format!("invalid expert in {s:?}"))?),
        };
        Ok((layer, block))
    }

    /// Label used in mesh names: `layerN`, `layerN-expertE`, `layerN-shared`.
    pub fn label(&self, layer: usize) -> String {
        match self {
            Self::Dense => format!("layer{layer}"),
            Self::Expert(e) => format!("layer{layer}-expert{e}"),
            Self::Shared => format!("layer{layer}-shared"),
        }
    }
}

/// Read one expert's matrix from a 3-D bank `[inputs, outputs, experts]`
/// as a dense layer (no bias, like every MoE checkpoint we target).
fn expert_dense(g: &mut Gguf, name: &str, expert: usize) -> io::Result<Dense> {
    let t = g
        .tensors
        .get(name)
        .cloned()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, name.to_string()))?;
    if t.dims.len() != 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: expected a 3-D expert bank, found {:?}", t.dims),
        ));
    }
    let (inputs, outputs, experts) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
    if expert >= experts {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{name}: expert {expert} of {experts}"),
        ));
    }
    let w = g.tensor_row_range_f32(name, (expert * outputs) as u64, outputs as u64)?;
    Ok(Dense::new(inputs, outputs, w, vec![0.0; outputs]))
}

/// Import one routed expert or the shared expert of a MoE layer, or the
/// dense FFN for [`FfnBlock::Dense`]. Each is a gated FFN converted exactly
/// like a dense layer; routing stays with the caller (see [`route`]).
pub fn import_block(g: &mut Gguf, layer: usize, block: FfnBlock) -> io::Result<ImportedFfn> {
    let e = match block {
        FfnBlock::Dense => return import_ffn(g, layer),
        FfnBlock::Expert(e) => Some(e),
        FfnBlock::Shared => None,
    };
    let arch = g.architecture().unwrap_or("unknown").to_string();
    let p = format!("blk.{layer}.");
    let layout = moe_layout(g, layer).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("layer {layer} is not a mixture-of-experts layer"),
        )
    })?;
    let (name, activation) = activation_of(g, &arch);
    let mlp = match e {
        Some(e) => {
            if g.tensors
                .contains_key(&format!("{p}ffn_gate_up_exps.weight"))
            {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("layer {layer}: fused ffn_gate_up_exps banks are not split yet"),
                ));
            }
            SwiGluMlp {
                gate: expert_dense(g, &format!("{p}ffn_gate_exps.weight"), e)?,
                up: expert_dense(g, &format!("{p}ffn_up_exps.weight"), e)?,
                down: expert_dense(g, &format!("{p}ffn_down_exps.weight"), e)?,
            }
        }
        None => {
            if layout.shared_hidden.is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("layer {layer} has no shared expert"),
                ));
            }
            SwiGluMlp {
                gate: dense(g, &format!("{p}ffn_gate_shexp.weight"))?,
                up: dense(g, &format!("{p}ffn_up_shexp.weight"))?,
                down: dense(g, &format!("{p}ffn_down_shexp.weight"))?,
            }
        }
    };
    let (norm, norm_eps) = ffn_norm_of(g, &arch, layer)?;
    Ok(ImportedFfn {
        arch,
        layer,
        mlp,
        activation,
        activation_name: name,
        norm,
        norm_eps,
    })
}

/// A MoE layer's router (`ffn_gate_inp`: model width -> one logit per expert).
pub fn import_router(g: &mut Gguf, layer: usize) -> io::Result<Dense> {
    dense(g, &format!("blk.{layer}.ffn_gate_inp.weight"))
}

/// The `k` experts with the largest router logits, best first, with their
/// softmax weights renormalised over the chosen `k` (Qwen-MoE gating with
/// `norm_topk_prob`). The choice of experts does not depend on the gating
/// function, since softmax and sigmoid are both monotonic in the logit.
pub fn route(router: &Dense, x: &[f32], k: usize) -> Vec<(usize, f32)> {
    route_logits(&router.forward(x), k)
}

/// [`route`] on precomputed router logits.
pub fn route_logits(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    idx.truncate(k.min(logits.len()));
    let top = idx.first().map_or(0.0, |&i| logits[i]);
    let w: Vec<f32> = idx.iter().map(|&i| (logits[i] - top).exp()).collect();
    let sum: f32 = w.iter().sum();
    idx.into_iter().zip(w).map(|(i, v)| (i, v / sum)).collect()
}

/// How a layer's FFN input is formed from the residual stream. It turns a
/// token embedding into a proxy FFN input for calibration before captured
/// mid-network activations exist: the residual is taken to be the bare
/// embedding (attention and earlier layers contribute nothing), and the
/// layer's own pre-FFN transform is applied to it.
pub enum FfnInputProxy {
    /// One residual stream and a pre-FFN RMSNorm (absent weight: plain RMS).
    RmsNorm { weight: Option<Vec<f32>>, eps: f32 },
    /// Hyper-connection streams (Qwen4): the residual starts as `streams`
    /// copies of the embedding and the layer's `hc_ffn` mixer forms the
    /// FFN input, with its per-stream gammas and sigmoid stream gates.
    HyperConnection(Box<HcMixer>),
}

impl FfnInputProxy {
    pub fn apply(&self, embedding: &[f32]) -> Vec<f32> {
        match self {
            Self::RmsNorm { weight, eps } => rms_norm(embedding, weight.as_deref(), *eps),
            Self::HyperConnection(m) => m.mix(&hc::init(embedding, m.streams)).mixed,
        }
    }

    pub fn describe(&self) -> String {
        match self {
            Self::RmsNorm {
                weight: Some(_), ..
            } => "embedding, RMS-normalised with the layer's FFN norm".into(),
            Self::RmsNorm { weight: None, .. } => "embedding, plain RMS-normalised".into(),
            Self::HyperConnection(m) => format!(
                "embedding replicated over {} hyper-connection streams, mixed by the layer's hc_ffn mixer (rank {})",
                m.streams,
                m.rank()
            ),
        }
    }
}

/// The proxy FFN-input transform of `layer` (see [`FfnInputProxy`]).
pub fn ffn_input_proxy(g: &mut Gguf, layer: usize) -> io::Result<FfnInputProxy> {
    let arch = g.architecture().unwrap_or("unknown").to_string();
    let prefix = format!("blk.{layer}.hc_ffn");
    if g.tensors.contains_key(&format!("{prefix}_norm.weight")) {
        let streams = g.arch_u64("hyper_connection.count").ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{prefix}_norm without {arch}.hyper_connection.count"),
            )
        })? as usize;
        let (_, eps) = ffn_norm_of(g, &arch, layer)?;
        return Ok(FfnInputProxy::HyperConnection(Box::new(HcMixer::load(
            g, &prefix, streams, eps,
        )?)));
    }
    let (weight, eps) = ffn_norm_of(g, &arch, layer)?;
    Ok(FfnInputProxy::RmsNorm { weight, eps })
}

/// RMSNorm with a learned per-channel weight.
pub fn rms_norm(x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    match weight {
        Some(w) => x.iter().zip(w).map(|(v, g)| v * inv * g).collect(),
        None => x.iter().map(|v| v * inv).collect(),
    }
}

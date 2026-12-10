//! Stage 4: Evelyn's transformer runtime (pure Rust, from GGUF).
//!
//! It runs the standard dense decoder (Llama/Qwen3 family): token
//! embeddings, then per layer RMSNorm, Q/K/V projections, optional per-head
//! Q/K RMSNorm, rotary position embedding, grouped-query causal attention
//! with a KV cache, an output projection, and a feed-forward block. A final
//! norm and the language-model head follow. The Qwen3.5 hybrid replaces
//! three of every four attention layers with gated-delta linear attention.
//!
//! Qwen4 (`qwen4exp`) adds, all followed from llama.cpp b13141:
//! * hyper-connections ([`crate::hc`]): `hc` residual streams, mixed into
//!   each block's input and combined back, in place of the layer norms;
//! * mixture-of-experts FFNs ([`crate::moe`]) with a gated shared expert;
//!   the router stays here, and every expert can be an AARNN mesh
//!   ([`FfnBackend::block`]);
//! * QSA sparse attention on the full-attention layers ([`crate::qsa`]);
//! * PLE n-gram embeddings on one layer ([`crate::ple`]), read lazily;
//! * fused gated-delta projections (`attn_qkv_gate`, `ssm_beta_alpha`) and
//!   a sigmoid output gate in place of Qwen3.5's SiLU.
//!
//! Weights stay in their GGUF quantised form ([`QMatrix`]) and are
//! dequantised row by row inside a parallel matrix-vector product, so an
//! 8 B model needs about its file size in RAM rather than 32 GB of f32.
//! [`LoadOptions::mmap`] maps the file instead of reading it, which leaves
//! residency to the page cache (a 35 B mixture-of-experts model touches only
//! the experts its tokens route to).
//!
//! The feed-forward block is pluggable ([`FfnBackend`]). Any layer, or any
//! expert of a mixture-of-experts layer, can be served by AARNN instead of
//! the dense weights. That substitution is what Evelyn is for, and stage 4b
//! measures its effect on perplexity.

use crate::activation::Activation;
use crate::gguf::{Gguf, Value};
use crate::hc::{self, HcMixer};
use crate::import::FfnBlock;
use crate::moe::{ExpertBank, Moe, SharedExpert};
use crate::ple::{PleBlock, PleHash, PleState, PleTable};
pub use crate::qmatrix::QMatrix;
use crate::qsa::{Indexer, IndexerState};
use rayon::prelude::*;
use std::io;
use std::sync::Arc;

/// Model hyper-parameters read from GGUF metadata.
#[derive(Clone, Debug)]
pub struct Config {
    pub arch: String,
    pub layers: usize,
    pub dim: usize,
    /// Dense FFN width (`feed_forward_length`); 0 when every layer is a
    /// mixture of experts.
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_base: f32,
    pub rope_dim: usize,
    pub rope_interleaved: bool,
    pub eps: f32,
    pub vocab: usize,
    pub full_attention_interval: usize,
    pub ssm: Option<SsmConfig>,
    /// Hyper-connection residual streams; 0 for one plain residual.
    pub hc_streams: usize,
    /// Experts chosen per token in mixture-of-experts layers.
    pub experts_used: usize,
    /// End-of-sequence token from GGUF tokenizer metadata, when present.
    pub eos_token_id: Option<u32>,
}

/// Hyper-parameters for the gated-delta (linear-attention) blocks.
#[derive(Clone, Copy, Debug)]
pub struct SsmConfig {
    pub conv_kernel: usize,
    pub inner: usize,
    pub state: usize,
    pub groups: usize,
    pub value_heads: usize,
}

/// Reject token IDs from a tokenizer whose vocabulary does not match the
/// loaded GGUF. This keeps a model/tokenizer mismatch from becoming an index
/// panic during embedding lookup.
pub fn validate_token_ids(tokens: &[u32], vocab: usize) -> io::Result<()> {
    if let Some(id) = tokens.iter().find(|&&id| id as usize >= vocab) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "token ID {id} is outside model vocabulary ({vocab}); check that tokenizer and GGUF match"
            ),
        ));
    }
    Ok(())
}

/// Feed-forward provider: dense weights or AARNN regions.
pub trait FfnBackend: Send + Sync {
    /// The whole FFN of a dense layer for its normalised input `x`.
    fn ffn(&self, layer: usize, x: &[f32]) -> Vec<f32>;

    /// One block of a mixture-of-experts layer, a routed expert or the
    /// shared expert, before its routing weight or shared gate is applied;
    /// `None` has the runtime compute the block from the checkpoint weights.
    /// The router always stays with the runtime.
    fn block(&self, _layer: usize, _block: FfnBlock, _x: &[f32]) -> Option<Vec<f32>> {
        None
    }

    /// Every block one token needs from a mixture-of-experts layer (its
    /// routed experts, best first, then the shared expert), all for the same
    /// input `x`, in one call, so a remote backend can serve them in one
    /// exchange. One entry per block; `None`, a missing entry or a vector of
    /// the wrong width has the runtime compute that block from the
    /// checkpoint weights. The default asks [`FfnBackend::block`] for each.
    fn blocks(&self, layer: usize, blocks: &[FfnBlock], x: &[f32]) -> Vec<Option<Vec<f32>>> {
        blocks.iter().map(|&b| self.block(layer, b, x)).collect()
    }
}

/// Receives the named intermediate values of a step, named as llama.cpp's
/// graph callbacks name them (`hc_mixed`, `ffn_out`, `l_last`, ...), with
/// the layer index (`None` for model-level values). Used to check the
/// runtime against llama.cpp tensor by tensor.
pub type Trace<'a> = dyn FnMut(&str, Option<usize>, &[f32]) + 'a;

/// May overwrite a value just after it is traced and before the runtime
/// uses it: the block inputs (`hc_mixed`, attention then FFN), the layer
/// outputs (`l_last`, or `l_out` without hyper-connections) and the head
/// input (`result_norm`). Parity checks use it to feed each piece the
/// reference's own input, so each error is that piece's alone.
pub type Force<'a> = dyn FnMut(&str, Option<usize>, &mut [f32]) + 'a;

/// Rotary position embedding over the first `dim` values of each head.
#[derive(Clone, Copy, Debug)]
pub struct Rope {
    pub dim: usize,
    pub base: f32,
    /// Adjacent pairs `(x[2i], x[2i+1])` instead of split halves (NeoX).
    pub interleaved: bool,
}

impl Rope {
    /// No rotation.
    pub fn none() -> Self {
        Self {
            dim: 0,
            base: 10000.0,
            interleaved: false,
        }
    }

    pub fn apply(&self, v: &mut [f32], heads: usize, head_dim: usize, pos: usize) {
        if self.interleaved {
            rope_interleaved(v, heads, head_dim, self.dim, pos, self.base);
        } else {
            rope_neox(v, heads, head_dim, self.dim, pos, self.base);
        }
    }
}

enum Attention {
    Full {
        q: QMatrix,
        k: QMatrix,
        v: QMatrix,
        o: QMatrix,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        /// `q` packs `[query | gate]` per head; the output is gated by
        /// `sigmoid(gate)` before `o`.
        gated: bool,
        /// QSA: the attended cells are chosen by a lightning indexer.
        indexer: Option<Indexer>,
    },
    GatedDelta(GatedDelta),
}

/// Gate applied to the normalised gated-delta output.
#[derive(Clone, Copy, Debug, PartialEq)]
enum OutputGate {
    /// Qwen3.5: `silu(z)`.
    Silu,
    /// Qwen4: `sigmoid(z)`.
    Sigmoid,
}

struct GatedDelta {
    qkv: QMatrix,
    z: QMatrix,
    conv: Vec<f32>,
    alpha: QMatrix,
    beta: QMatrix,
    a: Vec<f32>,
    dt: Vec<f32>,
    norm: Vec<f32>,
    out: QMatrix,
    conv_kernel: usize,
    key_dim: usize,
    key_heads: usize,
    value_dim: usize,
    value_heads: usize,
    output_gate: OutputGate,
}

/// How a layer forms its block inputs from the residual.
enum Mixing {
    /// One residual, RMS-normalised before each block. Qwen3.5 calls the
    /// FFN norm `post_attention_norm`; other supported models `ffn_norm`.
    Norm { attn: Vec<f32>, ffn: Vec<f32> },
    /// Hyper-connection streams with a mixer before each block.
    Hc {
        attn: Box<HcMixer<QMatrix>>,
        ffn: Box<HcMixer<QMatrix>>,
    },
}

enum Ffn {
    Dense {
        gate: QMatrix,
        up: QMatrix,
        down: QMatrix,
    },
    Moe(Box<Moe>),
}

struct Layer {
    mixing: Mixing,
    attention: Attention,
    ffn: Ffn,
    ple: Option<PleBlock>,
}

/// What turns the last residual into the language-model head's input.
enum Head {
    Norm(Vec<f32>),
    /// Qwen4 has no output norm: the output hyper-connection mixer.
    Hc(HcMixer<QMatrix>),
}

struct PleInput {
    hash: PleHash,
    table: PleTable,
}

/// The loaded model (weights shared, cache per [`Session`]).
pub struct Model {
    pub cfg: Config,
    pub activation: Activation,
    embed: QMatrix,
    layers: Vec<Layer>,
    head: Head,
    lm_head: QMatrix,
    ple: Option<PleInput>,
}

/// How [`Model::load_with`] holds the weights.
#[derive(Clone, Copy, Debug, Default)]
pub struct LoadOptions {
    /// Map the checkpoint files instead of reading them into memory.
    pub mmap: bool,
    /// Round every product's input as llama.cpp's CPU backend does
    /// ([`crate::qmatrix::ggml_rounded_input`]) instead of using it in f32:
    /// for parity checks against llama.cpp, not for serving.
    pub ggml_numerics: bool,
}

/// Root-mean-square normalisation scaled by `w`.
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// An array (or single) unsigned metadata value.
fn meta_u64s(g: &Gguf, key: &str) -> Option<Vec<u64>> {
    match g.meta(key)? {
        Value::Array(v) => v.iter().map(Value::as_u64).collect(),
        v => v.as_u64().map(|x| vec![x]),
    }
}

fn meta_bools(g: &Gguf, key: &str) -> Option<Vec<bool>> {
    match g.meta(key)? {
        Value::Array(v) => v
            .iter()
            .map(|x| match x {
                Value::Bool(b) => Some(*b),
                other => other.as_u64().map(|n| n != 0),
            })
            .collect(),
        _ => None,
    }
}

/// Tensor access for loading: read into memory, or windows of a map.
struct Weights {
    g: Gguf,
    maps: Option<Vec<Arc<memmap2::Mmap>>>,
    ggml_numerics: bool,
}

impl Weights {
    fn has(&self, name: &str) -> bool {
        self.g.tensors.contains_key(name)
    }

    fn mat(&mut self, name: &str) -> io::Result<QMatrix> {
        let m = match &self.maps {
            Some(maps) => {
                let (t, start) = self.g.tensor_span(name)?;
                QMatrix::mapped(&t, maps[t.shard].clone(), start as usize)
            }
            None => {
                let (t, raw) = self.g.tensor_raw(name)?;
                QMatrix::from_raw(&t, raw)
            }
        }?;
        Ok(m.with_ggml_numerics(self.ggml_numerics))
    }

    fn opt_mat(&mut self, name: &str) -> io::Result<Option<QMatrix>> {
        if self.has(name) {
            self.mat(name).map(Some)
        } else {
            Ok(None)
        }
    }

    fn f32(&mut self, name: &str) -> io::Result<Vec<f32>> {
        self.g.tensor_f32(name)
    }

    fn opt_f32(&mut self, name: &str) -> io::Result<Option<Vec<f32>>> {
        if self.has(name) {
            self.f32(name).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Two matrices that read the same input: the fused `[a | b]` weight
    /// split after `a_rows`, or the separate `a` and `b`.
    fn pair(
        &mut self,
        fused: &str,
        a: &str,
        b: &str,
        a_rows: usize,
    ) -> io::Result<(QMatrix, QMatrix)> {
        if self.has(fused) {
            let m = self.mat(fused)?;
            if m.rows <= a_rows {
                return Err(invalid(format!(
                    "{fused}: {} rows, expected more than {a_rows}",
                    m.rows
                )));
            }
            Ok(m.split_rows(a_rows))
        } else {
            Ok((self.mat(a)?, self.mat(b)?))
        }
    }

    /// A hyper-connection mixer (`blk.N.hc_attn`, `blk.N.hc_ffn` or
    /// `output_hc`), from a fused `_down_inject` weight (down rows, then
    /// one injection row per stream) or separate `_down` and `_inject`.
    fn hc_mixer(
        &mut self,
        prefix: &str,
        streams: usize,
        eps: f32,
        injects: bool,
    ) -> io::Result<HcMixer<QMatrix>> {
        let norm = self.f32(&format!("{prefix}_norm.weight"))?;
        let up = self.mat(&format!("{prefix}_up.weight"))?;
        let fused = format!("{prefix}_down_inject.weight");
        let (down, inject) = if self.has(&fused) {
            let m = self.mat(&fused)?;
            let rank = m
                .rows
                .checked_sub(streams)
                .filter(|r| *r > 0)
                .ok_or_else(|| {
                    invalid(format!("{fused}: {} rows for {streams} streams", m.rows))
                })?;
            let (d, i) = m.split_rows(rank);
            (d, Some(i))
        } else {
            (
                self.mat(&format!("{prefix}_down.weight"))?,
                self.opt_mat(&format!("{prefix}_inject.weight"))?,
            )
        };
        if injects && inject.is_none() {
            return Err(invalid(format!("{prefix}: no injection weights")));
        }
        HcMixer::new(prefix, streams, norm, down, up, inject, eps)
    }
}

impl Model {
    /// Load a checkpoint into memory (see [`Model::load_with`]).
    pub fn load(path: &str) -> io::Result<Self> {
        Self::load_with(path, LoadOptions::default())
    }

    pub fn load_with(path: &str, opts: LoadOptions) -> io::Result<Self> {
        let g = Gguf::open(path)?;
        let compat = crate::compat::assess(&g);
        if !compat.runtime_ready() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "{path}: the Evelyn runtime cannot run architecture {} yet; missing: {}. \
                     Its FFN knowledge can still be converted (evelyn-export-mesh); \
                     see docs/ARCHITECTURE.md, Qwen4",
                    compat.arch,
                    compat.runtime_gaps.join("; ")
                ),
            ));
        }
        let arch = g.architecture().unwrap_or("llama").to_string();
        let need = |g: &Gguf, k: &str| {
            g.arch_u64(k).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("missing {arch}.{k}"))
            })
        };
        let dim = need(&g, "embedding_length")? as usize;
        let heads = need(&g, "attention.head_count")? as usize;
        let kv_heads = g
            .arch_u64("attention.head_count_kv")
            .or_else(|| {
                g.meta(&format!("{arch}.attention.head_count_kv"))
                    .and_then(|value| match value {
                        Value::Array(values) => values
                            .iter()
                            .filter_map(Value::as_u64)
                            .find(|&value| value > 0),
                        _ => None,
                    })
            })
            .unwrap_or(heads as u64) as usize;
        let head_dim = g
            .arch_u64("attention.key_length")
            .unwrap_or((dim / heads) as u64) as usize;
        let ssm = if arch == "qwen35" || arch == "qwen4exp" {
            Some(SsmConfig {
                conv_kernel: need(&g, "ssm.conv_kernel")? as usize,
                inner: need(&g, "ssm.inner_size")? as usize,
                state: need(&g, "ssm.state_size")? as usize,
                groups: need(&g, "ssm.group_count")? as usize,
                value_heads: need(&g, "ssm.time_step_rank")? as usize,
            })
        } else {
            None
        };
        let hc_streams = g.arch_u64("hyper_connection.count").unwrap_or(0) as usize;
        if hc_streams == 1 {
            return Err(invalid(format!(
                "{arch}.hyper_connection.count must be above 1"
            )));
        }
        let cfg = Config {
            // multi-token-prediction blocks follow the trunk; greedy decoding
            // does not use them
            layers: (need(&g, "block_count")? - g.arch_u64("nextn_predict_layers").unwrap_or(0))
                as usize,
            dim,
            ffn: g.arch_u64("feed_forward_length").unwrap_or(0) as usize,
            heads,
            kv_heads,
            head_dim,
            rope_base: g
                .meta(&format!("{arch}.rope.freq_base"))
                .and_then(Value::as_f64)
                .unwrap_or(10000.0) as f32,
            rope_dim: g
                .arch_u64("rope.dimension_count")
                .unwrap_or(head_dim as u64) as usize,
            rope_interleaved: matches!(
                g.meta(&format!("{arch}.rope.mrope_interleaved")),
                Some(Value::Bool(true))
            ),
            eps: g
                .meta(&format!("{arch}.attention.layer_norm_rms_epsilon"))
                .and_then(Value::as_f64)
                .unwrap_or(1e-6) as f32,
            full_attention_interval: g.arch_u64("full_attention_interval").unwrap_or(4) as usize,
            ssm,
            hc_streams,
            experts_used: g.arch_u64("expert_used_count").unwrap_or(0) as usize,
            vocab: g
                .tensors
                .get("token_embd.weight")
                .map_or(0, |t| t.dims[1] as usize),
            eos_token_id: g
                .meta("tokenizer.ggml.eos_token_id")
                .and_then(Value::as_u64)
                .and_then(|id| u32::try_from(id).ok()),
            arch: arch.clone(),
        };
        let recurrent = meta_bools(&g, &format!("{arch}.attention.recurrent_layers"));
        let compress = meta_u64s(&g, &format!("{arch}.attention.compress_ratios"));
        let ple_layers = meta_u64s(&g, &format!("{arch}.ple.layers")).unwrap_or_default();
        let weights_scale = g
            .meta(&format!("{arch}.expert_weights_scale"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0) as f32;
        let maps = if opts.mmap {
            Some(g.mmap_shards()?)
        } else {
            None
        };
        let mut w = Weights {
            g,
            maps,
            ggml_numerics: opts.ggml_numerics,
        };
        let embed = w.mat("token_embd.weight")?;

        let ple = if ple_layers.is_empty() {
            None
        } else {
            let key = |k: &str| format!("{arch}.ple.{k}");
            let one = |w: &Weights, k: &str| {
                w.g.meta(&key(k))
                    .and_then(Value::as_u64)
                    .ok_or_else(|| invalid(format!("missing {}", key(k))))
            };
            let list = |w: &Weights, k: &str| {
                meta_u64s(&w.g, &key(k)).ok_or_else(|| invalid(format!("missing {}", key(k))))
            };
            let hash = PleHash {
                ngram: one(&w, "ngram_size")? as usize,
                heads_per_ngram: one(&w, "heads_per_ngram")? as usize,
                multipliers: list(&w, "layer_multipliers")?,
                offsets: list(&w, "head_offsets")?,
                vocab_sizes: list(&w, "head_vocab_sizes")?,
                eos: u32::try_from(one(&w, "eos_token_id")?)
                    .map_err(|_| invalid(format!("{} out of range", key("eos_token_id"))))?,
            };
            if hash.ngram < 2
                || hash.multipliers.len() < hash.ngram
                || hash.offsets.len() < hash.heads()
                || hash.vocab_sizes.len() < hash.heads()
                || hash.vocab_sizes.iter().take(hash.heads()).any(|v| *v == 0)
            {
                return Err(invalid(format!("{arch}.ple hash constants are incomplete")));
            }
            let table = PleTable::open(&mut w.g)?;
            if let Some(max) = (0..hash.heads())
                .map(|h| hash.offsets[h] + hash.vocab_sizes[h])
                .max()
                .filter(|m| *m > table.rows)
            {
                return Err(invalid(format!(
                    "per_layer_token_embd has {} rows, the PLE heads need {max}",
                    table.rows
                )));
            }
            Some(PleInput { hash, table })
        };

        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("blk.{i}.");
            let has_gated_delta =
                w.has(&format!("{p}attn_qkv.weight")) || w.has(&format!("{p}attn_qkv_gate.weight"));
            if let Some(r) = &recurrent {
                if r.get(i) != Some(&has_gated_delta) {
                    return Err(invalid(format!(
                        "{p}attention type does not match {arch}.attention.recurrent_layers"
                    )));
                }
            } else if arch == "qwen35" && cfg.full_attention_interval > 0 {
                let expected_gated_delta = (i + 1) % cfg.full_attention_interval != 0;
                if has_gated_delta != expected_gated_delta {
                    return Err(invalid(format!(
                        "{p}attention type does not match qwen35.full_attention_interval={}",
                        cfg.full_attention_interval
                    )));
                }
            }
            let attention = if has_gated_delta {
                let s = cfg.ssm.ok_or_else(|| {
                    invalid("gated-delta tensors found without SSM architecture metadata".into())
                })?;
                let key_dim = s.state;
                let key_heads = s.groups;
                let value_heads = s.value_heads;
                if value_heads == 0 || s.inner % value_heads != 0 {
                    return Err(invalid(
                        "SSM inner size must divide evenly across value heads".into(),
                    ));
                }
                let value_dim = s.inner / value_heads;
                let conv_channels = 2 * key_dim * key_heads + value_dim * value_heads;
                let (qkv, z) = w.pair(
                    &format!("{p}attn_qkv_gate.weight"),
                    &format!("{p}attn_qkv.weight"),
                    &format!("{p}attn_gate.weight"),
                    conv_channels,
                )?;
                let (beta, alpha) = w.pair(
                    &format!("{p}ssm_beta_alpha.weight"),
                    &format!("{p}ssm_beta.weight"),
                    &format!("{p}ssm_alpha.weight"),
                    value_heads,
                )?;
                let conv = w.f32(&format!("{p}ssm_conv1d.weight"))?;
                let a = w.f32(&format!("{p}ssm_a"))?;
                let dt = match w.opt_f32(&format!("{p}ssm_dt.bias"))? {
                    Some(dt) => dt,
                    None => w.f32(&format!("{p}ssm_dt"))?,
                };
                let norm = w.f32(&format!("{p}ssm_norm.weight"))?;
                let out = w.mat(&format!("{p}ssm_out.weight"))?;
                if qkv.rows != conv_channels
                    || z.rows != value_dim * value_heads
                    || conv.len() != s.conv_kernel * conv_channels
                    || alpha.rows != value_heads
                    || beta.rows != value_heads
                    || a.len() != value_heads
                    || dt.len() != value_heads
                    || norm.len() != value_dim
                    || out.cols != value_dim * value_heads
                    || out.rows != dim
                {
                    return Err(invalid(format!(
                        "{p}gated-delta tensor shapes do not match the SSM metadata"
                    )));
                }
                Attention::GatedDelta(GatedDelta {
                    qkv,
                    z,
                    conv,
                    alpha,
                    beta,
                    a,
                    dt,
                    norm,
                    out,
                    conv_kernel: s.conv_kernel,
                    key_dim,
                    key_heads,
                    value_dim,
                    value_heads,
                    output_gate: if arch == "qwen4exp" {
                        OutputGate::Sigmoid
                    } else {
                        OutputGate::Silu
                    },
                })
            } else {
                let q = w.mat(&format!("{p}attn_q.weight"))?;
                let k = w.mat(&format!("{p}attn_k.weight"))?;
                let v = w.mat(&format!("{p}attn_v.weight"))?;
                let o = w.mat(&format!("{p}attn_output.weight"))?;
                let q_norm = w.opt_f32(&format!("{p}attn_q_norm.weight"))?;
                let k_norm = w.opt_f32(&format!("{p}attn_k_norm.weight"))?;
                let gated = q.rows == 2 * heads * head_dim;
                if !gated && q.rows != heads * head_dim {
                    return Err(invalid(format!(
                        "{p}attn_q has {} rows for {heads} heads of {head_dim}",
                        q.rows
                    )));
                }
                let indexer = if w.has(&format!("{p}indexer.k_proj.weight")) {
                    let kpool = compress
                        .as_ref()
                        .and_then(|c| c.get(i).copied())
                        .unwrap_or(0) as usize;
                    let ix_heads =
                        w.g.arch_u64("attention.indexer.head_count").unwrap_or(0) as usize;
                    let ix_dim = w.g.arch_u64("attention.indexer.key_length").unwrap_or(0) as usize;
                    let top_k = w.g.arch_u64("attention.indexer.top_k").unwrap_or(0) as usize;
                    if kpool < 2 || ix_heads == 0 || ix_dim == 0 || !top_k.is_multiple_of(kpool) {
                        return Err(invalid(format!(
                            "{p}indexer needs a compress ratio above 1 that divides the budget \
                             (ratio {kpool}, budget {top_k}, {ix_heads} heads of {ix_dim})"
                        )));
                    }
                    let ix = Indexer {
                        q_proj: w.mat(&format!("{p}indexer.q_proj.weight"))?,
                        k_proj: w.mat(&format!("{p}indexer.k_proj.weight"))?,
                        q_norm: w.f32(&format!("{p}indexer.q_norm.weight"))?,
                        k_norm: w.f32(&format!("{p}indexer.k_norm.weight"))?,
                        heads: ix_heads,
                        dim: ix_dim,
                        top_k,
                        kpool,
                    };
                    if ix.q_proj.rows != ix_heads * ix_dim
                        || ix.k_proj.rows != ix_dim
                        || ix.q_norm.len() != ix_dim
                        || ix.k_norm.len() != ix_dim
                    {
                        return Err(invalid(format!("{p}indexer shapes disagree")));
                    }
                    Some(ix)
                } else {
                    None
                };
                Attention::Full {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                    gated,
                    indexer,
                }
            };
            let mixing = if hc_streams > 0 {
                Mixing::Hc {
                    attn: Box::new(w.hc_mixer(
                        &format!("{p}hc_attn"),
                        hc_streams,
                        cfg.eps,
                        true,
                    )?),
                    ffn: Box::new(w.hc_mixer(&format!("{p}hc_ffn"), hc_streams, cfg.eps, true)?),
                }
            } else {
                let ffn_norm_name = if w.has(&format!("{p}post_attention_norm.weight")) {
                    format!("{p}post_attention_norm.weight")
                } else {
                    format!("{p}ffn_norm.weight")
                };
                Mixing::Norm {
                    attn: w.f32(&format!("{p}attn_norm.weight"))?,
                    ffn: w.f32(&ffn_norm_name)?,
                }
            };
            let ffn = if w.has(&format!("{p}ffn_gate_inp.weight")) {
                if w.has(&format!("{p}ffn_gate_up_exps.weight")) {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        format!("{p}ffn_gate_up_exps: fused expert banks are not split yet"),
                    ));
                }
                let router = w.mat(&format!("{p}ffn_gate_inp.weight"))?;
                let experts = router.rows;
                if cfg.experts_used == 0 || cfg.experts_used > experts || router.cols != dim {
                    return Err(invalid(format!(
                        "{p}ffn_gate_inp: {experts} experts of width {}, {} used per token",
                        router.cols, cfg.experts_used
                    )));
                }
                let bank = ExpertBank::new(
                    w.mat(&format!("{p}ffn_gate_exps.weight"))?,
                    w.mat(&format!("{p}ffn_up_exps.weight"))?,
                    w.mat(&format!("{p}ffn_down_exps.weight"))?,
                    experts,
                )?;
                let shared = match w.opt_mat(&format!("{p}ffn_down_shexp.weight"))? {
                    Some(down) => Some(SharedExpert {
                        gate: w.mat(&format!("{p}ffn_gate_shexp.weight"))?,
                        up: w.mat(&format!("{p}ffn_up_shexp.weight"))?,
                        down,
                        gate_inp: w.opt_f32(&format!("{p}ffn_gate_inp_shexp.weight"))?,
                    }),
                    None => None,
                };
                Ffn::Moe(Box::new(Moe {
                    router,
                    experts_used: cfg.experts_used,
                    bank,
                    shared,
                    weights_scale,
                }))
            } else {
                Ffn::Dense {
                    gate: w.mat(&format!("{p}ffn_gate.weight"))?,
                    up: w.mat(&format!("{p}ffn_up.weight"))?,
                    down: w.mat(&format!("{p}ffn_down.weight"))?,
                }
            };
            let ple_block = if ple_layers.contains(&(i as u64)) {
                let input = ple
                    .as_ref()
                    .expect("PLE constants load with the layer list");
                if hc_streams == 0 || !has_gated_delta {
                    return Err(invalid(format!(
                        "{p}PLE needs hyper-connections on a linear-attention layer"
                    )));
                }
                let kernel = w.g.arch_u64("ple.conv_kernel").unwrap_or(0) as usize;
                let conv_name = format!("{p}ple_conv1d.weight");
                let conv_type = w.g.tensors.get(&conv_name).map(|t| t.ggml_type);
                let block = PleBlock {
                    key: w.mat(&format!("{p}ple_key.weight"))?,
                    value: w.mat(&format!("{p}ple_value.weight"))?,
                    norm_key: w.f32(&format!("{p}ple_norm_key.weight"))?,
                    norm_query: w.f32(&format!("{p}ple_norm_query.weight"))?,
                    norm_conv: w.f32(&format!("{p}ple_norm_conv.weight"))?,
                    conv: w.f32(&conv_name)?,
                    kernel,
                    dilation: input.hash.ngram,
                    streams: hc_streams,
                    width: dim,
                    eps: cfg.eps,
                    conv_input: conv_type.filter(|&t| {
                        w.ggml_numerics
                            && matches!(t, crate::gguf::GGML_BF16 | crate::gguf::GGML_F16)
                    }),
                };
                let wide = hc_streams * dim;
                let emb = input.hash.heads() * input.table.dim;
                if kernel == 0
                    || block.key.rows != wide
                    || block.value.rows != dim
                    || block.key.cols != emb
                    || block.value.cols != emb
                    || block.norm_key.len() != wide
                    || block.norm_query.len() != wide
                    || block.norm_conv.len() != wide
                    || block.conv.len() != kernel * wide
                {
                    return Err(invalid(format!("{p}PLE shapes disagree")));
                }
                Some(block)
            } else {
                None
            };
            layers.push(Layer {
                mixing,
                attention,
                ffn,
                ple: ple_block,
            });
        }
        let head = if hc_streams > 0 {
            Head::Hc(w.hc_mixer("output_hc", hc_streams, cfg.eps, false)?)
        } else {
            Head::Norm(w.f32("output_norm.weight")?)
        };
        let lm_head = match w.opt_mat("output.weight")? {
            Some(m) => m,
            None => w.mat("token_embd.weight")?,
        };
        let activation = crate::import::default_activation(&arch).1;
        Ok(Self {
            cfg,
            activation,
            embed,
            layers,
            head,
            lm_head,
            ple,
        })
    }

    fn rope(&self) -> Rope {
        Rope {
            dim: self.cfg.rope_dim,
            base: self.cfg.rope_base,
            interleaved: self.cfg.rope_interleaved,
        }
    }

    /// Dense (weights-based) FFN of layer `i` for its normalised input: the
    /// reference path. A mixture-of-experts layer routes and runs its
    /// experts from the checkpoint weights.
    pub fn dense_ffn(&self, i: usize, x: &[f32]) -> Vec<f32> {
        match &self.layers[i].ffn {
            Ffn::Dense { gate, up, down } => {
                let (g, u) = rayon::join(|| gate.matvec(x), || up.matvec(x));
                let h: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(a, b)| self.activation.apply(*a) * b)
                    .collect();
                down.matvec(&h)
            }
            Ffn::Moe(moe) => self.moe_ffn(i, moe, x, None, &mut |_, _, _| {}).0,
        }
    }

    /// Normalised FFN input of layer `i` for residual `x` (what an AARNN
    /// region receives). With hyper-connections `x` is the stream residual
    /// and the input is the FFN mixer's output.
    pub fn ffn_input(&self, i: usize, x: &[f32]) -> Vec<f32> {
        match &self.layers[i].mixing {
            Mixing::Norm { ffn, .. } => rms_norm(x, ffn, self.cfg.eps),
            Mixing::Hc { ffn, .. } => ffn.mix(x).mixed,
        }
    }

    /// A mixture-of-experts layer: routing, the chosen experts and the
    /// shared expert. Blocks the backend serves come from it; the rest from
    /// the weights. Returns the output and the number of blocks computed
    /// from the weights.
    fn moe_ffn(
        &self,
        layer: usize,
        moe: &Moe,
        x: &[f32],
        backend: Option<&dyn FfnBackend>,
        trace: &mut Trace<'_>,
    ) -> (Vec<f32>, u64) {
        let act = self.activation;
        let r = moe.route(x);
        trace("ffn_moe_logits", Some(layer), &r.logits);
        trace("ffn_moe_probs", Some(layer), &r.probs);
        let chosen: Vec<f32> = r.chosen.iter().map(|&e| e as f32).collect();
        trace("ffn_moe_topk", Some(layer), &chosen);
        trace("ffn_moe_weights_norm", Some(layer), &r.weights);
        let mut wanted: Vec<FfnBlock> = r.chosen.iter().map(|&e| FfnBlock::Expert(e)).collect();
        if moe.shared.is_some() {
            wanted.push(FfnBlock::Shared);
        }
        let mut served = backend.map_or_else(Vec::new, |b| b.blocks(layer, &wanted, x));
        served.resize(wanted.len(), None);
        let dim = self.cfg.dim;
        let outs: Vec<(Vec<f32>, bool)> = wanted
            .par_iter()
            .zip(served.into_par_iter())
            .map(|(block, y)| match y {
                Some(y) if y.len() == dim => (y, false),
                _ => {
                    let y = match block {
                        FfnBlock::Expert(e) => moe.bank.expert(*e, x, act),
                        _ => moe
                            .shared
                            .as_ref()
                            .expect("the shared block is only asked for when present")
                            .forward(x, act),
                    };
                    (y, true)
                }
            })
            .collect();
        let from_weights = outs.iter().filter(|o| o.1).count() as u64;
        let k = r.chosen.len();
        let mut out = vec![0.0f32; dim];
        for ((y, _), w) in outs[..k].iter().zip(&r.weights) {
            for (o, v) in out.iter_mut().zip(y) {
                *o += v * w;
            }
        }
        trace("ffn_moe_out", Some(layer), &out);
        if let (Some(shared), Some((y, _))) = (&moe.shared, outs.get(k)) {
            let g = shared.gate_value(x);
            for (o, v) in out.iter_mut().zip(y) {
                *o += v * g;
            }
        }
        (out, from_weights)
    }
}

/// Uses the model's own dense FFN weights for every layer.
pub struct DenseFfn<'a>(pub &'a Model);

impl FfnBackend for DenseFfn<'_> {
    fn ffn(&self, layer: usize, x: &[f32]) -> Vec<f32> {
        self.0.dense_ffn(layer, x)
    }
}

/// Apply the split-half (NeoX) rotary layout used by Qwen3, Llama, and the
/// M-RoPE of Qwen3.5 and Qwen4 for text (equal positions in every section).
fn rope_neox(v: &mut [f32], heads: usize, hd: usize, rotary_dim: usize, pos: usize, base: f32) {
    let rotary_dim = rotary_dim.min(hd) & !1;
    let half = rotary_dim / 2;
    for h in 0..heads {
        let s = &mut v[h * hd..(h + 1) * hd];
        for i in 0..half {
            let theta = pos as f32 * base.powf(-2.0 * i as f32 / rotary_dim as f32);
            let (sin, cos) = theta.sin_cos();
            let (a, b) = (s[i], s[i + half]);
            s[i] = a * cos - b * sin;
            s[i + half] = a * sin + b * cos;
        }
    }
}

/// Apply adjacent-pair rotary positions (checkpoints that declare
/// `rope.mrope_interleaved`). Text-only requests have equal
/// temporal/height/width positions, so the sections reduce to one rotary
/// position over `rotary_dim`.
fn rope_interleaved(
    v: &mut [f32],
    heads: usize,
    hd: usize,
    rotary_dim: usize,
    pos: usize,
    base: f32,
) {
    let rotary_dim = rotary_dim.min(hd) & !1;
    for h in 0..heads {
        let s = &mut v[h * hd..(h + 1) * hd];
        for i in (0..rotary_dim).step_by(2) {
            let theta = pos as f32 * base.powf(-(i as f32) / rotary_dim as f32);
            let (sin, cos) = theta.sin_cos();
            let (a, b) = (s[i], s[i + 1]);
            s[i] = a * cos - b * sin;
            s[i + 1] = a * sin + b * cos;
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// One autoregressive gated-delta update. State is row-major [key, value].
fn gated_delta_step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
) -> Vec<f32> {
    let width = q.len();
    debug_assert_eq!(k.len(), width);
    debug_assert_eq!(state.len(), width * v.len());
    for value in 0..v.len() {
        for key in 0..width {
            state[key * v.len() + value] *= decay;
        }
    }
    let mut delta = vec![0.0; v.len()];
    for value in 0..v.len() {
        let predicted = (0..width)
            .map(|key| state[key * v.len() + value] * k[key])
            .sum::<f32>();
        delta[value] = (v[value] - predicted) * beta;
    }
    for key in 0..width {
        for value in 0..v.len() {
            state[key * v.len() + value] += k[key] * delta[value];
        }
    }
    (0..v.len())
        .map(|value| {
            (0..width)
                .map(|key| state[key * v.len() + value] * q[key])
                .sum::<f32>()
                / (width as f32).sqrt()
        })
        .collect()
}

struct GatedDeltaState {
    /// The last `kernel - 1` un-convolved Q/K/V projection rows.
    conv_history: Vec<f32>,
    /// One [key_dim, value_dim] recurrent matrix per value head.
    recurrent: Vec<f32>,
}

impl GatedDeltaState {
    fn new(attention: &GatedDelta) -> Self {
        let channels = 2 * attention.key_dim * attention.key_heads
            + attention.value_dim * attention.value_heads;
        Self {
            conv_history: vec![0.0; (attention.conv_kernel - 1) * channels],
            recurrent: vec![0.0; attention.value_heads * attention.key_dim * attention.value_dim],
        }
    }
}

/// One token through a gated-delta block. Returns the recurrent output
/// before the gated norm (llama.cpp's `attn_output` on these layers) and
/// the block output (`linear_attn_out`).
fn gated_delta_attention(
    attention: &GatedDelta,
    state: &mut GatedDeltaState,
    x: &[f32],
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let key_width = attention.key_dim * attention.key_heads;
    let value_width = attention.value_dim * attention.value_heads;
    let channels = 2 * key_width + value_width;
    let (projection, z) = rayon::join(|| attention.qkv.matvec(x), || attention.z.matvec(x));

    // ggml_ssm_conv consumes the previous kernel-1 projections followed by
    // this token, then applies one depthwise causal convolution per channel.
    let history_len = state.conv_history.len();
    let mut conv_input = Vec::with_capacity(history_len + channels);
    conv_input.extend_from_slice(&state.conv_history);
    conv_input.extend_from_slice(&projection);
    let mut conv_output = vec![0.0; channels];
    for channel in 0..channels {
        let mut sum = 0.0;
        for tap in 0..attention.conv_kernel {
            sum += conv_input[tap * channels + channel]
                * attention.conv[channel * attention.conv_kernel + tap];
        }
        conv_output[channel] = silu(sum);
    }
    if history_len > 0 {
        state
            .conv_history
            .copy_from_slice(&conv_input[conv_input.len() - history_len..]);
    }

    let alpha = attention.alpha.matvec(x);
    let beta = attention.beta.matvec(x);
    let mut output = vec![0.0; value_width];
    for head in 0..attention.value_heads {
        let key_head = head % attention.key_heads;
        let mut q =
            conv_output[key_head * attention.key_dim..(key_head + 1) * attention.key_dim].to_vec();
        let mut k = conv_output[key_width + key_head * attention.key_dim
            ..key_width + (key_head + 1) * attention.key_dim]
            .to_vec();
        let v = &conv_output[2 * key_width + head * attention.value_dim
            ..2 * key_width + (head + 1) * attention.value_dim];
        let q_norm = (q.iter().map(|value| value * value).sum::<f32>() + eps).sqrt();
        let k_norm = (k.iter().map(|value| value * value).sum::<f32>() + eps).sqrt();
        q.iter_mut().for_each(|value| *value /= q_norm);
        k.iter_mut().for_each(|value| *value /= k_norm);
        let decay = (softplus(alpha[head] + attention.dt[head]) * attention.a[head]).exp();
        let beta = sigmoid(beta[head]);
        let state_start = head * attention.key_dim * attention.value_dim;
        let state_end = state_start + attention.key_dim * attention.value_dim;
        let head_output = gated_delta_step(
            &mut state.recurrent[state_start..state_end],
            &q,
            &k,
            v,
            decay,
            beta,
        );
        output[head * attention.value_dim..(head + 1) * attention.value_dim]
            .copy_from_slice(&head_output);
    }
    let core = output.clone();

    // Per-head RMSNorm and the projected output gate after the recurrent
    // update (SiLU in Qwen3.5, sigmoid in Qwen4), then the projection of the
    // concatenated value heads to the model width.
    for head in 0..attention.value_heads {
        let start = head * attention.value_dim;
        let end = start + attention.value_dim;
        let normalized = rms_norm(&output[start..end], &attention.norm, eps);
        for ((dst, value), gate) in output[start..end]
            .iter_mut()
            .zip(normalized)
            .zip(&z[start..end])
        {
            *dst = value
                * match attention.output_gate {
                    OutputGate::Silu => silu(*gate),
                    OutputGate::Sigmoid => sigmoid(*gate),
                };
        }
    }
    (core, attention.out.matvec(&output))
}

/// One decoding session over a shared [`Model`], with attention KV,
/// gated-delta, indexer and PLE state kept per request.
pub struct Session<'m> {
    model: &'m Model,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    gated_delta_state: Vec<Option<GatedDeltaState>>,
    indexer_state: Vec<Option<IndexerState>>,
    ple_state: Vec<Option<PleState>>,
    /// The tokens fed so far, most recent last (the PLE n-gram context).
    recent: Vec<u32>,
    pub pos: usize,
    /// Per layer, mixture-of-experts blocks computed from the checkpoint
    /// weights because the backend did not serve them.
    pub blocks_from_weights: Vec<u64>,
    /// Set once a step ran only the first layers ([`Session::step_prefix`]):
    /// the later layers have missed tokens, so full steps are refused.
    prefix_only: bool,
}

impl<'m> Session<'m> {
    pub fn new(model: &'m Model) -> Self {
        let n = model.cfg.layers;
        Self {
            model,
            k_cache: vec![Vec::new(); n],
            v_cache: vec![Vec::new(); n],
            gated_delta_state: model
                .layers
                .iter()
                .map(|layer| match &layer.attention {
                    Attention::GatedDelta(attention) => Some(GatedDeltaState::new(attention)),
                    Attention::Full { .. } => None,
                })
                .collect(),
            indexer_state: model
                .layers
                .iter()
                .map(|layer| match &layer.attention {
                    Attention::Full {
                        indexer: Some(_), ..
                    } => Some(IndexerState::default()),
                    _ => None,
                })
                .collect(),
            ple_state: model
                .layers
                .iter()
                .map(|layer| layer.ple.as_ref().map(PleBlock::new_state))
                .collect(),
            recent: Vec::new(),
            pos: 0,
            blocks_from_weights: vec![0; n],
            prefix_only: false,
        }
    }
}

/// Full (softmax) attention of one token. `cells` limits the positions it
/// reads (QSA); `None` reads every position so far. Returns the attention
/// output before the output gate (`attn_pregate`) and the block output.
#[allow(clippy::too_many_arguments)]
fn full_attention(
    layer: &Layer,
    xn: &[f32],
    c: &Config,
    rope: &Rope,
    pos: usize,
    k_cache: &mut Vec<f32>,
    v_cache: &mut Vec<f32>,
    cells: Option<&[usize]>,
) -> (Vec<f32>, Vec<f32>) {
    let Attention::Full {
        q,
        k,
        v,
        o,
        q_norm,
        k_norm,
        gated,
        ..
    } = &layer.attention
    else {
        unreachable!("full_attention called for a gated-delta layer")
    };
    let (projected_q, (mut kv, vv)) = rayon::join(
        || q.matvec(xn),
        || rayon::join(|| k.matvec(xn), || v.matvec(xn)),
    );
    let query_width = c.heads * c.head_dim;
    let mut qv = Vec::with_capacity(query_width);
    let mut query_gate = Vec::with_capacity(if *gated { query_width } else { 0 });
    if *gated {
        for head in 0..c.heads {
            let start = head * c.head_dim * 2;
            qv.extend_from_slice(&projected_q[start..start + c.head_dim]);
            query_gate.extend_from_slice(&projected_q[start + c.head_dim..start + c.head_dim * 2]);
        }
    } else {
        qv = projected_q;
    }
    let kv_heads = k.rows / c.head_dim;
    let group = c.heads / kv_heads;
    if let Some(weights) = q_norm {
        for head in 0..c.heads {
            let start = head * c.head_dim;
            let normalized = rms_norm(&qv[start..start + c.head_dim], weights, c.eps);
            qv[start..start + c.head_dim].copy_from_slice(&normalized);
        }
    }
    if let Some(weights) = k_norm {
        for head in 0..kv_heads {
            let start = head * c.head_dim;
            let normalized = rms_norm(&kv[start..start + c.head_dim], weights, c.eps);
            kv[start..start + c.head_dim].copy_from_slice(&normalized);
        }
    }
    rope.apply(&mut qv, c.heads, c.head_dim, pos);
    rope.apply(&mut kv, kv_heads, c.head_dim, pos);
    k_cache.extend_from_slice(&kv);
    v_cache.extend_from_slice(&vv);
    let all: Vec<usize>;
    let cells = match cells {
        Some(cells) => cells,
        None => {
            all = (0..=pos).collect();
            &all
        }
    };
    let kv_width = kv_heads * c.head_dim;
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let pregate: Vec<f32> = (0..c.heads)
        .into_par_iter()
        .flat_map_iter(|head| {
            let kv_head = head / group;
            let qh = &qv[head * c.head_dim..(head + 1) * c.head_dim];
            let mut scores: Vec<f32> = cells
                .iter()
                .map(|&position| {
                    let kp = &k_cache[position * kv_width + kv_head * c.head_dim
                        ..position * kv_width + (kv_head + 1) * c.head_dim];
                    crate::dense::dot(qh, kp) * scale
                })
                .collect();
            let maximum = scores.iter().copied().fold(f32::MIN, f32::max);
            let mut sum = 0.0;
            for score in &mut scores {
                *score = (*score - maximum).exp();
                sum += *score;
            }
            let mut out = vec![0.0f32; c.head_dim];
            for (&position, weight) in cells.iter().zip(&scores) {
                let vp = &v_cache[position * kv_width + kv_head * c.head_dim
                    ..position * kv_width + (kv_head + 1) * c.head_dim];
                for (value, vv) in out.iter_mut().zip(vp) {
                    *value += weight / sum * vv;
                }
            }
            out
        })
        .collect();
    let mut att = pregate.clone();
    if *gated {
        for (value, gate) in att.iter_mut().zip(&query_gate) {
            *value *= sigmoid(*gate);
        }
    }
    (pregate, o.matvec(&att))
}

impl<'m> Session<'m> {
    /// Feed one token; returns next-token logits. `ffn` serves every
    /// feed-forward block (dense, AARNN, or a mix).
    pub fn step(&mut self, token: u32, ffn: &dyn FfnBackend) -> io::Result<Vec<f32>> {
        self.step_traced(token, ffn, &mut |_, _, _| {})
    }

    /// [`Session::step`], reporting named intermediate values to `trace`.
    pub fn step_traced(
        &mut self,
        token: u32,
        ffn: &dyn FfnBackend,
        trace: &mut Trace<'_>,
    ) -> io::Result<Vec<f32>> {
        self.step_forced(token, ffn, trace, &mut |_, _, _| {})
    }

    /// [`Session::step_traced`], letting `force` replace the block inputs,
    /// layer outputs and head input (see [`Force`]).
    pub fn step_forced(
        &mut self,
        token: u32,
        ffn: &dyn FfnBackend,
        trace: &mut Trace<'_>,
        force: &mut Force<'_>,
    ) -> io::Result<Vec<f32>> {
        if self.prefix_only {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "this session ran only the first layers (step_prefix); start a new one",
            ));
        }
        let layers = self.model.layers.len();
        let logits = self.step_layers(token, ffn, trace, force, layers)?;
        Ok(logits.expect("a step through every layer ends at the head"))
    }

    /// Feed one token through the first `layers` layers only, without the
    /// output head. A layer's inputs depend only on the layers before it, so
    /// this captures early layers' real activations (with `ffn` or `trace`)
    /// at a fraction of the cost. The session can then take only further
    /// prefix steps.
    pub fn step_prefix(
        &mut self,
        token: u32,
        ffn: &dyn FfnBackend,
        trace: &mut Trace<'_>,
        layers: usize,
    ) -> io::Result<()> {
        let layers = layers.min(self.model.layers.len());
        if layers < self.model.layers.len() {
            self.prefix_only = true;
        }
        self.step_layers(token, ffn, trace, &mut |_, _, _| {}, layers)?;
        Ok(())
    }

    /// One step through the first `layers` layers; the logits when that is
    /// every layer.
    fn step_layers(
        &mut self,
        token: u32,
        ffn: &dyn FfnBackend,
        trace: &mut Trace<'_>,
        force: &mut Force<'_>,
        layers: usize,
    ) -> io::Result<Option<Vec<f32>>> {
        let model = self.model;
        let c = &model.cfg;
        validate_token_ids(&[token], c.vocab)?;
        let full = layers >= model.layers.len();
        let embedding = model.embed.row(token as usize)?;
        let ple_embedding = match &model.ple {
            Some(p) => {
                let prev: Vec<Option<u32>> = (1..p.hash.ngram)
                    .map(|s| self.recent.len().checked_sub(s).map(|i| self.recent[i]))
                    .collect();
                let emb = p.table.embedding(&p.hash.rows(token, &prev))?;
                trace("ple_embd", None, &emb);
                Some(emb)
            }
            None => None,
        };
        let logits = if c.hc_streams > 0 {
            let mut res = hc::init(&embedding, c.hc_streams);
            for (li, layer) in model.layers.iter().enumerate().take(layers) {
                let Mixing::Hc { attn, ffn: ffn_mix } = &layer.mixing else {
                    unreachable!("hyper-connection model with a plain layer")
                };
                if let Some(ple) = &layer.ple {
                    let emb = ple_embedding
                        .as_deref()
                        .expect("PLE layers come with a PLE table");
                    let state = self.ple_state[li].as_mut().expect("PLE state");
                    let s = ple.apply(emb, &mut res, state);
                    trace("ple_gate", Some(li), &s.gate);
                    trace("ple_gated_value", Some(li), &s.gated);
                    trace("ple_conv_out", Some(li), &s.conv);
                }
                let mut mix = attn.mix(&res);
                let inject = mix.inject.expect("block mixers inject");
                trace("hc_inject", Some(li), &inject);
                trace("hc_mixed", Some(li), &mix.mixed);
                force("hc_mixed", Some(li), &mut mix.mixed);
                let out = self.attention(li, layer, &mix.mixed, trace);
                hc::combine(&mut res, &out, &inject);
                let mut mix = ffn_mix.mix(&res);
                let inject = mix.inject.expect("block mixers inject");
                trace("hc_inject", Some(li), &inject);
                trace("hc_mixed", Some(li), &mix.mixed);
                force("hc_mixed", Some(li), &mut mix.mixed);
                let y = self.feed_forward(li, layer, &mix.mixed, ffn, trace);
                hc::combine(&mut res, &y, &inject);
                trace("l_last", Some(li), &res);
                force("l_last", Some(li), &mut res);
            }
            full.then(|| {
                let Head::Hc(head) = &model.head else {
                    unreachable!("hyper-connection model without an output mixer")
                };
                let mut h = hc::head(head, &res);
                trace("result_norm", None, &h);
                force("result_norm", None, &mut h);
                model.lm_head.matvec(&h)
            })
        } else {
            let mut x = embedding;
            for (li, layer) in model.layers.iter().enumerate().take(layers) {
                let Mixing::Norm {
                    attn: attn_norm,
                    ffn: ffn_norm,
                } = &layer.mixing
                else {
                    unreachable!("plain model with a hyper-connection layer")
                };
                let normalized = rms_norm(&x, attn_norm, c.eps);
                let out = self.attention(li, layer, &normalized, trace);
                for (residual, output) in x.iter_mut().zip(out) {
                    *residual += output;
                }
                let ffn_input = rms_norm(&x, ffn_norm, c.eps);
                let y = self.feed_forward(li, layer, &ffn_input, ffn, trace);
                for (residual, output) in x.iter_mut().zip(y) {
                    *residual += output;
                }
                trace("l_out", Some(li), &x);
                force("l_out", Some(li), &mut x);
            }
            full.then(|| {
                let Head::Norm(out_norm) = &model.head else {
                    unreachable!("plain model with an output mixer")
                };
                let mut h = rms_norm(&x, out_norm, c.eps);
                trace("result_norm", None, &h);
                force("result_norm", None, &mut h);
                model.lm_head.matvec(&h)
            })
        };
        self.recent.push(token);
        if self.recent.len() > 16 {
            self.recent.drain(..self.recent.len() - 8);
        }
        self.pos += 1;
        Ok(logits)
    }

    /// The token mixer of layer `li` for its block input `x`.
    fn attention(
        &mut self,
        li: usize,
        layer: &Layer,
        x: &[f32],
        trace: &mut Trace<'_>,
    ) -> Vec<f32> {
        let model = self.model;
        let c = &model.cfg;
        match &layer.attention {
            Attention::Full { indexer, .. } => {
                let rope = model.rope();
                let cells = indexer.as_ref().map(|ix| {
                    let state = self.indexer_state[li].as_mut().expect("indexer state");
                    let s = ix.select(state, x, self.pos, &rope, c.eps);
                    trace("indexer_k_raw", Some(li), &s.k_raw);
                    if let Some(k) = &s.pooled_new {
                        trace("indexer_pool_k_new", Some(li), k);
                    }
                    trace("indexer_q", Some(li), &s.q);
                    trace("indexer_score", Some(li), &s.scores);
                    let pools: Vec<f32> = s.pools.iter().map(|&p| p as f32).collect();
                    trace("indexer_top_k", Some(li), &pools);
                    s.cells
                });
                let (pregate, out) = full_attention(
                    layer,
                    x,
                    c,
                    &rope,
                    self.pos,
                    &mut self.k_cache[li],
                    &mut self.v_cache[li],
                    cells.as_deref(),
                );
                trace("attn_pregate", Some(li), &pregate);
                trace("attn_output", Some(li), &out);
                out
            }
            Attention::GatedDelta(attention) => {
                let state = self.gated_delta_state[li]
                    .as_mut()
                    .expect("gated-delta session state missing");
                let (core, out) = gated_delta_attention(attention, state, x, c.eps);
                trace("attn_output", Some(li), &core);
                trace("linear_attn_out", Some(li), &out);
                out
            }
        }
    }

    /// The feed-forward block of layer `li` for its block input `x`.
    fn feed_forward(
        &mut self,
        li: usize,
        layer: &Layer,
        x: &[f32],
        backend: &dyn FfnBackend,
        trace: &mut Trace<'_>,
    ) -> Vec<f32> {
        let y = match &layer.ffn {
            Ffn::Dense { .. } => backend.ffn(li, x),
            Ffn::Moe(moe) => {
                let (y, from_weights) = self.model.moe_ffn(li, moe, x, Some(backend), trace);
                self.blocks_from_weights[li] += from_weights;
                y
            }
        };
        trace("ffn_out", Some(li), &y);
        y
    }
}

/// Index of the largest logit.
pub fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .fold(
            (0, f32::MIN),
            |b, (i, x)| if *x > b.1 { (i, *x) } else { b },
        )
        .0 as u32
}

/// Log-probability of `target` under `logits` (numerically stable).
pub fn log_prob(logits: &[f32], target: u32) -> f32 {
    let mx = logits.iter().cloned().fold(f32::MIN, f32::max);
    let lse = mx + logits.iter().map(|l| (l - mx).exp()).sum::<f32>().ln();
    logits[target as usize] - lse
}

#[cfg(test)]
mod token_validation_tests {
    use super::{QMatrix, gated_delta_step, rope_interleaved, validate_token_ids};
    use std::io;

    #[test]
    fn accepts_ids_inside_the_vocabulary() {
        assert!(validate_token_ids(&[0, 17, 99], 100).is_ok());
    }

    #[test]
    fn rejects_a_token_from_a_different_vocabulary() {
        let error = validate_token_ids(&[17, 100], 100).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(error.to_string().contains("tokenizer and GGUF match"));
    }

    #[test]
    fn embedding_row_bounds_are_reported_as_an_error() {
        let matrix = QMatrix::from_f32(1, 1, &[1.0]);
        assert_eq!(
            matrix.row(1).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }

    #[test]
    fn gated_delta_updates_state_before_query_readout() {
        let mut state = vec![0.0; 4];
        let out = gated_delta_step(&mut state, &[1.0, 0.0], &[1.0, 0.0], &[2.0, -4.0], 1.0, 1.0);
        let scale = 1.0 / 2.0f32.sqrt();
        assert!((out[0] - 2.0 * scale).abs() < 1e-6);
        assert!((out[1] + 4.0 * scale).abs() < 1e-6);
        assert_eq!(state, vec![2.0, -4.0, 0.0, 0.0]);
    }

    #[test]
    fn interleaved_rope_leaves_non_rotary_dimensions_untouched() {
        let mut values = vec![1.0, 0.0, 3.0, 4.0];
        rope_interleaved(&mut values, 1, 4, 2, 1, 10000.0);
        assert!((values[0] - 1.0f32.cos()).abs() < 1e-6);
        assert!((values[1] - 1.0f32.sin()).abs() < 1e-6);
        assert_eq!(&values[2..], &[3.0, 4.0]);
    }
}

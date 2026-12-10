//! PLE: Qwen4's per-layer n-gram embeddings.
//!
//! One layer (a linear-attention layer; layer 1 in Qwen4-35B-A3B) adds
//! hashed n-gram features of the token stream to every hyper-connection
//! stream before its token mixer:
//!
//! 1. **Hash.** For each token, the context is the token and its
//!    `ngram - 1` predecessors. A predecessor before the start of the
//!    sequence, or an end-of-sequence token, cuts the window: it and every
//!    earlier position read as EOS (the token's own EOS does not cut). For
//!    each n-gram length `n = 2..=ngram`, `mixed = XOR_j<n (ctx[j] * m[j])`
//!    (64-bit wrapping) and head `h` of that length reads table row
//!    `mixed % vocab[h] + offset[h]`.
//! 2. **Lazy table.** The table is far too large to hold (about 11 GiB of
//!    IQ4_NL in Qwen4-35B-A3B), so each token reads only its rows from the
//!    file. The rows, concatenated, are the token's PLE embedding.
//! 3. **Gate.** `key = ple_key · emb` (one key per stream) and
//!    `value = ple_value · emb`. Key and residual streams are RMS-normalised
//!    per stream (`ple_norm_key`, `ple_norm_query`); per stream
//!    `s = key · query / sqrt(width)` and the gate is
//!    `sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`. Each stream gets
//!    `gated = value * gate`.
//! 4. **Conv.** `gated` is RMS-normalised per stream (`ple_norm_conv`) and
//!    passed through a depthwise causal convolution over time, kernel `K`,
//!    dilated by the n-gram size (history `(K - 1) * ngram` tokens), then
//!    SiLU.
//!
//! The residual becomes `residual + gated + conv`. This follows
//! `llm_graph_input_qwen4exp_ple::set_input`, `build_inp_ple` and
//! `build_ple` in llama.cpp b13141 (`src/models/qwen4exp.cpp`).

use crate::gguf::{Gguf, dequantize, type_bytes};
use crate::qmatrix::QMatrix;
use crate::runtime::rms_norm;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// The n-gram hash constants (`<arch>.ple.*` metadata).
#[derive(Clone, Debug, PartialEq)]
pub struct PleHash {
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub multipliers: Vec<u64>,
    pub offsets: Vec<u64>,
    pub vocab_sizes: Vec<u64>,
    pub eos: u32,
}

impl PleHash {
    /// Number of table rows per token.
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Table rows for `token`, given its predecessors most recent first
    /// (`None` before the start of the sequence).
    pub fn rows(&self, token: u32, prev: &[Option<u32>]) -> Vec<u64> {
        let mut ctx = vec![token as u64; self.ngram];
        let mut cut = false;
        for (s, c) in ctx.iter_mut().enumerate().skip(1) {
            let t = if cut {
                None
            } else {
                prev.get(s - 1).copied().flatten()
            };
            cut = cut || t.is_none_or(|t| t == self.eos);
            *c = if cut {
                self.eos as u64
            } else {
                t.unwrap() as u64
            };
        }
        let mut rows = Vec::with_capacity(self.heads());
        for n in 2..=self.ngram {
            let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
            for (c, m) in ctx[1..n].iter().zip(&self.multipliers[1..n]) {
                mixed ^= c.wrapping_mul(*m);
            }
            let base = (n - 2) * self.heads_per_ngram;
            for h in base..base + self.heads_per_ngram {
                rows.push(mixed % self.vocab_sizes[h] + self.offsets[h]);
            }
        }
        rows
    }
}

/// The PLE table, read row by row from the checkpoint file on demand.
#[derive(Debug)]
pub struct PleTable {
    file: File,
    start: u64,
    ggml_type: u32,
    row_bytes: usize,
    /// Values per row (`embedding_length_per_layer_input`).
    pub dim: usize,
    pub rows: u64,
    /// Per-table scale (`per_layer_token_embd.scale`, FP8 tables only).
    pub scale: Option<f32>,
}

impl PleTable {
    pub fn open(g: &mut Gguf) -> io::Result<Self> {
        let name = "per_layer_token_embd.weight";
        let (t, start) = g.tensor_span(name)?;
        if t.dims.len() != 2 {
            return Err(invalid(format!("{name}: expected 2-D, found {:?}", t.dims)));
        }
        let dim = t.dims[0] as usize;
        let scale = if g.tensors.contains_key("per_layer_token_embd.scale") {
            Some(g.tensor_f32("per_layer_token_embd.scale")?[0])
        } else {
            None
        };
        Ok(Self {
            file: g.shard_file(t.shard)?,
            start,
            ggml_type: t.ggml_type,
            row_bytes: type_bytes(t.ggml_type, dim)?,
            dim,
            rows: t.dims[1],
            scale,
        })
    }

    /// The concatenation of `rows`.
    pub fn embedding(&self, rows: &[u64]) -> io::Result<Vec<f32>> {
        let mut out = Vec::with_capacity(rows.len() * self.dim);
        let mut raw = vec![0u8; self.row_bytes];
        for &r in rows {
            if r >= self.rows {
                return Err(invalid(format!("PLE row {r} of {}", self.rows)));
            }
            self.file
                .read_exact_at(&mut raw, self.start + r * self.row_bytes as u64)?;
            let mut v = dequantize(self.ggml_type, &raw, self.dim)?;
            if let Some(s) = self.scale {
                v.iter_mut().for_each(|x| *x *= s);
            }
            out.extend(v);
        }
        Ok(out)
    }
}

/// The PLE weights of its layer.
#[derive(Clone, Debug)]
pub struct PleBlock {
    pub key: QMatrix,
    pub value: QMatrix,
    /// `[streams][width]` gammas.
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// Depthwise kernel, `[streams * width][kernel]`.
    pub conv: Vec<f32>,
    pub kernel: usize,
    pub dilation: usize,
    pub streams: usize,
    pub width: usize,
    pub eps: f32,
    /// ggml numerics: llama.cpp runs the convolution as a product with the
    /// stored (BF16) kernel, so it rounds each input window to that type
    /// first ([`crate::qmatrix::ggml_rounded_input`]). `None` keeps f32.
    pub conv_input: Option<u32>,
}

/// The convolution history of one session: the last `(kernel - 1) *
/// dilation` normalised rows, oldest first.
#[derive(Clone, Debug)]
pub struct PleState {
    history: Vec<f32>,
}

/// Intermediate values of one PLE step, named as in llama.cpp.
#[derive(Clone, Debug)]
pub struct PleStep {
    /// `ple_gate`, one per stream.
    pub gate: Vec<f32>,
    /// `ple_gated_value`, `[streams][width]`.
    pub gated: Vec<f32>,
    /// `ple_conv_out`, `[streams][width]`.
    pub conv: Vec<f32>,
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

impl PleBlock {
    fn grouped_norm(&self, x: &[f32], w: &[f32]) -> Vec<f32> {
        x.chunks(self.width)
            .zip(w.chunks(self.width))
            .flat_map(|(s, g)| rms_norm(s, g, self.eps))
            .collect()
    }

    pub fn new_state(&self) -> PleState {
        PleState {
            history: vec![0.0; (self.kernel - 1) * self.dilation * self.streams * self.width],
        }
    }

    /// Add the PLE features of embedding `emb` to `residual`
    /// (`[streams][width]`), advancing the convolution history.
    pub fn apply(&self, emb: &[f32], residual: &mut [f32], state: &mut PleState) -> PleStep {
        let (n, hc) = (self.width, self.streams);
        let wide = n * hc;
        assert_eq!(residual.len(), wide, "residual must be streams x width");
        let (key, value) = rayon::join(|| self.key.matvec(emb), || self.value.matvec(emb));
        let key = self.grouped_norm(&key, &self.norm_key);
        let query = self.grouped_norm(residual, &self.norm_query);
        let gate: Vec<f32> = (0..hc)
            .map(|s| {
                let d: f32 = key[s * n..(s + 1) * n]
                    .iter()
                    .zip(&query[s * n..(s + 1) * n])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    / (n as f32).sqrt();
                let mag = d.abs().max(1e-6).sqrt();
                sigmoid(if d > 0.0 {
                    mag
                } else if d < 0.0 {
                    -mag
                } else {
                    0.0
                })
            })
            .collect();
        let gated: Vec<f32> = (0..wide).map(|i| value[i % n] * gate[i / n]).collect();
        let normalized = self.grouped_norm(&gated, &self.norm_conv);

        // out[c] = sum_k w[c][k] * x[c][t - (K-1-k) * dilation], history first
        let hist = (self.kernel - 1) * self.dilation;
        let mut conv = vec![0.0f32; wide];
        let mut window = vec![0.0f32; self.kernel];
        for (c, out) in conv.iter_mut().enumerate() {
            for (k, x) in window.iter_mut().enumerate() {
                let back = (self.kernel - 1 - k) * self.dilation;
                *x = if back == 0 {
                    normalized[c]
                } else {
                    state.history[(hist - back) * wide + c]
                };
            }
            let rounded = self
                .conv_input
                .and_then(|t| crate::qmatrix::ggml_rounded_input(t, &window));
            let x = rounded.as_deref().unwrap_or(&window);
            let sum: f32 = self.conv[c * self.kernel..(c + 1) * self.kernel]
                .iter()
                .zip(x)
                .map(|(w, v)| w * v)
                .sum();
            *out = sum * sigmoid(sum);
        }
        if hist > 0 {
            state.history.drain(..wide);
            state.history.extend_from_slice(&normalized);
        }
        for ((r, g), c) in residual.iter_mut().zip(&gated).zip(&conv) {
            *r += g + c;
        }
        PleStep { gate, gated, conv }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash() -> PleHash {
        PleHash {
            ngram: 3,
            heads_per_ngram: 1,
            multipliers: vec![3, 5, 7],
            offsets: vec![0, 11],
            vocab_sizes: vec![11, 13],
            eos: 9,
        }
    }

    #[test]
    fn hash_reads_missing_and_cut_predecessors_as_eos() {
        let h = hash();
        // token 2 after 4 then 1: bigram 2*3 ^ 4*5, trigram ^ 1*7
        let r = h.rows(2, &[Some(4), Some(1)]);
        assert_eq!(r, vec![(6 ^ 20) % 11, ((6 ^ 20 ^ 7) % 13) + 11]);
        // at the sequence start both predecessors read as EOS
        let r0 = h.rows(2, &[None, None]);
        assert_eq!(r0, vec![(6 ^ 45) % 11, ((6 ^ 45 ^ 63) % 13) + 11]);
        // an EOS predecessor cuts everything before it
        assert_eq!(h.rows(2, &[Some(9), Some(1)]), r0);
        // the token's own EOS does not cut its context
        let own = h.rows(9, &[Some(4), Some(1)]);
        assert_eq!(own[0], (27 ^ 20) % 11);
    }
}

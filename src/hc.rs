//! Hyper-connections: several parallel residual streams in place of one
//! residual and its layer norms (Qwen4 `qwen4exp`, low-rank gated variant).
//!
//! The residual is `streams` copies of the model width, `[streams][width]`.
//! Before each block (token mixer, FFN, and the output head) a mixer:
//! 1. RMS-normalises each stream on its own and scales it by a per-stream
//!    gamma (`hc_*_norm`, `[streams][width]`; the GGUF converter folded each
//!    gamma to `1 + w`);
//! 2. computes a low-rank gate over all streams at once,
//!    `gate = up · silu(down · xn / streams)`;
//! 3. averages the streams, each weighted by `sigmoid(gate)`, into the
//!    block's input (`width` values);
//! 4. computes one injection logit per stream, `inject · xn / streams`
//!    (none for the output head).
//!
//! After the block, [`combine`] adds the block output to every stream,
//! scaled by `2 · sigmoid(inject)`, so a zero injection is a plain residual
//! add. The stream count and rank come from the checkpoint's metadata and
//! tensor shapes. This follows `build_hc_mix` / `build_hc_combine` in
//! llama.cpp b13141 (`src/models/qwen4exp.cpp`), the parity reference.

use crate::dense::{Dense, MatVec};
use crate::gguf::Gguf;
use std::io;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// One hyper-connection mixer (`hc_attn_*`, `hc_ffn_*` or `output_hc_*`).
#[derive(Clone, Debug)]
pub struct HcMixer<M = Dense> {
    pub streams: usize,
    pub width: usize,
    /// Per-stream gamma, `[streams][width]`.
    pub norm: Vec<f32>,
    /// `streams * width -> rank`.
    pub down: M,
    /// `rank -> streams * width`.
    pub up: M,
    /// `streams * width -> streams`; absent for the output head.
    pub inject: Option<M>,
    pub eps: f32,
}

/// A mixer's result: the block input and the per-stream injection logits.
#[derive(Clone, Debug, PartialEq)]
pub struct HcMix {
    pub mixed: Vec<f32>,
    pub inject: Option<Vec<f32>>,
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn dense_rows(name: &str, dims: &[u64], w: Vec<f32>) -> io::Result<Dense> {
    match dims {
        [inputs, outputs] => {
            let (i, o) = (*inputs as usize, *outputs as usize);
            Ok(Dense::new(i, o, w, vec![0.0; o]))
        }
        _ => Err(invalid(format!("{name}: expected 2-D, found {dims:?}"))),
    }
}

impl HcMixer<Dense> {
    /// Load the mixer whose tensors start with `prefix` (`blk.N.hc_ffn`,
    /// `blk.N.hc_attn` or `output_hc`), dequantised to f32. Accepts the
    /// fused `<prefix>_down_inject` matrix (down rows, then the injection
    /// rows) or separate `_down` and `_inject` matrices.
    pub fn load(g: &mut Gguf, prefix: &str, streams: usize, eps: f32) -> io::Result<Self> {
        let get = |g: &mut Gguf, suffix: &str| -> io::Result<Option<Dense>> {
            let name = format!("{prefix}_{suffix}.weight");
            let Some(t) = g.tensors.get(&name).cloned() else {
                return Ok(None);
            };
            let w = g.tensor_f32(&name)?;
            dense_rows(&name, &t.dims, w).map(Some)
        };
        let norm_name = format!("{prefix}_norm.weight");
        let norm = g.tensor_f32(&norm_name)?;
        if streams == 0 || norm.len() % streams != 0 {
            return Err(invalid(format!(
                "{norm_name}: {} values do not split into {streams} streams",
                norm.len()
            )));
        }
        let width = norm.len() / streams;
        let up = get(g, "up")?.ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("{prefix}_up.weight"))
        })?;
        let (down, inject) = match get(g, "down_inject")? {
            Some(fused) => {
                let rank = fused.outputs.checked_sub(streams).ok_or_else(|| {
                    invalid(format!("{prefix}_down_inject: fewer rows than streams"))
                })?;
                let cols = fused.inputs;
                let (d, i) = fused.weights.split_at(rank * cols);
                (
                    Dense::new(cols, rank, d.to_vec(), vec![0.0; rank]),
                    Some(Dense::new(cols, streams, i.to_vec(), vec![0.0; streams])),
                )
            }
            None => {
                let down = get(g, "down")?.ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, format!("{prefix}_down.weight"))
                })?;
                (down, get(g, "inject")?)
            }
        };
        let m = Self {
            streams,
            width,
            norm,
            down,
            up,
            inject,
            eps,
        };
        m.check(prefix)?;
        Ok(m)
    }
}

impl<M: MatVec> HcMixer<M> {
    /// A mixer from its parts (`norm` is `[streams][width]`); checks that
    /// the shapes agree. `prefix` names the mixer in errors.
    pub fn new(
        prefix: &str,
        streams: usize,
        norm: Vec<f32>,
        down: M,
        up: M,
        inject: Option<M>,
        eps: f32,
    ) -> io::Result<Self> {
        if streams == 0 || !norm.len().is_multiple_of(streams) {
            return Err(invalid(format!(
                "{prefix}_norm: {} values do not split into {streams} streams",
                norm.len()
            )));
        }
        let m = Self {
            streams,
            width: norm.len() / streams,
            norm,
            down,
            up,
            inject,
            eps,
        };
        m.check(prefix)?;
        Ok(m)
    }

    fn check(&self, prefix: &str) -> io::Result<()> {
        let wide = self.streams * self.width;
        let rank = self.down.rows();
        let ok = self.down.cols() == wide
            && self.up.cols() == rank
            && self.up.rows() == wide
            && self
                .inject
                .as_ref()
                .is_none_or(|i| i.cols() == wide && i.rows() == self.streams);
        if ok {
            Ok(())
        } else {
            Err(invalid(format!(
                "{prefix}: hyper-connection shapes disagree ({} streams of {})",
                self.streams, self.width
            )))
        }
    }

    /// Low rank of the gate.
    pub fn rank(&self) -> usize {
        self.down.rows()
    }

    /// Mix the residual streams (`[streams][width]`, flattened) into one
    /// block input.
    pub fn mix(&self, residual: &[f32]) -> HcMix {
        let (n, hc) = (self.width, self.streams);
        assert_eq!(residual.len(), n * hc, "residual must be streams x width");
        let mut xn = vec![0.0f32; n * hc];
        for s in 0..hc {
            let x = &residual[s * n..(s + 1) * n];
            let ms = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
            let inv = 1.0 / (ms + self.eps).sqrt();
            let gamma = &self.norm[s * n..(s + 1) * n];
            for ((o, v), g) in xn[s * n..(s + 1) * n].iter_mut().zip(x).zip(gamma) {
                *o = v * inv * g;
            }
        }
        let scale = 1.0 / hc as f32;
        let lo: Vec<f32> = self
            .down
            .matvec(&xn)
            .into_iter()
            .map(|v| silu(v * scale))
            .collect();
        let gate = self.up.matvec(&lo);
        let mut mixed = vec![0.0f32; n];
        for s in 0..hc {
            let row = s * n..(s + 1) * n;
            for ((m, x), g) in mixed.iter_mut().zip(&xn[row.clone()]).zip(&gate[row]) {
                *m += x * sigmoid(*g);
            }
        }
        for m in &mut mixed {
            *m *= scale;
        }
        let inject = self
            .inject
            .as_ref()
            .map(|w| w.matvec(&xn).into_iter().map(|v| v * scale).collect());
        HcMix { mixed, inject }
    }
}

/// The initial residual: `streams` identical copies of the token embedding.
pub fn init(embedding: &[f32], streams: usize) -> Vec<f32> {
    embedding.repeat(streams)
}

/// Add a block's output to every stream, scaled per stream by
/// `2 · sigmoid(inject)`.
pub fn combine(residual: &mut [f32], block_out: &[f32], inject: &[f32]) {
    let n = block_out.len();
    assert_eq!(residual.len(), n * inject.len());
    for (stream, w) in residual.chunks_mut(n).zip(inject) {
        let w = 2.0 * sigmoid(*w);
        for (r, b) in stream.iter_mut().zip(block_out) {
            *r += b * w;
        }
    }
}

/// The hidden state after the last block: the output head's mixer output
/// (Qwen4 has no separate output norm).
pub fn head<M: MatVec>(mixer: &HcMixer<M>, residual: &[f32]) -> Vec<f32> {
    mixer.mix(residual).mixed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(inputs: usize, outputs: usize, f: impl Fn(usize) -> f32) -> Dense {
        Dense::new(
            inputs,
            outputs,
            (0..inputs * outputs).map(f).collect(),
            vec![0.0; outputs],
        )
    }

    fn mixer(inject: bool) -> HcMixer {
        HcMixer {
            streams: 2,
            width: 3,
            norm: vec![1.0, 2.0, 0.5, 1.5, 1.0, -1.0],
            down: d(6, 2, |i| (i as f32 * 0.37).sin()),
            up: d(2, 6, |i| (i as f32 * 0.91).cos()),
            inject: inject.then(|| d(6, 2, |i| 0.1 * i as f32 - 0.4)),
            eps: 1e-6,
        }
    }

    /// The mixer, written out term by term from the llama.cpp graph.
    #[test]
    fn mix_matches_the_reference_formula() {
        let m = mixer(true);
        let res = [0.5f32, -1.0, 2.0, 1.0, 0.25, -0.75];
        let mut xn = [0.0f32; 6];
        for s in 0..2 {
            let x = &res[s * 3..s * 3 + 3];
            let rms = (x.iter().map(|v| v * v).sum::<f32>() / 3.0 + 1e-6).sqrt();
            for i in 0..3 {
                xn[s * 3 + i] = x[i] / rms * m.norm[s * 3 + i];
            }
        }
        let lo: Vec<f32> = (0..2)
            .map(|r| {
                let z: f32 = (0..6)
                    .map(|c| m.down.weights[r * 6 + c] * xn[c])
                    .sum::<f32>()
                    / 2.0;
                z / (1.0 + (-z).exp())
            })
            .collect();
        let gate: Vec<f32> = (0..6)
            .map(|r| (0..2).map(|c| m.up.weights[r * 2 + c] * lo[c]).sum())
            .collect();
        let want: Vec<f32> = (0..3)
            .map(|i| {
                (0..2)
                    .map(|s| xn[s * 3 + i] / (1.0 + (-gate[s * 3 + i]).exp()))
                    .sum::<f32>()
                    / 2.0
            })
            .collect();
        let inj: Vec<f32> = (0..2)
            .map(|r| {
                (0..6)
                    .map(|c| m.inject.as_ref().unwrap().weights[r * 6 + c] * xn[c])
                    .sum::<f32>()
                    / 2.0
            })
            .collect();
        let got = m.mix(&res);
        for (a, b) in got.mixed.iter().zip(&want) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
        for (a, b) in got.inject.unwrap().iter().zip(&inj) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
        assert!(mixer(false).mix(&res).inject.is_none());
    }

    #[test]
    fn zero_injection_is_a_plain_residual_add() {
        let mut res = init(&[1.0, 2.0], 3);
        assert_eq!(res, vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
        combine(&mut res, &[0.5, -1.0], &[0.0, 0.0, 0.0]);
        assert_eq!(res, vec![1.5, 1.0, 1.5, 1.0, 1.5, 1.0]);
        combine(&mut res, &[1.0, 1.0], &[100.0, -100.0, 0.0]);
        assert!((res[0] - 3.5).abs() < 1e-6 && (res[2] - 1.5).abs() < 1e-6);
        assert!((res[4] - 2.5).abs() < 1e-6);
    }
}

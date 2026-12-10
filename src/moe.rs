//! Mixture-of-experts feed-forward layers in the runtime (Qwen4 `qwen4exp`).
//!
//! The router stays with Evelyn: `probs = softmax(router · x)` over all
//! experts, the `k` most probable experts are chosen, and their
//! probabilities are renormalised to sum to one. Each chosen expert is a
//! SwiGLU block `down(act(gate · x) * (up · x))`, and the layer output is the
//! weighted sum of the chosen experts plus the shared expert, scaled by its
//! own gate `sigmoid(gate_inp_shexp · x)`. This is `build_moe_ffn` with
//! softmax gating and `norm_w`, plus the shared expert of `build_layer_ffn`,
//! in llama.cpp b13141 (`src/llama-graph.cpp`, `src/models/qwen4exp.cpp`).
//!
//! Every block (each routed expert and the shared expert) can be served by
//! an AARNN mesh through [`crate::runtime::FfnBackend::block`]; the weights
//! here are the reference path, used when a backend does not serve a block.

use crate::activation::Activation;
use crate::dense::dot;
use crate::qmatrix::QMatrix;
use std::io;

/// llama.cpp clamps the sum of the chosen probabilities to the smallest
/// normal f16 before dividing by it.
const MIN_WEIGHT_SUM: f32 = 6.103_515_6e-5;

/// One expert bank: gate and up `[experts * hidden][width]`, down
/// `[experts * width][hidden]` (GGUF banks flattened over experts).
#[derive(Clone, Debug)]
pub struct ExpertBank {
    pub experts: usize,
    pub hidden: usize,
    pub width: usize,
    pub gate: QMatrix,
    pub up: QMatrix,
    pub down: QMatrix,
}

impl ExpertBank {
    pub fn new(gate: QMatrix, up: QMatrix, down: QMatrix, experts: usize) -> io::Result<Self> {
        let width = gate.cols;
        let hidden = gate.rows.checked_div(experts).unwrap_or(0);
        let ok = experts > 0
            && gate.rows == experts * hidden
            && up.rows == gate.rows
            && up.cols == width
            && down.cols == hidden
            && down.rows == experts * width;
        if !ok {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "expert bank shapes disagree: gate {gate:?}, up {up:?}, down {down:?}, {experts} experts"
                ),
            ));
        }
        Ok(Self {
            experts,
            hidden,
            width,
            gate,
            up,
            down,
        })
    }

    /// Output of routed expert `e` for input `x`.
    pub fn expert(&self, e: usize, x: &[f32], act: Activation) -> Vec<f32> {
        let (g, u) = rayon::join(
            || self.gate.matvec_rows(e * self.hidden, self.hidden, x),
            || self.up.matvec_rows(e * self.hidden, self.hidden, x),
        );
        let h: Vec<f32> = g.iter().zip(&u).map(|(a, b)| act.apply(*a) * b).collect();
        self.down.matvec_rows(e * self.width, self.width, &h)
    }
}

/// The shared expert: a SwiGLU block with an optional sigmoid gate.
#[derive(Clone, Debug)]
pub struct SharedExpert {
    pub gate: QMatrix,
    pub up: QMatrix,
    pub down: QMatrix,
    /// `ffn_gate_inp_shexp`: one weight per input; the output is scaled by
    /// `sigmoid(gate_inp · x)`.
    pub gate_inp: Option<Vec<f32>>,
}

impl SharedExpert {
    /// The block's output before its gate.
    pub fn forward(&self, x: &[f32], act: Activation) -> Vec<f32> {
        let (g, u) = rayon::join(|| self.gate.matvec(x), || self.up.matvec(x));
        let h: Vec<f32> = g.iter().zip(&u).map(|(a, b)| act.apply(*a) * b).collect();
        self.down.matvec(&h)
    }

    /// The gate applied to the block's output (1 without a gate tensor).
    pub fn gate_value(&self, x: &[f32]) -> f32 {
        self.gate_inp.as_ref().map_or(1.0, |w| sigmoid(dot(w, x)))
    }
}

/// A mixture-of-experts FFN layer.
#[derive(Clone, Debug)]
pub struct Moe {
    /// `ffn_gate_inp`: one logit per expert.
    pub router: QMatrix,
    pub experts_used: usize,
    pub bank: ExpertBank,
    pub shared: Option<SharedExpert>,
    /// `<arch>.expert_weights_scale`; applied when neither 0 nor 1.
    pub weights_scale: f32,
}

/// The router's decision for one input.
#[derive(Clone, Debug, PartialEq)]
pub struct Routing {
    /// Router logits, one per expert.
    pub logits: Vec<f32>,
    /// Softmax over all experts.
    pub probs: Vec<f32>,
    /// Chosen experts, most probable first (ties to the lower index).
    pub chosen: Vec<usize>,
    /// Their renormalised weights.
    pub weights: Vec<f32>,
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Softmax-gated top-k routing with renormalised weights.
pub fn route_softmax(logits: Vec<f32>, k: usize, weights_scale: f32) -> Routing {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
    let sum: f32 = exp.iter().sum();
    let probs: Vec<f32> = exp.iter().map(|e| e / sum).collect();
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    order.truncate(k.min(probs.len()));
    let chosen_sum = order
        .iter()
        .map(|&e| probs[e])
        .sum::<f32>()
        .max(MIN_WEIGHT_SUM);
    let scale = if weights_scale != 0.0 && weights_scale != 1.0 {
        weights_scale
    } else {
        1.0
    };
    let weights = order
        .iter()
        .map(|&e| probs[e] / chosen_sum * scale)
        .collect();
    Routing {
        logits,
        probs,
        chosen: order,
        weights,
    }
}

impl Moe {
    pub fn route(&self, x: &[f32]) -> Routing {
        route_softmax(self.router.matvec(x), self.experts_used, self.weights_scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_renormalises_the_chosen_probabilities() {
        let r = route_softmax(vec![1.0, 3.0, 2.0, 3.0], 2, 0.0);
        assert_eq!(r.chosen, vec![1, 3]);
        assert!((r.weights[0] - 0.5).abs() < 1e-6 && (r.weights[1] - 0.5).abs() < 1e-6);
        let total: f32 = r.probs.iter().sum();
        assert!((total - 1.0).abs() < 1e-6);
        let scaled = route_softmax(vec![0.0, 1.0], 1, 2.5);
        assert!((scaled.weights[0] - 2.5).abs() < 1e-6);
    }

    #[test]
    fn experts_are_row_blocks_of_the_bank() {
        // two experts of hidden 1 over width 2; expert 1 doubles its input sum
        let gate = QMatrix::from_f32(2, 2, &[1.0, 1.0, 1.0, 1.0]);
        let up = QMatrix::from_f32(2, 2, &[0.0, 0.0, 1.0, 1.0]);
        let down = QMatrix::from_f32(4, 1, &[1.0, 1.0, 2.0, 2.0]);
        let bank = ExpertBank::new(gate, up, down, 2).unwrap();
        let x = [1.0, 2.0];
        assert_eq!(bank.expert(0, &x, Activation::Silu), vec![0.0, 0.0]);
        let s = 3.0 * sigmoid(3.0);
        let y = bank.expert(1, &x, Activation::Silu);
        assert!((y[0] - 2.0 * s * 3.0).abs() < 1e-5, "{y:?}");
    }
}

//! Expert meshes of a mixture-of-experts layer, fitted and checked on the
//! proxy inputs that the layer's router sends to each expert (Qwen4 stage
//! Q4-2).
//!
//! Each routed expert, and the shared expert, is an ordinary gated FFN and
//! becomes one knowledge mesh, built with the same population codes as a
//! dense layer. What differs is the input distribution: an expert only ever
//! sees the inputs the router chooses it for, so its mesh is calibrated on,
//! and judged by, exactly those inputs.
//!
//! 1. A pool of distinct vocabulary tokens, without the rows the checkpoint
//!    marks unused ([`drop_unused_tokens`]), is turned into proxy FFN inputs
//!    ([`FfnInputProxy`]: the embedding through the layer's own pre-FFN
//!    transform) and routed (top-k by router logit).
//! 2. Experts are ranked by how many pool tokens they receive.
//! 3. For each checked block, its routed tokens are shuffled and split into
//!    disjoint held-out and calibration sets. The mesh is planned on the
//!    calibration inputs and its analog (infinite-time) output is compared
//!    with the exact block on the held-out inputs. [`MeshCheck`] also
//!    describes the worst input and counts nearly silent outputs, where a
//!    relative error is ill-conditioned.
//!
//! The shared expert sees every token, so it draws from the whole pool.
//!
//! Some experts are almost never chosen for a lone token embedding (they
//! specialise in features that context builds up). For those,
//! [`routed_windows`] samples proxy inputs from the expert's own routing
//! region: context windows of a few tokens (the residual is the mean of
//! their embeddings), found by a greedy search on the expert's router margin
//! and then explored by a Metropolis walk that swaps one token at a time and
//! keeps a window only while the router still chooses the expert. Held-out
//! windows come from separate walks over a disjoint set of tokens, so they
//! share no token with the calibration windows.

use crate::activation::Activation;
use crate::curve::MeasuredCurve;
use crate::dense::{Dense, MatVec, SwiGluMlp};
use crate::gguf::Gguf;
use crate::import::{
    FfnBlock, FfnInputProxy, MoeLayout, import_block, import_router, moe_layout, route_logits,
};
use crate::mesh::{MeshPlan, analog_output, plan};
use crate::{Rng, relative_error, rmse};
use rayon::prelude::*;
use std::collections::HashSet;
use std::io;
use std::path::Path;
use std::sync::Mutex;

/// `size` distinct token ids below `vocab` (every id when `size >= vocab`),
/// chosen deterministically from `seed`, in increasing order.
pub fn token_pool(vocab: usize, size: usize, seed: u64) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..vocab as u32).collect();
    if size < vocab {
        let mut rng = Rng::new(seed);
        for i in 0..size {
            let j = i + (rng.next_u64() % (vocab - i) as u64) as usize;
            ids.swap(i, j);
        }
        ids.truncate(size);
        ids.sort_unstable();
    }
    ids
}

/// GGUF token type of rows that no tokenizer input produces
/// (`tokenizer.ggml.token_type`; for example Qwen4's `[PAD…]` rows).
const TOKEN_TYPE_UNUSED: u64 = 5;

/// `tokens` without the ids the checkpoint marks unused, and how many were
/// dropped. Unused rows never occur in text and were never trained, so they
/// are not proxy inputs. A checkpoint without token types keeps every id.
pub fn drop_unused_tokens(g: &Gguf, tokens: Vec<u32>) -> (Vec<u32>, usize) {
    let types = match g.meta("tokenizer.ggml.token_type") {
        Some(crate::gguf::Value::Array(v)) => v,
        _ => return (tokens, 0),
    };
    let n = tokens.len();
    let kept: Vec<u32> = tokens
        .into_iter()
        .filter(|&t| {
            types.get(t as usize).and_then(crate::gguf::Value::as_u64) != Some(TOKEN_TYPE_UNUSED)
        })
        .collect();
    let dropped = n - kept.len();
    (kept, dropped)
}

/// Embedding rows for `tokens`, read as contiguous ranges where possible.
pub fn embeddings(g: &mut Gguf, tokens: &[u32]) -> io::Result<Vec<Vec<f32>>> {
    let width = g
        .tensors
        .get("token_embd.weight")
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "token_embd.weight"))?
        .dims[0] as usize;
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        let mut j = i + 1;
        while j < tokens.len() && tokens[j] == tokens[j - 1] + 1 {
            j += 1;
        }
        if j - i > 1 {
            let flat =
                g.tensor_row_range_f32("token_embd.weight", tokens[i] as u64, (j - i) as u64)?;
            out.extend(flat.chunks_exact(width).map(<[f32]>::to_vec));
        } else {
            out.extend(g.tensor_rows_f32("token_embd.weight", &[tokens[i] as u64])?);
        }
        i = j;
    }
    Ok(out)
}

/// Proxy FFN inputs for single `tokens`, in the order given.
pub fn proxy_inputs(
    g: &mut Gguf,
    proxy: &FfnInputProxy,
    tokens: &[u32],
) -> io::Result<Vec<Vec<f32>>> {
    Ok(embeddings(g, tokens)?
        .par_iter()
        .map(|e| proxy.apply(e))
        .collect())
}

/// A proxy token pool routed through one MoE layer.
pub struct RoutedPool {
    pub layer: usize,
    pub layout: MoeLayout,
    /// The pool's token ids, increasing.
    pub pool: Vec<u32>,
    /// Per expert, the pool tokens the router sends to it, increasing.
    pub routed: Vec<Vec<u32>>,
}

impl RoutedPool {
    /// Experts by routed-token count, most first (ties: lower index first).
    pub fn ranking(&self) -> Vec<usize> {
        let mut r: Vec<usize> = (0..self.routed.len()).collect();
        r.sort_by(|&a, &b| {
            self.routed[b]
                .len()
                .cmp(&self.routed[a].len())
                .then(a.cmp(&b))
        });
        r
    }

    /// Candidate tokens of a block: the routed tokens of an expert, or the
    /// whole pool for the shared expert (it sees every token).
    pub fn candidates(&self, block: FfnBlock) -> &[u32] {
        match block {
            FfnBlock::Expert(e) => &self.routed[e],
            _ => &self.pool,
        }
    }
}

/// Route every pool token through `layer`'s router (top-k by logit).
pub fn route_pool(
    g: &mut Gguf,
    layer: usize,
    proxy: &FfnInputProxy,
    pool: Vec<u32>,
) -> io::Result<RoutedPool> {
    let layout = moe_layout(g, layer).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("layer {layer} is not a mixture-of-experts layer"),
        )
    })?;
    let router = import_router(g, layer)?;
    let k = layout.experts_used;
    let mut routed = vec![Vec::new(); layout.experts];
    for chunk in pool.chunks(4096) {
        let chosen: Vec<Vec<usize>> = embeddings(g, chunk)?
            .par_iter()
            .map(|e| {
                let logits = router.matvec(&proxy.apply(e));
                route_logits(&logits, k).into_iter().map(|c| c.0).collect()
            })
            .collect();
        for (&t, experts) in chunk.iter().zip(chosen) {
            for e in experts {
                routed[e].push(t);
            }
        }
    }
    Ok(RoutedPool {
        layer,
        layout,
        pool,
        routed,
    })
}

/// Shuffle `candidates` deterministically and split them into disjoint
/// held-out (the first `held_out`) and calibration (up to `calibration` of
/// the rest) token sets.
pub fn split(
    candidates: &[u32],
    calibration: usize,
    held_out: usize,
    seed: u64,
) -> (Vec<u32>, Vec<u32>) {
    let mut ids = candidates.to_vec();
    let mut rng = Rng::new(seed);
    for i in (1..ids.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        ids.swap(i, j);
    }
    let held: Vec<u32> = ids.iter().take(held_out).copied().collect();
    let calib: Vec<u32> = ids
        .iter()
        .skip(held_out)
        .take(calibration)
        .copied()
        .collect();
    (calib, held)
}

/// The held-out input with the largest analog error, and why it is large.
#[derive(Clone, Copy, Debug, Default)]
pub struct WorstInput {
    /// Index into the held-out inputs.
    pub index: usize,
    /// RMS of the exact block output for this input.
    pub reference_rms: f32,
    /// Median RMS of the exact block output over all held-out inputs.
    pub median_reference_rms: f32,
    /// RMSE of the analog output against the exact output.
    pub rmse: f32,
    /// Median RMSE over all held-out inputs.
    pub median_rmse: f32,
    /// Hidden channels whose gate current lies outside the calibrated range.
    pub gate_clipped: usize,
    /// Hidden channels whose up current exceeds its calibrated scale.
    pub up_clipped: usize,
}

/// A planned mesh and its held-out scores ([`check_mesh`]).
pub struct MeshCheck {
    pub plan: MeshPlan,
    /// Mean, median and largest per-input relative error.
    pub mean: f32,
    pub median: f32,
    pub max: f32,
    pub worst: WorstInput,
    /// Held-out inputs whose exact output RMS is below 1 % of the median
    /// (nearly silent outputs, where a relative error is ill-conditioned),
    /// and the mean relative error over the other inputs. Diagnostics only:
    /// the gate is `mean`.
    pub near_silent: usize,
    pub mean_without_near_silent: f32,
}

/// Plan one block's mesh on `calibration` inputs and score its analog
/// output against the exact block on `held_out` inputs (per-input relative
/// error: RMSE over the exact output's RMS).
pub fn check_mesh(
    mlp: &SwiGluMlp,
    act: Activation,
    calibration: &[Vec<f32>],
    held_out: &[Vec<f32>],
    curve: &MeasuredCurve,
    headroom: f32,
) -> MeshCheck {
    let p = plan(mlp, act, calibration, curve, headroom);
    // (relative error, reference RMS, RMSE) per held-out input.
    let scores: Vec<(f32, f32, f32)> = held_out
        .par_iter()
        .map(|x| {
            let reference = mlp.forward_act(x, act);
            let analog = analog_output(mlp, &p, x);
            let rms =
                (reference.iter().map(|v| v * v).sum::<f32>() / reference.len() as f32).sqrt();
            (
                relative_error(&reference, &analog),
                rms,
                rmse(&reference, &analog),
            )
        })
        .collect();
    let n = scores.len().max(1) as f32;
    let mean = scores.iter().map(|s| s.0).sum::<f32>() / n;
    let median_of = |f: fn(&(f32, f32, f32)) -> f32| {
        let mut v: Vec<f32> = scores.iter().map(f).collect();
        v.sort_by(f32::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    };
    let median = median_of(|s| s.0);
    let index = (0..scores.len())
        .max_by(|&a, &b| scores[a].0.total_cmp(&scores[b].0))
        .unwrap_or(0);
    let mut worst = WorstInput {
        index,
        median_reference_rms: median_of(|s| s.1),
        median_rmse: median_of(|s| s.2),
        ..WorstInput::default()
    };
    if let (Some(s), Some(x)) = (scores.get(index), held_out.get(index)) {
        worst.reference_rms = s.1;
        worst.rmse = s.2;
        let z = mlp.gate.forward(x);
        let u = mlp.up.forward(x);
        worst.gate_clipped = z
            .iter()
            .filter(|&&v| v < p.gate_range.0 || v > p.gate_range.1)
            .count();
        worst.up_clipped = u
            .iter()
            .zip(&p.up_scale)
            .filter(|(v, s)| v.abs() > **s)
            .count();
    }
    let max = scores.get(index).map_or(0.0, |s| s.0);
    let floor = 0.01 * worst.median_reference_rms;
    let audible: Vec<f32> = scores
        .iter()
        .filter(|s| s.1 >= floor)
        .map(|s| s.0)
        .collect();
    MeshCheck {
        plan: p,
        mean,
        median,
        max,
        worst,
        near_silent: scores.len() - audible.len(),
        mean_without_near_silent: audible.iter().sum::<f32>() / audible.len().max(1) as f32,
    }
}

/// Calibration settings for [`check_blocks`].
#[derive(Clone, Copy, Debug)]
pub struct CheckSettings {
    /// Calibration inputs per block (fewer if fewer were routed).
    pub calibration: usize,
    /// Held-out inputs per block.
    pub held_out: usize,
    /// A block with fewer routed calibration inputs than this is reported
    /// as unverifiable instead of being fitted on too little data.
    pub min_calibration: usize,
    /// Gain-control headroom on the calibrated ranges.
    pub headroom: f32,
}

/// The result for one block.
#[derive(Clone, Debug)]
pub struct BlockCheck {
    pub block: FfnBlock,
    /// How the proxy inputs were drawn.
    pub proxy: String,
    /// Pool tokens routed to the block (the whole pool for the shared expert).
    pub routed: usize,
    pub calibration: usize,
    pub held_out: usize,
    pub gate_range: (f32, f32),
    pub gate_units: usize,
    pub up_units: usize,
    pub gate_met: bool,
    pub up_met: bool,
    /// Mean per-input relative error of the analog mesh on held-out inputs.
    pub analog_mean: f32,
    pub analog_median: f32,
    pub analog_max: f32,
    pub worst: WorstInput,
    /// See [`MeshCheck::near_silent`].
    pub near_silent: usize,
    pub mean_without_near_silent: f32,
    /// Token ids of the worst held-out input (one token, or one window).
    pub worst_tokens: Vec<u32>,
}

impl BlockCheck {
    fn new(
        block: FfnBlock,
        proxy: String,
        routed: usize,
        calib: &[Vec<f32>],
        held: &[Vec<f32>],
        c: &MeshCheck,
        worst_tokens: Vec<u32>,
    ) -> Self {
        let p = &c.plan;
        Self {
            block,
            proxy,
            routed,
            calibration: calib.len(),
            held_out: held.len(),
            gate_range: p.gate_range,
            gate_units: p.gate_code.units.len() + 1,
            up_units: p.up_code.units.len() + 1,
            gate_met: p.gate_met,
            up_met: p.up_met,
            analog_mean: c.mean,
            analog_median: c.median,
            analog_max: c.max,
            worst: c.worst,
            near_silent: c.near_silent,
            mean_without_near_silent: c.mean_without_near_silent,
            worst_tokens,
        }
    }
}

fn seed_of(block: FfnBlock) -> u64 {
    match block {
        FfnBlock::Expert(e) => 10_000 + e as u64,
        FfnBlock::Shared => 1,
        FfnBlock::Dense => 2,
    }
}

/// Fit and check `blocks` of the pool's layer in parallel on single-token
/// proxies. `path` is the checkpoint (each worker opens its own reader).
/// `done` is called after each block, for progress reporting.
pub fn check_blocks(
    path: &Path,
    pool: &RoutedPool,
    proxy: &FfnInputProxy,
    blocks: &[FfnBlock],
    curve: &MeasuredCurve,
    s: CheckSettings,
    done: &(dyn Fn(&Result<BlockCheck, String>) + Sync),
) -> Vec<Result<BlockCheck, String>> {
    let readers: Mutex<Vec<Gguf>> = Mutex::new(Vec::new());
    blocks
        .par_iter()
        .map(|&block| {
            let reader = readers.lock().expect("reader pool").pop();
            let mut g = match reader {
                Some(g) => g,
                None => match Gguf::open(path) {
                    Ok(g) => g,
                    Err(e) => return Err(format!("open {}: {e}", path.display())),
                },
            };
            let r = check_one(&mut g, pool, proxy, block, curve, s);
            readers.lock().expect("reader pool").push(g);
            done(&r);
            r
        })
        .collect()
}

fn check_one(
    g: &mut Gguf,
    pool: &RoutedPool,
    proxy: &FfnInputProxy,
    block: FfnBlock,
    curve: &MeasuredCurve,
    s: CheckSettings,
) -> Result<BlockCheck, String> {
    let label = block.label(pool.layer);
    let candidates = pool.candidates(block);
    if candidates.len() < s.held_out + s.min_calibration {
        return Err(format!(
            "{label}: {} routed proxy tokens, {} needed ({} held out + {} calibration)",
            candidates.len(),
            s.held_out + s.min_calibration,
            s.held_out,
            s.min_calibration
        ));
    }
    let (cal_ids, held_ids) = split(candidates, s.calibration, s.held_out, seed_of(block));
    let ffn = import_block(g, pool.layer, block).map_err(|e| format!("{label}: {e}"))?;
    let calib = proxy_inputs(g, proxy, &cal_ids).map_err(|e| format!("{label}: {e}"))?;
    let held = proxy_inputs(g, proxy, &held_ids).map_err(|e| format!("{label}: {e}"))?;
    let c = check_mesh(&ffn.mlp, ffn.activation, &calib, &held, curve, s.headroom);
    Ok(BlockCheck::new(
        block,
        "tokens".into(),
        candidates.len(),
        &calib,
        &held,
        &c,
        held_ids
            .get(c.worst.index)
            .map(|&t| vec![t])
            .unwrap_or_default(),
    ))
}

/// Router margin of expert `e`: its logit minus the `k`-th largest logit of
/// the other experts. The router chooses `e` when the margin is positive.
pub fn router_margin(logits: &[f32], e: usize, k: usize) -> f32 {
    let mut others: Vec<f32> = logits
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != e)
        .map(|(_, v)| *v)
        .collect();
    let k = k.min(others.len());
    if k == 0 {
        return f32::INFINITY;
    }
    others.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    logits[e] - others[k - 1]
}

/// Single-token router margins of `experts` over every token in `tokens`:
/// `margins[i][j]` is expert `experts[i]`'s margin for `tokens[j]`.
pub fn token_margins(
    g: &mut Gguf,
    layer: usize,
    proxy: &FfnInputProxy,
    tokens: &[u32],
    experts: &[usize],
) -> io::Result<Vec<Vec<f32>>> {
    let router = import_router(g, layer)?;
    let k = moe_layout(g, layer).map_or(8, |m| m.experts_used);
    let mut out = vec![Vec::with_capacity(tokens.len()); experts.len()];
    for chunk in tokens.chunks(4096) {
        let m: Vec<Vec<f32>> = embeddings(g, chunk)?
            .par_iter()
            .map(|e| {
                let logits = router.matvec(&proxy.apply(e));
                experts
                    .iter()
                    .map(|&x| router_margin(&logits, x, k))
                    .collect()
            })
            .collect();
        for row in m {
            for (o, v) in out.iter_mut().zip(row) {
                o.push(v);
            }
        }
    }
    Ok(out)
}

/// Settings of the routed-window sampler ([`routed_windows`]).
#[derive(Clone, Copy, Debug)]
pub struct WalkSettings {
    /// Tokens per context window.
    pub width: usize,
    /// Tokens with the largest single-token margin for the expert, split in
    /// two disjoint halves (calibration and held-out walks).
    pub affinity: usize,
    /// Uniformly drawn vocabulary tokens, also split in two halves; half of
    /// the proposals come from here so walks are not confined to the
    /// affinity tokens.
    pub uniform: usize,
    pub calibration_walks: usize,
    pub held_out_walks: usize,
    /// Windows kept per walk.
    pub per_walk: usize,
    /// Keep every `thin`-th accepted window.
    pub thin: usize,
    /// Proposals per walk before it gives up.
    pub max_steps: usize,
    pub seed: u64,
}

impl Default for WalkSettings {
    fn default() -> Self {
        Self {
            width: 4,
            affinity: 4096,
            uniform: 4096,
            calibration_walks: 8,
            held_out_walks: 2,
            per_walk: 64,
            thin: 4,
            max_steps: 100_000,
            seed: 2026,
        }
    }
}

/// What the routed-window sampler did for one expert.
#[derive(Clone, Debug, Default)]
pub struct WalkStats {
    /// Walks that found a routed starting window.
    pub walks_started: usize,
    pub walks: usize,
    /// Proposals evaluated (including the starting-window search).
    pub evaluations: usize,
    pub accepted: usize,
    pub proposals: usize,
    /// Best router margin reached by any starting-window search.
    pub best_margin: f32,
}

/// One walk's token set: affinity tokens and uniform tokens, as indices
/// into the cached embeddings.
struct TokenSet<'a> {
    affinity: &'a [usize],
    uniform: &'a [usize],
}

impl TokenSet<'_> {
    fn draw(&self, rng: &mut Rng, affinity_bias: bool) -> usize {
        let from_affinity = affinity_bias || rng.uniform() < 0.5;
        let set = if from_affinity && !self.affinity.is_empty() {
            self.affinity
        } else {
            self.uniform
        };
        set[(rng.next_u64() % set.len() as u64) as usize]
    }
}

struct Walker<'a> {
    emb: &'a [Vec<f32>],
    proxy: &'a FfnInputProxy,
    router: &'a Dense,
    expert: usize,
    k: usize,
}

impl Walker<'_> {
    fn input(&self, window: &[usize]) -> Vec<f32> {
        let mut mean = vec![0.0f32; self.emb[window[0]].len()];
        for &t in window {
            for (m, v) in mean.iter_mut().zip(&self.emb[t]) {
                *m += v;
            }
        }
        let n = window.len() as f32;
        mean.iter_mut().for_each(|m| *m /= n);
        self.proxy.apply(&mean)
    }

    /// Router margin of the expert for a window, and whether it is chosen.
    fn score(&self, window: &[usize]) -> (f32, bool) {
        let logits = self.router.matvec(&self.input(window));
        let chosen = route_logits(&logits, self.k)
            .iter()
            .any(|&(i, _)| i == self.expert);
        (router_margin(&logits, self.expert, self.k), chosen)
    }

    /// One walk: search a routed starting window, then keep every `thin`-th
    /// accepted window until `per_walk` distinct windows are kept.
    fn walk(&self, set: &TokenSet, s: &WalkSettings, seed: u64) -> (Vec<Vec<usize>>, WalkStats) {
        let mut rng = Rng::new(seed);
        let mut st = WalkStats {
            walks: 1,
            best_margin: f32::NEG_INFINITY,
            ..Default::default()
        };
        // Starting window: the best of many random affinity windows, then
        // greedy single-token improvements until the router chooses it.
        let mut best: Option<(Vec<usize>, f32, bool)> = None;
        for _ in 0..2048 {
            let w: Vec<usize> = (0..s.width).map(|_| set.draw(&mut rng, true)).collect();
            let (m, c) = self.score(&w);
            st.evaluations += 1;
            if best.as_ref().is_none_or(|b| m > b.1) {
                best = Some((w, m, c));
            }
        }
        let (mut w, mut m, mut chosen) = best.expect("searched at least one window");
        'climb: for _ in 0..16 {
            let mut improved = false;
            for pos in 0..s.width {
                if chosen {
                    break 'climb;
                }
                let mut cand = w.clone();
                for _ in 0..32 {
                    cand[pos] = set.draw(&mut rng, false);
                    let (cm, cc) = self.score(&cand);
                    st.evaluations += 1;
                    if cm > m {
                        (w, m, chosen, improved) = (cand.clone(), cm, cc, true);
                    }
                }
            }
            if !improved {
                break;
            }
        }
        st.best_margin = m;
        if !chosen {
            return (Vec::new(), st);
        }
        st.walks_started = 1;
        let mut kept: Vec<Vec<usize>> = Vec::with_capacity(s.per_walk);
        let mut seen: HashSet<Vec<usize>> = HashSet::new();
        while kept.len() < s.per_walk && st.proposals < s.max_steps {
            let mut next = w.clone();
            let pos = (rng.next_u64() % s.width as u64) as usize;
            next[pos] = set.draw(&mut rng, false);
            st.proposals += 1;
            st.evaluations += 1;
            if self.score(&next).1 {
                w = next;
                st.accepted += 1;
                if st.accepted.is_multiple_of(s.thin) {
                    let mut key = w.clone();
                    key.sort_unstable();
                    if seen.insert(key) {
                        kept.push(w.clone());
                    }
                }
            }
        }
        (kept, st)
    }
}

/// Calibration windows, held-out windows and the sampler's statistics.
pub type RoutedWindows = (Vec<Vec<u32>>, Vec<Vec<u32>>, WalkStats);

/// Context windows (token lists) that `layer`'s router sends to expert `e`,
/// for calibration and for held-out checks, sampled from the expert's
/// routing region (see the module documentation). `margins` holds the
/// expert's single-token margin for every token of the vocabulary; tokens
/// whose margin is minus infinity (for example unused tokens left out of
/// the pool) are never placed in a window.
pub fn routed_windows(
    g: &mut Gguf,
    layer: usize,
    proxy: &FfnInputProxy,
    expert: usize,
    margins: &[f32],
    s: &WalkSettings,
) -> io::Result<RoutedWindows> {
    let router = import_router(g, layer)?;
    let k = moe_layout(g, layer).map_or(8, |m| m.experts_used);
    let vocab = margins.len();
    // Affinity tokens by margin, alternately to the two halves; uniform
    // tokens (not already affinity tokens) likewise.
    // Tokens with a margin of minus infinity are excluded.
    let usable = |t: u32| margins[t as usize] != f32::NEG_INFINITY;
    let mut order: Vec<u32> = (0..vocab as u32).filter(|&t| usable(t)).collect();
    let available = order.len();
    order.sort_by(|&a, &b| margins[b as usize].total_cmp(&margins[a as usize]));
    let affinity: Vec<u32> = order.iter().take(s.affinity).copied().collect();
    let chosen: HashSet<u32> = affinity.iter().copied().collect();
    let mut rng = Rng::new(s.seed ^ ((expert as u64) << 20));
    let mut uniform: Vec<u32> = Vec::with_capacity(s.uniform);
    let mut taken = HashSet::new();
    while uniform.len() < s.uniform.min(available - affinity.len()) {
        let t = (rng.next_u64() % vocab as u64) as u32;
        if usable(t) && !chosen.contains(&t) && taken.insert(t) {
            uniform.push(t);
        }
    }
    let tokens: Vec<u32> = affinity.iter().chain(&uniform).copied().collect();
    let mut sorted: Vec<(u32, usize)> = tokens.iter().copied().zip(0..).collect();
    sorted.sort_unstable();
    let ids: Vec<u32> = sorted.iter().map(|x| x.0).collect();
    let rows = embeddings(g, &ids)?;
    let mut emb = vec![Vec::new(); tokens.len()];
    for ((_, slot), row) in sorted.into_iter().zip(rows) {
        emb[slot] = row;
    }
    let na = affinity.len();
    let half = |range: std::ops::Range<usize>, parity: usize| -> Vec<usize> {
        range.filter(|i| i % 2 == parity).collect()
    };
    let (aff_c, aff_h) = (half(0..na, 0), half(0..na, 1));
    let (uni_c, uni_h) = (half(na..tokens.len(), 0), half(na..tokens.len(), 1));
    let cal_set = TokenSet {
        affinity: &aff_c,
        uniform: &uni_c,
    };
    let held_set = TokenSet {
        affinity: &aff_h,
        uniform: &uni_h,
    };
    let walker = Walker {
        emb: &emb,
        proxy,
        router: &router,
        expert,
        k,
    };
    let walks = s.calibration_walks + s.held_out_walks;
    let results: Vec<(Vec<Vec<usize>>, WalkStats)> = (0..walks)
        .into_par_iter()
        .map(|i| {
            let set = if i < s.calibration_walks {
                &cal_set
            } else {
                &held_set
            };
            walker.walk(set, s, s.seed ^ ((expert as u64) << 32) ^ (i as u64 + 1))
        })
        .collect();
    let mut stats = WalkStats {
        best_margin: f32::NEG_INFINITY,
        ..Default::default()
    };
    let (mut calib, mut held) = (Vec::new(), Vec::new());
    for (i, (kept, st)) in results.into_iter().enumerate() {
        stats.walks += st.walks;
        stats.walks_started += st.walks_started;
        stats.evaluations += st.evaluations;
        stats.accepted += st.accepted;
        stats.proposals += st.proposals;
        stats.best_margin = stats.best_margin.max(st.best_margin);
        let as_tokens = kept
            .into_iter()
            .map(|w| w.into_iter().map(|t| tokens[t]).collect::<Vec<u32>>());
        if i < s.calibration_walks {
            calib.extend(as_tokens);
        } else {
            held.extend(as_tokens);
        }
    }
    Ok((calib, held, stats))
}

/// Proxy FFN inputs for context windows: the mean of each window's token
/// embeddings through the layer's pre-FFN transform.
pub fn window_inputs(
    g: &mut Gguf,
    proxy: &FfnInputProxy,
    windows: &[Vec<u32>],
) -> io::Result<Vec<Vec<f32>>> {
    windows
        .iter()
        .map(|w| {
            let rows = g.tensor_rows_f32(
                "token_embd.weight",
                &w.iter().map(|&t| t as u64).collect::<Vec<_>>(),
            )?;
            let mut mean = vec![0.0f32; rows[0].len()];
            for r in &rows {
                for (m, v) in mean.iter_mut().zip(r) {
                    *m += v;
                }
            }
            let n = rows.len() as f32;
            mean.iter_mut().for_each(|m| *m /= n);
            Ok(proxy.apply(&mean))
        })
        .collect()
}

/// Check one routed expert on windows from [`routed_windows`].
#[allow(clippy::too_many_arguments)]
pub fn check_windows(
    g: &mut Gguf,
    layer: usize,
    expert: usize,
    routed_tokens: usize,
    proxy: &FfnInputProxy,
    calibration: &[Vec<u32>],
    held_out: &[Vec<u32>],
    curve: &MeasuredCurve,
    s: CheckSettings,
    width: usize,
) -> Result<BlockCheck, String> {
    let block = FfnBlock::Expert(expert);
    let label = block.label(layer);
    if calibration.len() < s.min_calibration || held_out.is_empty() {
        return Err(format!(
            "{label}: the routing-region walks found {} calibration and {} held-out windows ({} + 1 needed)",
            calibration.len(),
            held_out.len(),
            s.min_calibration
        ));
    }
    let ffn = import_block(g, layer, block).map_err(|e| format!("{label}: {e}"))?;
    let calib = window_inputs(g, proxy, calibration).map_err(|e| format!("{label}: {e}"))?;
    let held = window_inputs(g, proxy, held_out).map_err(|e| format!("{label}: {e}"))?;
    let c = check_mesh(&ffn.mlp, ffn.activation, &calib, &held, curve, s.headroom);
    Ok(BlockCheck::new(
        block,
        format!("routed {width}-token windows"),
        routed_tokens,
        &calib,
        &held,
        &c,
        held_out.get(c.worst.index).cloned().unwrap_or_default(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_pools_are_distinct_sorted_and_deterministic() {
        let a = token_pool(1000, 100, 7);
        assert_eq!(a.len(), 100);
        assert!(a.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(a, token_pool(1000, 100, 7));
        assert_ne!(a, token_pool(1000, 100, 8));
        assert_eq!(token_pool(5, 9, 1), vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn held_out_and_calibration_sets_are_disjoint() {
        let c: Vec<u32> = (0..50).map(|i| i * 3).collect();
        let (cal, held) = split(&c, 30, 10, 4);
        assert_eq!((cal.len(), held.len()), (30, 10));
        assert!(held.iter().all(|h| !cal.contains(h)));
        assert!(cal.iter().chain(&held).all(|t| c.contains(t)));
        let (cal, held) = split(&c, 100, 10, 4);
        assert_eq!((cal.len(), held.len()), (40, 10));
    }

    #[test]
    fn router_margin_is_positive_exactly_for_chosen_experts() {
        let logits = [0.5f32, 3.0, -1.0, 2.0, 1.0];
        for e in 0..5 {
            let chosen = route_logits(&logits, 2).iter().any(|c| c.0 == e);
            assert_eq!(router_margin(&logits, e, 2) > 0.0, chosen, "expert {e}");
        }
        assert_eq!(router_margin(&logits, 3, 2), 1.0);
        assert_eq!(router_margin(&logits, 4, 2), -1.0);
    }
}

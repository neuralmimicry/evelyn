//! QSA, the sparse attention of Qwen4's full-attention layers.
//!
//! A lightning indexer picks which earlier tokens a full-attention layer
//! reads. Tokens are grouped in blocks ("pools") of `kpool` consecutive
//! positions. When a block completes, its pooled key is formed once: the
//! mean of the block's raw indexer keys (`index_k_proj · x`), RMS-normalised
//! with `index_k_norm` and rotated to the block's first position. Each token
//! projects `heads` indexer queries (`index_q_proj · x`, per-head RMSNorm with
//! `index_q_norm`, rotated to the token's position) and scores every
//! complete block that ends at or before it:
//!
//! `score = sum over heads of relu(q_h · pooled) / sqrt(dim)`.
//!
//! The token attends to the cells of the `top_k / kpool` best blocks plus
//! the cells of its own incomplete block (the "tail", up to and including
//! itself). Below `top_k` tokens every complete block is kept, so the layer
//! is dense causal attention; past it the selection is sparse.
//!
//! This follows `build_qsa_sel` (`src/models/qwen4exp.cpp`) and the k-pool
//! inputs of `llama_memory_hybrid_idx` (by order, tail kept) in llama.cpp
//! b13141. One difference is documented rather than copied: llama.cpp picks
//! the top blocks with `std::partial_sort`, which leaves the order of equal
//! scores to the C++ library; here equal scores go to the earlier block.

use crate::dense::dot;
use crate::qmatrix::QMatrix;
use crate::runtime::{Rope, rms_norm};

/// The indexer weights of one full-attention layer.
#[derive(Clone, Debug)]
pub struct Indexer {
    pub q_proj: QMatrix,
    pub k_proj: QMatrix,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub heads: usize,
    pub dim: usize,
    /// Token budget (`attention.indexer.top_k`): `top_k / kpool` blocks.
    pub top_k: usize,
    /// Block length (`attention.compress_ratios` of the layer).
    pub kpool: usize,
}

/// Per-session indexer cache of one layer: raw keys per token and the
/// pooled key of every complete block.
#[derive(Clone, Debug, Default)]
pub struct IndexerState {
    raw: Vec<f32>,
    pooled: Vec<f32>,
}

/// What the indexer decided for one token.
#[derive(Clone, Debug)]
pub struct Selection {
    /// This token's raw indexer key.
    pub k_raw: Vec<f32>,
    /// The pooled key of the block this token completed, if it did.
    pub pooled_new: Option<Vec<f32>>,
    /// Normalised, rotated indexer queries, `[heads][dim]`.
    pub q: Vec<f32>,
    /// Score of every visible block, oldest first.
    pub scores: Vec<f32>,
    /// The chosen blocks, best first.
    pub pools: Vec<usize>,
    /// Positions the token attends to, ascending.
    pub cells: Vec<usize>,
}

impl Indexer {
    /// Index the token at `pos` (positions count from 0 in the session)
    /// with layer input `x`, and choose the cells it attends to.
    pub fn select(
        &self,
        state: &mut IndexerState,
        x: &[f32],
        pos: usize,
        rope: &Rope,
        eps: f32,
    ) -> Selection {
        let (dim, kpool) = (self.dim, self.kpool);
        assert_eq!(
            state.raw.len(),
            pos * dim,
            "indexer state out of step with the session"
        );
        let k_raw = self.k_proj.matvec(x);
        state.raw.extend_from_slice(&k_raw);
        let mut pooled_new = None;
        if (pos + 1).is_multiple_of(kpool) {
            let block = pos / kpool;
            let mut mean = vec![0.0f32; dim];
            for member in 0..kpool {
                let at = (block * kpool + member) * dim;
                for (m, v) in mean.iter_mut().zip(&state.raw[at..at + dim]) {
                    *m += v;
                }
            }
            for m in &mut mean {
                *m *= 1.0 / kpool as f32;
            }
            let mut key = rms_norm(&mean, &self.k_norm, eps);
            rope.apply(&mut key, 1, dim, block * kpool);
            state.pooled.extend_from_slice(&key);
            pooled_new = Some(key);
        }

        let mut q = self.q_proj.matvec(x);
        for h in 0..self.heads {
            let normed = rms_norm(&q[h * dim..(h + 1) * dim], &self.q_norm, eps);
            q[h * dim..(h + 1) * dim].copy_from_slice(&normed);
        }
        rope.apply(&mut q, self.heads, dim, pos);

        let visible = (pos + 1) / kpool;
        debug_assert_eq!(state.pooled.len(), visible * dim);
        let scale = 1.0 / (dim as f32).sqrt();
        let scores: Vec<f32> = (0..visible)
            .map(|b| {
                let key = &state.pooled[b * dim..(b + 1) * dim];
                (0..self.heads)
                    .map(|h| dot(&q[h * dim..(h + 1) * dim], key).max(0.0) * scale)
                    .sum()
            })
            .collect();
        let mut pools: Vec<usize> = (0..visible).collect();
        pools.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        pools.truncate((self.top_k / kpool).min(visible));
        let mut cells: Vec<usize> = pools
            .iter()
            .flat_map(|&b| b * kpool..(b + 1) * kpool)
            .chain(visible * kpool..=pos)
            .collect();
        cells.sort_unstable();
        Selection {
            k_raw,
            pooled_new,
            q,
            scores,
            pools,
            cells,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn indexer(top_k: usize) -> Indexer {
        // one head of width 2; the key is the input, the query a fixed axis
        Indexer {
            q_proj: QMatrix::from_f32(2, 2, &[1.0, 0.0, 0.0, 1.0]),
            k_proj: QMatrix::from_f32(2, 2, &[1.0, 0.0, 0.0, 1.0]),
            q_norm: vec![1.0; 2],
            k_norm: vec![1.0; 2],
            heads: 1,
            dim: 2,
            top_k,
            kpool: 2,
        }
    }

    #[test]
    fn keeps_every_block_below_the_budget_and_the_tail() {
        let ix = indexer(8);
        let rope = Rope::none();
        let mut st = IndexerState::default();
        for pos in 0..5 {
            let s = ix.select(&mut st, &[1.0, 0.5], pos, &rope, 1e-6);
            assert_eq!(s.cells, (0..=pos).collect::<Vec<_>>(), "pos {pos}");
            assert_eq!(s.pooled_new.is_some(), pos % 2 == 1);
        }
    }

    #[test]
    fn picks_the_best_blocks_past_the_budget() {
        let ix = indexer(2);
        let rope = Rope::none();
        let mut st = IndexerState::default();
        // block 0 points along the query, block 1 against it, block 2 along it
        let inputs = [[1.0, 0.1], [1.0, 0.1], [-1.0, 0.1], [-1.0, 0.1], [1.0, 0.2]];
        let mut last = None;
        for (pos, x) in inputs.iter().enumerate() {
            last = Some(ix.select(&mut st, x, pos, &rope, 1e-6));
        }
        let s = last.unwrap();
        assert_eq!(s.scores.len(), 2);
        assert_eq!(s.pools.len(), 1);
        // the token's query is along +x, so block 0 wins; the tail is itself
        assert_eq!(s.pools, vec![0]);
        assert_eq!(s.cells, vec![0, 1, 4]);
    }
}

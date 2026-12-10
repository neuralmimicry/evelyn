//! Parity with llama.cpp b13141 on a tiny Qwen4 (`qwen4exp`) model.
//!
//! `tests/fixtures/qwen4-tiny/` holds a randomly initialised 8-layer model
//! built from the Hugging Face reference (`tools/qwen4-oracle/regen.sh`)
//! and llama.cpp's run of it: a 16-token prompt then 32 greedy tokens, one
//! token per decode, with the named graph tensors of every step. The tiny
//! model has every Qwen4 piece: gated delta (linear) attention, full
//! attention with the sparse-attention indexer (QSA), mixture-of-experts
//! feed-forward blocks with a gated shared expert, hyper-connections and
//! the per-layer n-gram embedding (PLE) with its convolution.
//!
//! The piece tests replay llama.cpp's tokens ([`oracle::replay`]) and
//! check every intermediate the oracle recorded, named as llama.cpp names
//! them, once with errors accumulating through the layers and once fed
//! llama.cpp's own block inputs ([`Mode::Forced`]); the greedy test runs
//! Evelyn on its own and requires the same 32 tokens.

use evelyn::oracle::{self, Mode, Step};
use evelyn::runtime::{DenseFfn, Model, Session, argmax};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen4-tiny");
const PROMPT: usize = 16;
const GENERATED: usize = 32;
/// Relative (RMS-normalised) error allowed for continuous tensors: both
/// sides compute in f32, so differences are rounding-order only.
const TOLERANCE: f32 = 1e-4;

fn model() -> Model {
    Model::load(&format!("{DIR}/qwen4-tiny.gguf")).expect("load the tiny qwen4exp model")
}

fn oracle_steps() -> Vec<Step> {
    let steps = oracle::read(format!("{DIR}/oracle.bin")).expect("read the oracle dump");
    assert_eq!(steps.len(), PROMPT + GENERATED - 1);
    steps
}

#[test]
fn every_qwen4_piece_matches_llama_cpp_under_teacher_forcing() {
    let model = model();
    let steps = oracle_steps();
    let report =
        oracle::replay(&model, &steps, GENERATED, &DenseFfn(&model), |_, _| {}).expect("replay");
    eprintln!("{report}");
    // Every piece must have been exercised and compared.
    for kind in [
        "ple_embd",
        "ple_gate",
        "ple_gated_value",
        "ple_conv_out",
        "hc_inject",
        "hc_mixed",
        "attn_output",
        "linear_attn_out",
        "indexer_k_raw",
        "indexer_pool_k_new",
        "indexer_q",
        "indexer_score",
        "indexer_top_k",
        "attn_pregate",
        "ffn_moe_logits",
        "ffn_moe_probs",
        "ffn_moe_topk",
        "ffn_moe_weights_norm",
        "ffn_moe_out",
        "ffn_out",
        "l_last",
        "result_norm",
    ] {
        assert!(report.traced.contains(kind), "Evelyn never traced {kind}");
        if !matches!(kind, "ffn_moe_topk" | "indexer_top_k") {
            assert!(report.worst.contains_key(kind), "{kind} was never compared");
        }
    }
    assert!(report.failures.is_empty(), "{:?}", report.failures);
    assert!(
        report.selection_mismatches.is_empty(),
        "{:?}",
        report.selection_mismatches
    );
    for (kind, (e, step, name)) in &report.worst {
        assert!(
            *e < TOLERANCE,
            "{kind}: relative error {e:.2e} at step {step} ({name})"
        );
    }
    assert_eq!(report.greedy.len(), GENERATED);
    assert!(report.greedy_identical());
}

#[test]
fn each_piece_matches_llama_cpp_on_llama_cpp_inputs() {
    // Fed llama.cpp's own block inputs and layer outputs, each piece's
    // error is its own, not accumulated over the layers before it.
    let model = model();
    let steps = oracle_steps();
    let report = oracle::replay_with(
        &model,
        &steps,
        GENERATED,
        &DenseFfn(&model),
        Mode::Forced,
        |_, _| {},
    )
    .expect("forced replay");
    assert!(report.failures.is_empty(), "{:?}", report.failures);
    assert!(report.selection_mismatches.is_empty());
    assert!(report.max_error() < 1e-5, "{report}");
    assert!(report.greedy_identical());
}

#[test]
fn greedy_generation_matches_llama_cpp_for_32_tokens() {
    let model = model();
    let steps = oracle_steps();
    let ffn = DenseFfn(&model);
    let mut session = Session::new(&model);
    let mut logits = Vec::new();
    for step in &steps[..PROMPT] {
        logits = session.step(step.tokens[0], &ffn).expect("prompt step");
    }
    let mut ours = Vec::with_capacity(GENERATED);
    for i in 0..GENERATED {
        let next = argmax(&logits);
        ours.push(next);
        if i + 1 < GENERATED {
            logits = session.step(next, &ffn).expect("generation step");
        }
    }
    let mut theirs: Vec<u32> = steps[PROMPT..].iter().map(|s| s.tokens[0]).collect();
    theirs.push(argmax(steps.last().unwrap().logits()));
    assert_eq!(ours, theirs, "greedy tokens differ from llama.cpp b13141");
    // The dense reference path computed every expert block.
    assert!(session.blocks_from_weights.iter().sum::<u64>() > 0);
}

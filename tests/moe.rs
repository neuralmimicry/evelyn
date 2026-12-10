//! Mixture-of-experts import, split checkpoints and the runtime
//! compatibility gate, on small synthetic GGUF files laid out like Qwen4
//! (`qwen4exp`): router, expert banks `[inner, rows, experts]` and a gated
//! shared expert.

use evelyn::compat::{Conversion, assess};
use evelyn::gguf::Gguf;
use evelyn::import::{FfnBlock, import_block, import_ffn, import_router, moe_layout, route};
use evelyn::runtime::Model;
use std::io;
use std::path::{Path, PathBuf};

enum Kv {
    U32(u32),
    Str(&'static str),
    I32s(Vec<i32>),
}

struct T {
    name: String,
    dims: Vec<u64>,
    data: Vec<f32>,
}

fn t(name: &str, dims: &[u64], f: impl Fn(usize) -> f32) -> T {
    let n: u64 = dims.iter().product();
    T {
        name: name.into(),
        dims: dims.to_vec(),
        data: (0..n as usize).map(f).collect(),
    }
}

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

/// Write a GGUF v3 file with F32 tensors and 32-byte alignment.
fn write_gguf(path: &Path, kv: &[(&str, Kv)], tensors: &[T]) {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((kv.len() as u64).to_le_bytes());
    for (k, v) in kv {
        put_str(&mut b, k);
        match v {
            Kv::U32(x) => {
                b.extend(4u32.to_le_bytes());
                b.extend(x.to_le_bytes());
            }
            Kv::Str(s) => {
                b.extend(8u32.to_le_bytes());
                put_str(&mut b, s);
            }
            Kv::I32s(v) => {
                b.extend(9u32.to_le_bytes());
                b.extend(5u32.to_le_bytes());
                b.extend((v.len() as u64).to_le_bytes());
                for x in v {
                    b.extend(x.to_le_bytes());
                }
            }
        }
    }
    let mut offset = 0u64;
    for t in tensors {
        put_str(&mut b, &t.name);
        b.extend((t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(0u32.to_le_bytes()); // F32
        b.extend(offset.to_le_bytes());
        offset = (offset + t.data.len() as u64 * 4).div_ceil(32) * 32;
    }
    b.resize(b.len().div_ceil(32) * 32, 0);
    for t in tensors {
        let start = b.len();
        for v in &t.data {
            b.extend(v.to_le_bytes());
        }
        b.resize(start + (b.len() - start).div_ceil(32) * 32, 0);
    }
    std::fs::write(path, b).unwrap();
}

const MODEL: u64 = 4;
const HIDDEN: u64 = 2;
const EXPERTS: u64 = 3;

/// Value of element `i` of expert bank `bank`: distinct per element so a
/// wrong slice is caught.
fn bank(bank: usize) -> impl Fn(usize) -> f32 {
    move |i| (bank * 1000 + i) as f32
}

/// A two-shard MoE checkpoint: header, router and shared expert in shard 1,
/// the expert banks in shard 2. `extra` adds tensors to shard 2.
fn moe_checkpoint(dir: &Path, arch: &'static str, extra: Vec<T>) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let first = dir.join("tiny-00001-of-00002.gguf");
    // Router: expert e's logit is x . row e. Row 2 is the largest for a
    // positive input, then row 0, then row 1.
    let router = [
        0.1f32, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    ];
    let mut second = vec![
        t(
            "blk.0.ffn_gate_exps.weight",
            &[MODEL, HIDDEN, EXPERTS],
            bank(1),
        ),
        t(
            "blk.0.ffn_up_exps.weight",
            &[MODEL, HIDDEN, EXPERTS],
            bank(2),
        ),
        t(
            "blk.0.ffn_down_exps.weight",
            &[HIDDEN, MODEL, EXPERTS],
            bank(3),
        ),
    ];
    second.extend(extra);
    let shard1 = vec![
        t("token_embd.weight", &[MODEL, 5], |i| (i % 7) as f32 - 3.0),
        t("blk.0.ffn_gate_inp.weight", &[MODEL, EXPERTS], |i| {
            router[i]
        }),
        t("blk.0.ffn_gate_shexp.weight", &[MODEL, HIDDEN], bank(4)),
        t("blk.0.ffn_up_shexp.weight", &[MODEL, HIDDEN], bank(5)),
        t("blk.0.ffn_down_shexp.weight", &[HIDDEN, MODEL], bank(6)),
        t("blk.0.ffn_gate_inp_shexp.weight", &[MODEL], |_| 0.5),
    ];
    let total = (shard1.len() + second.len()) as u32;
    let block_count = format!("{arch}.block_count").leak();
    let used = format!("{arch}.expert_used_count").leak();
    let width = format!("{arch}.embedding_length").leak();
    let heads = format!("{arch}.attention.head_count").leak();
    write_gguf(
        &first,
        &[
            ("general.architecture", Kv::Str(arch)),
            (block_count, Kv::U32(1)),
            (used, Kv::U32(2)),
            (width, Kv::U32(MODEL as u32)),
            (heads, Kv::U32(1)),
            ("split.no", Kv::U32(0)),
            ("split.count", Kv::U32(2)),
            ("split.tensors.count", Kv::U32(total)),
        ],
        &shard1,
    );
    write_gguf(
        &dir.join("tiny-00002-of-00002.gguf"),
        &[
            ("split.no", Kv::U32(1)),
            ("split.count", Kv::U32(2)),
            ("split.tensors.count", Kv::U32(total)),
        ],
        &second,
    );
    first
}

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("evelyn-moe-{name}-{}", std::process::id()))
}

#[test]
fn split_checkpoint_opens_from_its_first_shard() {
    let dir = tmp("split");
    let first = moe_checkpoint(&dir, "qwen35moe", vec![]);
    let mut g = Gguf::open(&first).unwrap();
    assert_eq!(g.shard_count(), 2);
    assert_eq!(g.tensors.len(), 9);
    assert_eq!(g.tensors["blk.0.ffn_up_exps.weight"].shard, 1);
    // Data from both shards reads back exactly.
    assert_eq!(
        g.tensor_f32("blk.0.ffn_gate_inp_shexp.weight").unwrap(),
        vec![0.5; 4]
    );
    let up = g.tensor_f32("blk.0.ffn_up_exps.weight").unwrap();
    assert_eq!(up.len(), 24);
    assert_eq!(up[23], 2023.0);
    // Opening a later shard alone is refused.
    let err = Gguf::open(dir.join("tiny-00002-of-00002.gguf"))
        .err()
        .unwrap();
    assert!(err.to_string().contains("first shard"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn split_checkpoint_errors_are_explicit() {
    let dir = tmp("split-missing");
    let first = moe_checkpoint(&dir, "qwen35moe", vec![]);
    std::fs::remove_file(dir.join("tiny-00002-of-00002.gguf")).unwrap();
    let err = Gguf::open(&first).err().unwrap();
    assert_eq!(err.kind(), io::ErrorKind::NotFound);
    assert!(
        err.to_string().contains("tiny-00002-of-00002.gguf"),
        "{err}"
    );
    std::fs::remove_dir_all(&dir).ok();

    // A first shard that does not follow the -00001-of-0000N naming.
    let dir = tmp("split-name");
    let first = moe_checkpoint(&dir, "qwen35moe", vec![]);
    let renamed = dir.join("renamed.gguf");
    std::fs::rename(&first, &renamed).unwrap();
    let err = Gguf::open(&renamed).err().unwrap();
    assert!(err.to_string().contains("-00001-of-00002.gguf"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn moe_layout_and_sizes() {
    let dir = tmp("layout");
    let first = moe_checkpoint(&dir, "qwen35moe", vec![]);
    let g = Gguf::open(&first).unwrap();
    let m = moe_layout(&g, 0).unwrap();
    assert_eq!(
        (m.model, m.experts, m.experts_used, m.expert_hidden),
        (4, 3, 2, 2)
    );
    assert_eq!(m.shared_hidden, Some(2));
    assert!(m.shared_gated);
    assert_eq!(m.expert_weights(), 24);
    assert_eq!(m.layer_weights(), 3 * 24 + 24);
    assert_eq!(m.active_hidden(), 2 * 2 + 2);
    assert!(moe_layout(&g, 1).is_none());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn one_expert_is_imported_as_a_gated_ffn() {
    let dir = tmp("expert");
    let first = moe_checkpoint(&dir, "qwen35moe", vec![]);
    let mut g = Gguf::open(&first).unwrap();
    let e1 = import_block(&mut g, 0, FfnBlock::Expert(1)).unwrap();
    // gate bank [4, 2, 3]: expert 1 is elements 8..16, as 2 rows of 4.
    assert_eq!((e1.mlp.gate.inputs, e1.mlp.gate.outputs), (4, 2));
    let want: Vec<f32> = (8..16).map(|i| (1000 + i) as f32).collect();
    assert_eq!(e1.mlp.gate.weights, want);
    let want: Vec<f32> = (8..16).map(|i| (2000 + i) as f32).collect();
    assert_eq!(e1.mlp.up.weights, want);
    // down bank [2, 4, 3]: expert 1 is elements 8..16, as 4 rows of 2.
    assert_eq!((e1.mlp.down.inputs, e1.mlp.down.outputs), (2, 4));
    let want: Vec<f32> = (8..16).map(|i| (3000 + i) as f32).collect();
    assert_eq!(e1.mlp.down.weights, want);
    assert!(e1.mlp.gate.bias.iter().all(|b| *b == 0.0));
    assert_eq!(e1.activation_name, "silu");
    assert!(e1.norm.is_none());

    let last = import_block(&mut g, 0, FfnBlock::Expert(2)).unwrap();
    assert_eq!(last.mlp.down.weights[7], 3023.0);
    let shared = import_block(&mut g, 0, FfnBlock::Shared).unwrap();
    assert_eq!(shared.mlp.gate.weights[0], 4000.0);
    assert_eq!((shared.mlp.down.inputs, shared.mlp.down.outputs), (2, 4));

    let err = import_block(&mut g, 0, FfnBlock::Expert(3)).err().unwrap();
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    let err = import_ffn(&mut g, 0).err().unwrap();
    assert_eq!(err.kind(), io::ErrorKind::Unsupported);
    assert!(err.to_string().contains("mixture-of-experts"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn router_picks_the_top_k_experts() {
    let dir = tmp("route");
    let first = moe_checkpoint(&dir, "qwen35moe", vec![]);
    let mut g = Gguf::open(&first).unwrap();
    let router = import_router(&mut g, 0).unwrap();
    let r = route(&router, &[1.0, 1.0, 1.0, 1.0], 2);
    assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![2, 0]);
    // Softmax over logits 4.0 and 0.4, renormalised over the two chosen.
    let w2 = 1.0 / (1.0 + (-3.6f32).exp());
    assert!((r[0].1 - w2).abs() < 1e-6);
    assert!((r[0].1 + r[1].1 - 1.0).abs() < 1e-6);
    // Ties break towards the lower index.
    let r = route(&router, &[0.0; 4], 3);
    assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![0, 1, 2]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn block_selectors_parse() {
    assert_eq!(FfnBlock::parse_selector("18"), Ok((18, FfnBlock::Dense)));
    assert_eq!(
        FfnBlock::parse_selector("3:255"),
        Ok((3, FfnBlock::Expert(255)))
    );
    assert_eq!(
        FfnBlock::parse_selector("0:shared"),
        Ok((0, FfnBlock::Shared))
    );
    assert!(FfnBlock::parse_selector("x").is_err());
    assert!(FfnBlock::parse_selector("1:y").is_err());
    assert_eq!(FfnBlock::Expert(7).label(2), "layer2-expert7");
    assert_eq!(FfnBlock::Shared.label(2), "layer2-shared");
    assert_eq!(FfnBlock::Dense.label(2), "layer2");
}

/// The Qwen4 feature tensors of [`moe_checkpoint`]'s `extra` argument.
fn qwen4_feature_tensors() -> Vec<T> {
    vec![
        t("blk.0.hc_attn_up.weight", &[2, 8], |_| 0.0),
        t("blk.0.indexer.q_proj.weight", &[MODEL, 2], |_| 0.0),
        t("per_layer_token_embd.weight", &[2, 5], |_| 0.0),
        t("blk.0.attn_qkv_gate.weight", &[MODEL, 4], |_| 0.0),
        t("blk.0.ssm_beta_alpha.weight", &[MODEL, 2], |_| 0.0),
    ]
}

#[test]
fn qwen4_features_are_runtime_ready_in_qwen4exp_only() {
    // In qwen4exp (llama.cpp b13141 semantics) the runtime implements them:
    // no gaps, and loading gets past the gate (failing later on the
    // tensors this sketch lacks, not as unsupported).
    let dir = tmp("qwen4");
    let first = moe_checkpoint(&dir, "qwen4exp", qwen4_feature_tensors());
    let c = assess(&Gguf::open(&first).unwrap());
    assert_eq!((c.layers, c.moe_layers, c.dense_layers), (1, 1, 0));
    assert!(matches!(c.conversion, Conversion::ExpertBanks(_)));
    assert!(c.runtime_ready(), "{:?}", c.runtime_gaps);
    let err = Model::load(first.to_str().unwrap()).err().unwrap();
    assert_ne!(err.kind(), io::ErrorKind::Unsupported, "{err}");
    std::fs::remove_dir_all(&dir).ok();

    // The same tensors in another architecture are gaps, and refused.
    let dir = tmp("qwen4-other-arch");
    let first = moe_checkpoint(&dir, "futuremoe", qwen4_feature_tensors());
    let c = assess(&Gguf::open(&first).unwrap());
    assert!(!c.runtime_ready());
    let gaps = c.runtime_gaps.join("\n");
    for want in [
        "mixture-of-experts",
        "hyper-connection",
        "sparse-attention indexer",
        "per-layer n-gram embeddings",
        "fused gated-delta",
    ] {
        assert!(gaps.contains(want), "missing {want:?} in {gaps}");
    }
    let err = Model::load(first.to_str().unwrap()).err().unwrap();
    assert_eq!(err.kind(), io::ErrorKind::Unsupported);
    let msg = err.to_string();
    assert!(
        msg.contains("futuremoe") && msg.contains("hyper-connection"),
        "{msg}"
    );
    std::fs::remove_dir_all(&dir).ok();

    // Fused gate/up expert banks are not split yet, in any architecture.
    let dir = tmp("qwen4-gate-up");
    let mut extra = qwen4_feature_tensors();
    extra.push(t(
        "blk.0.ffn_gate_up_exps.weight",
        &[MODEL, 2 * HIDDEN, EXPERTS],
        |_| 0.0,
    ));
    let first = moe_checkpoint(&dir, "qwen4exp", extra);
    let c = assess(&Gguf::open(&first).unwrap());
    assert_eq!(
        c.runtime_gaps,
        vec!["fused gate/up expert banks (ffn_gate_up_exps)".to_string()]
    );
    let err = Model::load(first.to_str().unwrap()).err().unwrap();
    assert_eq!(err.kind(), io::ErrorKind::Unsupported);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn dense_checkpoints_stay_runtime_ready() {
    let dir = tmp("dense");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("dense.gguf");
    write_gguf(
        &p,
        &[
            ("general.architecture", Kv::Str("qwen3")),
            ("qwen3.block_count", Kv::U32(1)),
        ],
        &[
            t("blk.0.ffn_gate.weight", &[MODEL, HIDDEN], |_| 0.0),
            t("blk.0.ffn_up.weight", &[MODEL, HIDDEN], |_| 0.0),
            t("blk.0.ffn_down.weight", &[HIDDEN, MODEL], |_| 0.0),
        ],
    );
    let c = assess(&Gguf::open(&p).unwrap());
    assert_eq!(c.conversion, Conversion::DenseLayers);
    assert!(c.runtime_ready(), "{:?}", c.runtime_gaps);
    std::fs::remove_dir_all(&dir).ok();
}

/// Deterministic pseudo-random values in `[-scale, scale)`.
fn noise(seed: u64, scale: f32) -> impl Fn(usize) -> f32 {
    move |i| {
        let mut x = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03);
        x ^= x >> 31;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 29;
        ((x >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    }
}

const HC_WIDTH: u64 = 16;
const HC_HIDDEN: u64 = 8;
const HC_EXPERTS: u64 = 4;
const HC_STREAMS: u64 = 2;
const HC_RANK: u64 = 4;
const HC_UNUSED: u64 = 64;
const HC_VOCAB: u64 = 2048;

/// A one-layer `qwen4exp`-style checkpoint with hyper-connections (fused
/// `hc_ffn_down_inject`), a router, four experts and a gated shared expert,
/// all with smooth random weights, large enough to fit expert meshes.
fn hc_moe_checkpoint(path: &Path) {
    let (w, h, e, hc, r) = (HC_WIDTH, HC_HIDDEN, HC_EXPERTS, HC_STREAMS, HC_RANK);
    let norm = noise(2, 0.2);
    write_gguf(
        path,
        &[
            ("general.architecture", Kv::Str("qwen4exp")),
            ("qwen4exp.block_count", Kv::U32(1)),
            ("qwen4exp.expert_used_count", Kv::U32(2)),
            ("qwen4exp.hyper_connection.count", Kv::U32(hc as u32)),
            // The last HC_UNUSED rows are unused (type 5), like Qwen4's [PAD] rows.
            (
                "tokenizer.ggml.token_type",
                Kv::I32s(
                    (0..HC_VOCAB)
                        .map(|t| if t >= HC_VOCAB - HC_UNUSED { 5 } else { 1 })
                        .collect(),
                ),
            ),
        ],
        &[
            t("token_embd.weight", &[w, HC_VOCAB], noise(1, 1.0)),
            t("blk.0.hc_ffn_norm.weight", &[w, hc], move |i| 1.0 + norm(i)),
            t(
                "blk.0.hc_ffn_down_inject.weight",
                &[w * hc, r + hc],
                noise(3, 0.3),
            ),
            t("blk.0.hc_ffn_up.weight", &[r, w * hc], noise(4, 0.5)),
            t("blk.0.ffn_gate_inp.weight", &[w, e], noise(5, 1.0)),
            t("blk.0.ffn_gate_exps.weight", &[w, h, e], noise(6, 0.4)),
            t("blk.0.ffn_up_exps.weight", &[w, h, e], noise(7, 0.4)),
            t("blk.0.ffn_down_exps.weight", &[h, w, e], noise(8, 0.4)),
            t("blk.0.ffn_gate_shexp.weight", &[w, h], noise(9, 0.4)),
            t("blk.0.ffn_up_shexp.weight", &[w, h], noise(10, 0.4)),
            t("blk.0.ffn_down_shexp.weight", &[h, w], noise(11, 0.4)),
            t("blk.0.ffn_gate_inp_shexp.weight", &[w], noise(12, 0.4)),
        ],
    );
}

#[test]
fn hyper_connection_proxy_splits_the_fused_down_inject_matrix() {
    use evelyn::dense::Dense;
    use evelyn::hc::{HcMixer, init};
    use evelyn::import::{FfnInputProxy, ffn_input_proxy};
    let dir = tmp("hc-proxy");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("hc.gguf");
    hc_moe_checkpoint(&p);
    let mut g = Gguf::open(&p).unwrap();
    let proxy = ffn_input_proxy(&mut g, 0).unwrap();
    let FfnInputProxy::HyperConnection(m) = &proxy else {
        panic!("expected a hyper-connection proxy");
    };
    assert_eq!((m.streams, m.width, m.rank()), (2, 16, 4));
    // The same mixer built from separate down and inject matrices.
    let wide = (HC_WIDTH * HC_STREAMS) as usize;
    let fused = g.tensor_f32("blk.0.hc_ffn_down_inject.weight").unwrap();
    let rank = HC_RANK as usize;
    let separate = HcMixer {
        streams: 2,
        width: 16,
        norm: g.tensor_f32("blk.0.hc_ffn_norm.weight").unwrap(),
        down: Dense::new(wide, rank, fused[..rank * wide].to_vec(), vec![0.0; rank]),
        up: Dense::new(
            rank,
            wide,
            g.tensor_f32("blk.0.hc_ffn_up.weight").unwrap(),
            vec![0.0; wide],
        ),
        inject: Some(Dense::new(
            wide,
            2,
            fused[rank * wide..].to_vec(),
            vec![0.0; 2],
        )),
        eps: 1e-6,
    };
    let emb = g
        .tensor_rows_f32("token_embd.weight", &[7])
        .unwrap()
        .remove(0);
    let want = separate.mix(&init(&emb, 2));
    assert_eq!(proxy.apply(&emb), want.mixed);
    assert_eq!(m.mix(&init(&emb, 2)), want);
    assert_eq!(want.inject.as_ref().map(Vec::len), Some(2));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn expert_meshes_are_fitted_and_checked_on_routed_proxy_inputs() {
    use evelyn::curve::MeasuredCurve;
    use evelyn::experts::{CheckSettings, check_blocks, route_pool, token_pool};
    use evelyn::import::ffn_input_proxy;
    let dir = tmp("hc-experts");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("hc.gguf");
    hc_moe_checkpoint(&p);
    let mut g = Gguf::open(&p).unwrap();
    let proxy = ffn_input_proxy(&mut g, 0).unwrap();
    let pool = token_pool(HC_VOCAB as usize, HC_VOCAB as usize, 1);
    let routed = route_pool(&mut g, 0, &proxy, pool).unwrap();
    // Every token is routed to exactly k = 2 experts, as `route` chooses.
    let total: usize = routed.routed.iter().map(Vec::len).sum();
    assert_eq!(total, 2 * HC_VOCAB as usize);
    let router = import_router(&mut g, 0).unwrap();
    for tok in [0u32, 5, 1000, 2047] {
        let emb = g
            .tensor_rows_f32("token_embd.weight", &[tok as u64])
            .unwrap()
            .remove(0);
        for (e, _) in route(&router, &proxy.apply(&emb), 2) {
            assert!(routed.routed[e].binary_search(&tok).is_ok());
        }
    }
    let ranking = routed.ranking();
    assert!(
        ranking
            .windows(2)
            .all(|w| { routed.routed[w[0]].len() >= routed.routed[w[1]].len() })
    );

    let curves = MeasuredCurve::load_all(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("data/aarnn-transfer-curves.json"),
    )
    .unwrap();
    let lif = curves.iter().find(|c| c.neuron == "lif").unwrap();
    let settings = CheckSettings {
        calibration: 256,
        held_out: 32,
        min_calibration: 64,
        headroom: 2.0,
    };
    let mut blocks = vec![FfnBlock::Shared];
    blocks.extend((0..HC_EXPERTS as usize).map(FfnBlock::Expert));
    let results = check_blocks(&p, &routed, &proxy, &blocks, lif, settings, &|_| {});
    assert_eq!(results.len(), blocks.len());
    for (b, r) in blocks.iter().zip(&results) {
        let c = r.as_ref().unwrap();
        assert_eq!(c.block, *b);
        assert_eq!((c.held_out, c.calibration.min(256)), (32, c.calibration));
        assert!(c.gate_met && c.up_met, "{c:?}");
        assert!(c.analog_mean < 0.05, "{b:?}: {}", c.analog_mean);
        assert!(c.analog_max >= c.analog_mean && c.analog_max >= c.analog_median);
        // The worst input's diagnostics describe the input that scored max.
        let w = c.worst;
        assert!(w.index < c.held_out);
        assert_eq!(c.worst_tokens.len(), 1);
        assert!(routed.candidates(*b).contains(&c.worst_tokens[0]));
        assert!(w.reference_rms > 0.0 && w.median_reference_rms > 0.0);
        assert!((w.rmse / w.reference_rms - c.analog_max).abs() <= 1e-4 * c.analog_max.max(1.0));
        assert!(w.gate_clipped + w.up_clipped <= 2 * HC_HIDDEN as usize);
        assert!(c.near_silent <= c.held_out);
        assert!(c.near_silent > 0 || c.mean_without_near_silent == c.analog_mean);
    }
    // Too few routed tokens is reported, not fitted.
    let strict = CheckSettings {
        min_calibration: HC_VOCAB as usize,
        ..settings
    };
    let r = check_blocks(&p, &routed, &proxy, &blocks[1..2], lif, strict, &|_| {});
    assert!(r[0].as_ref().unwrap_err().contains("routed proxy tokens"));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn rarely_routed_experts_get_inputs_from_their_routing_region() {
    use evelyn::experts::{
        CheckSettings, WalkSettings, check_windows, route_pool, routed_windows, router_margin,
        token_margins, token_pool,
    };
    use evelyn::import::{ffn_input_proxy, route};
    let dir = tmp("hc-walks");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("hc.gguf");
    hc_moe_checkpoint(&p);
    let mut g = Gguf::open(&p).unwrap();
    let proxy = ffn_input_proxy(&mut g, 0).unwrap();
    let pool = token_pool(HC_VOCAB as usize, HC_VOCAB as usize, 1);
    let routed = route_pool(&mut g, 0, &proxy, pool.clone()).unwrap();
    let rare = *routed.ranking().last().unwrap();
    let margins = token_margins(&mut g, 0, &proxy, &pool, &[rare]).unwrap();
    // A token's margin is positive exactly when the router chooses the expert.
    let router = import_router(&mut g, 0).unwrap();
    for (t, m) in margins[0].iter().enumerate().step_by(97) {
        assert_eq!(
            *m > 0.0,
            routed.routed[rare].binary_search(&(t as u32)).is_ok()
        );
        let emb = g
            .tensor_rows_f32("token_embd.weight", &[t as u64])
            .unwrap()
            .remove(0);
        let logits = evelyn::dense::MatVec::matvec(&router, &proxy.apply(&emb));
        assert_eq!(router_margin(&logits, rare, 2), *m);
    }
    let s = WalkSettings {
        affinity: 64,
        uniform: 64,
        per_walk: 16,
        max_steps: 20_000,
        ..WalkSettings::default()
    };
    let (calib, held, stats) = routed_windows(&mut g, 0, &proxy, rare, &margins[0], &s).unwrap();
    assert_eq!(stats.walks, 10);
    assert_eq!(stats.walks_started, 10, "{stats:?}");
    assert_eq!((calib.len(), held.len()), (8 * 16, 2 * 16));
    // Every window is routed to the expert, and held-out windows share no
    // token with calibration windows.
    let cal_tokens: std::collections::HashSet<u32> = calib.iter().flatten().copied().collect();
    for w in calib.iter().chain(&held) {
        assert_eq!(w.len(), 4);
        let x = evelyn::experts::window_inputs(&mut g, &proxy, std::slice::from_ref(w)).unwrap();
        assert!(route(&router, &x[0], 2).iter().any(|c| c.0 == rare));
    }
    assert!(held.iter().flatten().all(|t| !cal_tokens.contains(t)));
    let curves = evelyn::curve::MeasuredCurve::load_all(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("data/aarnn-transfer-curves.json"),
    )
    .unwrap();
    let lif = curves.iter().find(|c| c.neuron == "lif").unwrap();
    let cs = CheckSettings {
        calibration: 512,
        held_out: 32,
        min_calibration: 64,
        headroom: 2.0,
    };
    let c = check_windows(&mut g, 0, rare, 0, &proxy, &calib, &held, lif, cs, 4).unwrap();
    assert_eq!((c.calibration, c.held_out), (128, 32));
    assert!(held.contains(&c.worst_tokens), "{:?}", c.worst_tokens);
    assert!(c.analog_mean < 0.05, "{c:?}");
    assert!(c.proxy.contains("windows"));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn unused_tokens_are_left_out_of_proxy_inputs() {
    use evelyn::experts::{
        WalkSettings, drop_unused_tokens, route_pool, routed_windows, token_margins, token_pool,
    };
    use evelyn::import::ffn_input_proxy;
    let dir = tmp("hc-unused");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("hc.gguf");
    hc_moe_checkpoint(&p);
    let mut g = Gguf::open(&p).unwrap();
    let used = (HC_VOCAB - HC_UNUSED) as u32;
    let (pool, dropped) =
        drop_unused_tokens(&g, token_pool(HC_VOCAB as usize, HC_VOCAB as usize, 1));
    assert_eq!(dropped, HC_UNUSED as usize);
    assert_eq!(pool, (0..used).collect::<Vec<u32>>());
    // A checkpoint without token types keeps every token.
    let plain = moe_checkpoint(&dir.join("plain"), "qwen35moe", vec![]);
    let (all, none) = drop_unused_tokens(&Gguf::open(&plain).unwrap(), vec![0, 1, 2]);
    assert_eq!((all, none), (vec![0, 1, 2], 0));
    // Walks never place an excluded token in a window.
    let proxy = ffn_input_proxy(&mut g, 0).unwrap();
    let routed = route_pool(&mut g, 0, &proxy, pool.clone()).unwrap();
    let rare = *routed.ranking().last().unwrap();
    let margins = token_margins(&mut g, 0, &proxy, &pool, &[rare]).unwrap();
    let mut by_token = vec![f32::NEG_INFINITY; HC_VOCAB as usize];
    for (&t, &m) in pool.iter().zip(&margins[0]) {
        by_token[t as usize] = m;
    }
    let s = WalkSettings {
        affinity: 64,
        uniform: 64,
        per_walk: 16,
        max_steps: 20_000,
        ..WalkSettings::default()
    };
    let (calib, held, _) = routed_windows(&mut g, 0, &proxy, rare, &by_token, &s).unwrap();
    assert!(!calib.is_empty() && !held.is_empty());
    assert!(calib.iter().chain(&held).flatten().all(|&t| t < used));
}

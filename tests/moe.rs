//! Mixture-of-experts import, split checkpoints and the runtime
//! compatibility gate, on small synthetic GGUF files laid out like Qwen4
//! (`qwen4exp`): router, expert banks `[inner, rows, experts]`, a gated
//! shared expert, and the features the runtime does not implement yet.

use evelyn::compat::{Conversion, assess};
use evelyn::gguf::Gguf;
use evelyn::import::{FfnBlock, import_block, import_ffn, import_router, moe_layout, route};
use evelyn::runtime::Model;
use std::io;
use std::path::{Path, PathBuf};

enum Kv {
    U32(u32),
    Str(&'static str),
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

#[test]
fn qwen4_features_are_reported_and_refused_by_the_runtime() {
    let dir = tmp("qwen4");
    let extra = vec![
        t("blk.0.hc_attn_up.weight", &[2, 8], |_| 0.0),
        t("blk.0.indexer.q_proj.weight", &[MODEL, 2], |_| 0.0),
        t("per_layer_token_embd.weight", &[2, 5], |_| 0.0),
        t("blk.0.attn_qkv_gate.weight", &[MODEL, 4], |_| 0.0),
        t("blk.0.ssm_beta_alpha.weight", &[MODEL, 2], |_| 0.0),
    ];
    let first = moe_checkpoint(&dir, "qwen4exp", extra);
    let g = Gguf::open(&first).unwrap();
    let c = assess(&g);
    assert_eq!((c.layers, c.moe_layers, c.dense_layers), (1, 1, 0));
    assert!(matches!(c.conversion, Conversion::ExpertBanks(_)));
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
        msg.contains("qwen4exp") && msg.contains("hyper-connection"),
        "{msg}"
    );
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

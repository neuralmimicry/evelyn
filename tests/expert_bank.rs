//! Stage Q4-4 plumbing on the tiny Qwen4 fixture (`tests/fixtures/qwen4-tiny`):
//! real-activation capture, expert-region fitting and export, and serving
//! mixture-of-experts layers from an expert bank while the router stays in
//! Evelyn.
//!
//! The bank here is a stand-in that speaks the `aarnn-knowledge-serve
//! --bank` protocol and computes each block exactly from the checkpoint, so
//! the tests check routing, keys, weighting and fallback accounting, not
//! AARNN's neurons (aarnn_rust tests its bank against its own regions).

use evelyn::curve::MeasuredCurve;
use evelyn::expert_regions::{LayerCapture, MoeCapture, RegionSettings, fit_regions, write_bank};
use evelyn::gguf::Gguf;
use evelyn::import::{FfnBlock, import_block};
use evelyn::relative_error;
use evelyn::remote::{ExpertBankFfn, bank_wire};
use evelyn::runtime::{DenseFfn, Model, Session};
use std::collections::BTreeMap;
use std::io::{BufReader, BufWriter, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen4-tiny");
const EXPERTS: usize = 8;
const TOP_K: usize = 3;

fn gguf_path() -> String {
    format!("{DIR}/qwen4-tiny.gguf")
}

fn model() -> Model {
    Model::load(&gguf_path()).expect("load the tiny qwen4exp model")
}

/// Token ids from the tiny vocabulary (256 ids, end of sequence 255).
fn tokens(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32)
        .map(|i| (i.wrapping_mul(37).wrapping_add(seed * 101) ^ (i >> 2)) % 250)
        .collect()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let d =
            std::env::temp_dir().join(format!("evelyn-expert-bank-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Self(d)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn capture(model: &Model, dir: &Path, toks: &[u32], prefix: bool) {
    let cap = MoeCapture::create(model, dir, &[0, 1]).unwrap();
    let mut s = Session::new(model);
    for &t in toks {
        if prefix {
            s.step_prefix(t, &cap, &mut |_, _, _| {}, 2).unwrap();
        } else {
            s.step(t, &cap).unwrap();
        }
    }
    let info = cap.finish(toks.len() as u64, "test").unwrap();
    assert_eq!(
        info.layers.values().copied().collect::<Vec<_>>(),
        [toks.len() as u64; 2]
    );
}

#[test]
fn a_layer_prefix_captures_the_same_inputs_as_full_steps() {
    let model = model();
    let toks = tokens(1, 24);
    let (a, b) = (TempDir::new("prefix"), TempDir::new("full"));
    capture(&model, &a.0, &toks, true);
    capture(&model, &b.0, &toks, false);
    for layer in [0, 1] {
        let (p, f) = (
            LayerCapture::read(&a.0, layer).unwrap(),
            LayerCapture::read(&b.0, layer).unwrap(),
        );
        assert_eq!(p.inputs, f.inputs, "layer {layer} inputs");
        assert_eq!(p.experts, f.experts, "layer {layer} routing");
        assert!(p.experts.iter().all(|e| e.len() == TOP_K));
    }
    // A prefix-only session refuses full steps.
    let mut s = Session::new(&model);
    s.step_prefix(toks[0], &DenseFfn(&model), &mut |_, _, _| {}, 2)
        .unwrap();
    assert!(s.step(toks[1], &DenseFfn(&model)).is_err());
}

/// A stand-in bank: every block computed exactly from the checkpoint.
/// Returns its address and the request counter.
fn exact_bank() -> (String, Arc<AtomicU64>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let requests = Arc::new(AtomicU64::new(0));
    let counter = Arc::clone(&requests);
    let blocks: Arc<Mutex<BTreeMap<String, evelyn::import::ImportedFfn>>> =
        Arc::new(Mutex::new(BTreeMap::new()));
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let stream = stream.unwrap();
            let (counter, blocks) = (Arc::clone(&counter), Arc::clone(&blocks));
            std::thread::spawn(move || {
                let mut g = Gguf::open(gguf_path()).unwrap();
                let mut r = BufReader::new(stream.try_clone().unwrap());
                let mut w = BufWriter::new(stream);
                while let Some((keys, x)) = bank_wire::read_request(&mut r).unwrap() {
                    counter.fetch_add(1, Ordering::Relaxed);
                    let mut ys = Vec::new();
                    for k in &keys {
                        let mut cache = blocks.lock().unwrap();
                        let ffn = cache.entry(k.clone()).or_insert_with(|| {
                            let (layer, block) = FfnBlock::parse_selector(k).unwrap();
                            import_block(&mut g, layer, block).unwrap()
                        });
                        ys.push(ffn.mlp.forward_act(&x, ffn.activation));
                    }
                    bank_wire::write_response(&mut w, 0, &ys).unwrap();
                    w.flush().unwrap();
                }
            });
        }
    });
    (addr, requests)
}

#[test]
fn layers_served_by_a_bank_match_the_weights_with_the_router_in_evelyn() {
    let model = model();
    let (addr, requests) = exact_bank();
    let layers: BTreeMap<usize, String> = [(0, addr.clone()), (1, addr)].into();
    let bank = ExpertBankFfn::new(&model, layers, Duration::from_secs(30));
    let toks = tokens(2, 12);
    let (mut sd, mut sb) = (Session::new(&model), Session::new(&model));
    for &t in &toks {
        let d = sd.step(t, &DenseFfn(&model)).unwrap();
        let b = sb.step(t, &bank).unwrap();
        let e = relative_error(&d, &b);
        assert!(e < 1e-4, "token {t}: logits differ by {e}");
    }
    assert_eq!(*bank.fallbacks.lock().unwrap(), 0);
    // Every block of layers 0 and 1 came from the bank, one request per
    // layer per token; the other layers ran from the weights.
    assert_eq!(sb.blocks_from_weights[..2], [0, 0]);
    let per_layer = (TOP_K + 1) as u64 * toks.len() as u64;
    assert!(sb.blocks_from_weights[2..].iter().all(|&n| n == per_layer));
    assert_eq!(requests.load(Ordering::Relaxed), 2 * toks.len() as u64);
    let stats = bank.endpoint_stats();
    assert_eq!(stats[&0].1.calls, toks.len() as u64);
    assert_eq!(stats[&1].1.failures, 0);
}

#[test]
fn a_failed_bank_falls_back_to_the_weights_and_is_counted() {
    let model = model();
    // A port with nothing listening.
    let addr = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().to_string()
    };
    let bank = ExpertBankFfn::new(&model, [(1, addr)].into(), Duration::from_secs(5));
    let toks = tokens(3, 4);
    let (mut sd, mut sb) = (Session::new(&model), Session::new(&model));
    for &t in &toks {
        let d = sd.step(t, &DenseFfn(&model)).unwrap();
        assert_eq!(d, sb.step(t, &bank).unwrap());
    }
    let blocks = (TOP_K + 1) as u64 * toks.len() as u64;
    assert_eq!(*bank.fallbacks.lock().unwrap(), blocks);
    assert_eq!(sb.blocks_from_weights[1], blocks);
    assert_eq!(bank.endpoint_stats()[&1].1.failures, toks.len() as u64);
}

#[test]
fn regions_fitted_on_captured_activations_form_a_bank() {
    let model = model();
    let (calib, held, out) = (
        TempDir::new("calib"),
        TempDir::new("held"),
        TempDir::new("bank"),
    );
    capture(&model, &calib.0, &tokens(4, 96), true);
    capture(&model, &held.0, &tokens(5, 48), true);
    let curves = MeasuredCurve::load_all(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/data/aarnn-transfer-curves.json"
    ))
    .unwrap();
    let curve = curves.iter().find(|c| c.neuron == "lif").unwrap();
    let s = RegionSettings {
        headroom: 2.0,
        steps: 200,
        min_inputs: 40,
    };
    let c = LayerCapture::read(&calib.0, 0).unwrap();
    let h = LayerCapture::read(&held.0, 0).unwrap();
    let mut blocks: Vec<FfnBlock> = (0..EXPERTS).map(FfnBlock::Expert).collect();
    blocks.push(FfnBlock::Shared);
    let reports: Vec<_> = fit_regions(
        Path::new(&gguf_path()),
        0,
        &c,
        &h,
        &blocks,
        curve,
        s,
        &out.0,
        &|_| {},
    )
    .unwrap()
    .into_iter()
    .map(Result::unwrap)
    .collect();
    assert_eq!(reports.len(), EXPERTS + 1);
    for r in &reports {
        let routed = match FfnBlock::parse_selector(&r.key).unwrap().1 {
            FfnBlock::Expert(e) => c.routed(e).len(),
            _ => c.inputs.len(),
        };
        assert_eq!(r.routed, routed, "{}", r.key);
        // Rarely routed experts are topped up to the minimum.
        assert_eq!(
            r.near_routed,
            s.min_inputs
                .saturating_sub(routed)
                .min(c.inputs.len() - routed)
        );
        assert!(
            r.gate_met && r.up_met,
            "{}: population codes within tolerance",
            r.key
        );
        if let Some(m) = r.mean {
            assert!(
                m.is_finite() && m < 0.2,
                "{}: held-out analog error {m}",
                r.key
            );
        }
        let mesh: serde_json::Value =
            serde_json::from_slice(&std::fs::read(out.0.join(&r.mesh)).unwrap()).unwrap();
        assert_eq!(mesh["steps"], 200);
        assert_eq!(mesh["warmup"], 20);
        assert_eq!(mesh["gate"]["inputs"], 64);
    }
    assert!(
        reports.iter().any(|r| r.near_routed > 0),
        "the fixture must exercise top-ups"
    );
    write_bank(&out.0, "tiny", 64, &reports).unwrap();
    let bank: serde_json::Value =
        serde_json::from_slice(&std::fs::read(out.0.join("bank.json")).unwrap()).unwrap();
    assert_eq!(bank["schema_version"], 1);
    assert_eq!(bank["inputs"], 64);
    let regions = bank["regions"].as_object().unwrap();
    assert_eq!(regions.len(), EXPERTS + 1);
    assert_eq!(regions["0:shared"], "l0-shared/mesh.json");
    assert_eq!(regions["0:3"], "l0-e3/mesh.json");
}

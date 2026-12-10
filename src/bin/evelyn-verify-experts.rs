//! `evelyn-verify-experts <model.gguf> <layer> <curves.json> <neuron-label> [experts] [calibration] [held-out] [headroom] [pool] [report.json]`
//!
//! Qwen4 stage Q4-2 gate: expert meshes of one mixture-of-experts layer on
//! routed proxy inputs (see `evelyn::experts`).
//!
//! * `experts`: `N` checks the shared expert plus the N most-routed experts
//!   (default 16); `all` checks the shared expert and every routed expert;
//!   `e168,e1` checks the shared expert and the listed experts.
//! * `calibration` (default 512) and `held-out` (default 128) inputs are
//!   drawn, disjoint, from the proxy inputs routed to each expert.
//! * `headroom` (default 2.0) widens the calibrated gate and up ranges.
//! * `pool` (default 0 = the whole vocabulary) is the number of distinct
//!   single-token proxies routed.
//! * `report.json` receives every number printed in the table.
//!
//! An expert that too few single tokens reach is checked instead on 4-token
//! context windows sampled from its own routing region
//! (`evelyn::experts::routed_windows`).
//!
//! The gate: every checked block's mean held-out analog error is below 5 %.
//! Exit status 0 when the gate passes, 1 when it fails (or a block has too
//! few routed inputs to check), 2 on errors. Threads follow
//! `RAYON_NUM_THREADS`.

use evelyn::curve::MeasuredCurve;
use evelyn::experts::{
    BlockCheck, CheckSettings, WalkSettings, WalkStats, check_blocks, check_windows,
    drop_unused_tokens, route_pool, routed_windows, token_margins, token_pool,
};
use evelyn::gguf::{Gguf, Value};
use evelyn::import::{FfnBlock, ffn_input_proxy};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const GATE: f32 = 0.05;

fn arg<T: std::str::FromStr>(a: &[String], i: usize, d: T, n: &str) -> Result<T, String> {
    a.get(i).map_or(Ok(d), |s| {
        s.parse().map_err(|_| format!("invalid {n}: {s:?}"))
    })
}

fn pct(v: f32) -> String {
    format!("{:.2}", 100.0 * v)
}

/// Token strings and token types (`tokenizer.ggml.tokens`,
/// `tokenizer.ggml.token_type`), empty when the checkpoint has none.
fn token_texts(g: &Gguf) -> Vec<(String, u64)> {
    let list = |key: &str| match g.meta(key) {
        Some(Value::Array(v)) => v.clone(),
        _ => Vec::new(),
    };
    let types = list("tokenizer.ggml.token_type");
    list("tokenizer.ggml.tokens")
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let text = t.as_str().unwrap_or("?").to_string();
            let kind = types.get(i).and_then(Value::as_u64).unwrap_or(0);
            (text, kind)
        })
        .collect()
}

/// `#id "text" (type)` for a report.
fn describe_token(texts: &[(String, u64)], t: u32) -> String {
    match texts.get(t as usize) {
        Some((text, kind)) => {
            let kind = match kind {
                1 => "normal",
                2 => "unknown",
                3 => "control",
                4 => "user-defined",
                5 => "unused",
                6 => "byte",
                _ => "?",
            };
            format!("#{t} {text:?} ({kind})")
        }
        None => format!("#{t}"),
    }
}

/// Which experts to check, besides the shared expert.
enum Selection {
    /// The N most-routed experts.
    Top(usize),
    All,
    /// Listed experts, as `e168` or `e168,e1`.
    Experts(Vec<usize>),
}

impl Selection {
    fn parse(s: &str) -> Result<Self, String> {
        if s == "all" {
            return Ok(Self::All);
        }
        if s.starts_with('e') {
            return s
                .split(',')
                .map(|e| e.strip_prefix('e').and_then(|n| n.parse().ok()))
                .collect::<Option<Vec<usize>>>()
                .map(Self::Experts)
                .ok_or_else(|| format!("invalid expert list: {s:?}"));
        }
        s.parse()
            .map(Self::Top)
            .map_err(|_| format!("invalid experts: {s:?}"))
    }
}

fn run(a: &[String]) -> Result<bool, String> {
    if a.len() < 5 {
        return Err("usage: evelyn-verify-experts <model.gguf> <layer> <curves.json> <neuron-label> [experts: N|all|eA,eB] [calibration] [held-out] [headroom] [pool] [report.json]".into());
    }
    let path = Path::new(&a[1]);
    let layer: usize = arg(a, 2, 0, "layer")?;
    let select = Selection::parse(a.get(5).map_or("16", String::as_str))?;
    let settings = CheckSettings {
        calibration: arg(a, 6, 512, "calibration")?,
        held_out: arg(a, 7, 128, "held-out")?,
        min_calibration: 128,
        headroom: arg(a, 8, 2.0, "headroom")?,
    };
    let pool_size: usize = arg(a, 9, 0, "pool")?;
    if settings.held_out == 0 || settings.calibration < settings.min_calibration {
        return Err(format!(
            "held-out must be >= 1 and calibration >= {}",
            settings.min_calibration
        ));
    }
    let curves = MeasuredCurve::load_all(&a[3])?;
    let curve = curves
        .iter()
        .find(|c| c.neuron == a[4])
        .ok_or_else(|| format!("no curve labelled {}", a[4]))?;

    let t0 = Instant::now();
    let mut g = Gguf::open(path).map_err(|e| format!("open: {e}"))?;
    let arch = g.architecture().unwrap_or("?").to_string();
    let vocab = g
        .tensors
        .get("token_embd.weight")
        .ok_or("no token_embd.weight")?
        .dims[1] as usize;
    let texts = token_texts(&g);
    let proxy = ffn_input_proxy(&mut g, layer).map_err(|e| format!("ffn input: {e}"))?;
    let (pool, unused) = drop_unused_tokens(
        &g,
        token_pool(vocab, if pool_size == 0 { vocab } else { pool_size }, 2026),
    );
    println!(
        "{arch} layer {layer}: proxy inputs = {}; pool {} of {vocab} tokens ({unused} unused tokens left out)",
        proxy.describe(),
        pool.len()
    );
    let routed =
        route_pool(&mut g, layer, &proxy, pool.clone()).map_err(|e| format!("route: {e}"))?;
    let m = routed.layout.clone();
    let ranking = routed.ranking();
    let counts: Vec<usize> = ranking.iter().map(|&e| routed.routed[e].len()).collect();
    let assignments = (routed.pool.len() * m.experts_used) as f64;
    let minimum = settings.held_out + settings.min_calibration;
    println!(
        "routed top-{} of {} experts in {:.1}s: most {} ({:.2}%), median {}, least {} ({:.3}%), {} experts below {minimum} tokens",
        m.experts_used,
        m.experts,
        t0.elapsed().as_secs_f32(),
        counts[0],
        100.0 * counts[0] as f64 / assignments,
        counts[counts.len() / 2],
        counts[counts.len() - 1],
        100.0 * counts[counts.len() - 1] as f64 / assignments,
        counts.iter().filter(|&&c| c < minimum).count(),
    );

    let mut blocks = Vec::new();
    if m.shared_hidden.is_some() {
        blocks.push(FfnBlock::Shared);
    }
    match &select {
        Selection::Top(n) => {
            blocks.extend(ranking.iter().take(*n).map(|&e| FfnBlock::Expert(e)));
        }
        Selection::All => blocks.extend(ranking.iter().map(|&e| FfnBlock::Expert(e))),
        Selection::Experts(list) => {
            if let Some(e) = list.iter().find(|&&e| e >= m.experts) {
                return Err(format!("expert {e} out of range (0..{})", m.experts));
            }
            blocks.extend(list.iter().map(|&e| FfnBlock::Expert(e)));
        }
    }
    let rare: Vec<usize> = blocks
        .iter()
        .filter_map(|b| match b {
            FfnBlock::Expert(e) if routed.routed[*e].len() < minimum => Some(*e),
            _ => None,
        })
        .collect();
    let is_rare = |b: &FfnBlock| matches!(b, FfnBlock::Expert(e) if rare.contains(e));
    let common: Vec<FfnBlock> = blocks.iter().copied().filter(|b| !is_rare(b)).collect();
    println!(
        "checking {} blocks on {} (calibration {}, held-out {}, headroom {}x): {} on routed single tokens, {} on routing-region windows",
        blocks.len(),
        curve.neuron,
        settings.calibration,
        settings.held_out,
        settings.headroom,
        common.len(),
        rare.len()
    );

    let t1 = Instant::now();
    let finished = AtomicUsize::new(0);
    let total = blocks.len();
    let progress = |_: &Result<BlockCheck, String>| {
        let k = finished.fetch_add(1, Ordering::Relaxed) + 1;
        if k.is_multiple_of(16) || k == total {
            eprintln!(
                "  {k}/{total} blocks checked ({:.0}s)",
                t1.elapsed().as_secs_f32()
            );
        }
    };
    let mut results: BTreeMap<String, Result<BlockCheck, String>> = BTreeMap::new();
    let mut walks: BTreeMap<String, WalkStats> = BTreeMap::new();
    for (b, r) in common.iter().zip(check_blocks(
        path, &routed, &proxy, &common, curve, settings, &progress,
    )) {
        results.insert(b.label(layer), r);
    }
    if !rare.is_empty() {
        let t = Instant::now();
        let margins = token_margins(&mut g, layer, &proxy, &pool, &rare)
            .map_err(|e| format!("margins: {e}"))?;
        // `margins` follows the pool order; the walks index it by token id.
        let mut by_token = vec![vec![f32::NEG_INFINITY; vocab]; rare.len()];
        for (row, all) in by_token.iter_mut().zip(&margins) {
            for (&tok, &v) in pool.iter().zip(all) {
                row[tok as usize] = v;
            }
        }
        println!(
            "single-token router margins for {} rare experts in {:.1}s",
            rare.len(),
            t.elapsed().as_secs_f32()
        );
        let ws = WalkSettings {
            per_walk: settings
                .calibration
                .div_ceil(8)
                .max(settings.held_out.div_ceil(2)),
            ..WalkSettings::default()
        };
        for (i, &e) in rare.iter().enumerate() {
            let label = FfnBlock::Expert(e).label(layer);
            let t = Instant::now();
            let r = routed_windows(&mut g, layer, &proxy, e, &by_token[i], &ws)
                .map_err(|err| format!("{label}: walks: {err}"))
                .and_then(|(calib, held, st)| {
                    let held: Vec<Vec<u32>> = held.into_iter().take(settings.held_out).collect();
                    let calib: Vec<Vec<u32>> =
                        calib.into_iter().take(settings.calibration).collect();
                    eprintln!(
                        "  {label}: {} routed single tokens; walks {}/{} started (best margin {:.3}), {} of {} proposals accepted, {} windows kept ({:.0}s)",
                        routed.routed[e].len(),
                        st.walks_started,
                        st.walks,
                        st.best_margin,
                        st.accepted,
                        st.proposals,
                        calib.len() + held.len(),
                        t.elapsed().as_secs_f32()
                    );
                    walks.insert(label.clone(), st);
                    check_windows(
                        &mut g,
                        layer,
                        e,
                        routed.routed[e].len(),
                        &proxy,
                        &calib,
                        &held,
                        curve,
                        settings,
                        ws.width,
                    )
                });
            progress(&r);
            results.insert(label, r);
        }
    }

    let rank_of = |b: FfnBlock| match b {
        FfnBlock::Expert(e) => ranking.iter().position(|&x| x == e).map(|r| r + 1),
        _ => None,
    };
    println!(
        "\n| rank | block | proxy inputs | routed tokens | share % | calib | held-out | gate range | gate units | up units | analog mean % | analog median % | analog max % | near-silent held-out, mean without them % | worst input: output RMS / median, clipped gate/up, tokens | gate |"
    );
    println!("|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|");
    let (mut pass, mut fail, mut unverified) = (0usize, 0usize, 0usize);
    let mut rows = Vec::new();
    let mut means = Vec::new();
    for block in &blocks {
        let label = block.label(layer);
        let rank = rank_of(*block).map_or("-".to_string(), |r| r.to_string());
        let walk = walks.get(&label).map(|st| {
            json!({
                "walks": st.walks, "walks_started": st.walks_started,
                "evaluations": st.evaluations, "proposals": st.proposals,
                "accepted": st.accepted, "best_start_margin": st.best_margin,
            })
        });
        match &results[&label] {
            Ok(c) => {
                let ok = c.analog_mean < GATE;
                if ok {
                    pass += 1
                } else {
                    fail += 1
                }
                means.push(c.analog_mean);
                let share = match block {
                    FfnBlock::Expert(_) => 100.0 * c.routed as f64 / assignments,
                    _ => 100.0,
                };
                let w = c.worst;
                let worst_tokens: Vec<String> = c
                    .worst_tokens
                    .iter()
                    .map(|&t| describe_token(&texts, t))
                    .collect();
                println!(
                    "| {rank} | {label} | {} | {} | {share:.3} | {} | {} | [{:.2}, {:.2}] | {}{} | {}{} | {} | {} | {} | {}, {} | {:.2}, {}/{}, {} | {} |",
                    c.proxy,
                    c.routed,
                    c.calibration,
                    c.held_out,
                    c.gate_range.0,
                    c.gate_range.1,
                    c.gate_units,
                    if c.gate_met { "" } else { "*" },
                    c.up_units,
                    if c.up_met { "" } else { "*" },
                    pct(c.analog_mean),
                    pct(c.analog_median),
                    pct(c.analog_max),
                    c.near_silent,
                    pct(c.mean_without_near_silent),
                    w.reference_rms / w.median_reference_rms.max(f32::MIN_POSITIVE),
                    w.gate_clipped,
                    w.up_clipped,
                    worst_tokens.join(" ").replace('|', "\\|"),
                    if ok { "PASS" } else { "FAIL" }
                );
                rows.push(json!({
                    "block": label, "rank": rank_of(*block), "proxy": c.proxy, "routed": c.routed,
                    "share_pct": share, "calibration": c.calibration, "held_out": c.held_out,
                    "gate_range": [c.gate_range.0, c.gate_range.1],
                    "gate_units": c.gate_units, "gate_met": c.gate_met,
                    "up_units": c.up_units, "up_met": c.up_met,
                    "analog_mean": c.analog_mean, "analog_median": c.analog_median,
                    "analog_max": c.analog_max, "pass": ok,
                    "near_silent": c.near_silent,
                    "analog_mean_without_near_silent": c.mean_without_near_silent,
                    "worst": {
                        "held_out_index": w.index, "reference_rms": w.reference_rms,
                        "median_reference_rms": w.median_reference_rms,
                        "rmse": w.rmse, "median_rmse": w.median_rmse,
                        "gate_clipped": w.gate_clipped, "up_clipped": w.up_clipped,
                        "tokens": c.worst_tokens, "token_text": worst_tokens,
                    },
                    "walk": walk,
                }));
            }
            Err(e) => {
                unverified += 1;
                println!("| {rank} | {label} | | | | | | | | | | | | | | UNVERIFIED: {e} |");
                rows.push(
                    json!({ "block": label, "rank": rank_of(*block), "error": e, "walk": walk }),
                );
            }
        }
    }
    means.sort_by(f32::total_cmp);
    let summary = if means.is_empty() {
        "no block could be checked".to_string()
    } else {
        format!(
            "analog error over blocks: mean {}%, median {}%, worst {}%",
            pct(means.iter().sum::<f32>() / means.len() as f32),
            pct(means[means.len() / 2]),
            pct(means[means.len() - 1])
        )
    };
    println!(
        "\n{pass} pass, {fail} fail, {unverified} unverifiable of {total} blocks; {summary}; {:.0}s",
        t1.elapsed().as_secs_f32()
    );
    println!("(* = population code did not reach its fitting tolerance)");
    let ok = fail == 0 && unverified == 0 && pass > 0;
    println!(
        "GATE {}",
        if ok {
            "PASS (every block < 5%)"
        } else {
            "FAIL"
        }
    );
    if let Some(out) = a.get(10) {
        let report = json!({
            "model": a[1], "arch": arch, "layer": layer, "neuron": curve.neuron,
            "proxy": proxy.describe(), "pool": routed.pool.len(), "vocab": vocab,
            "unused_tokens_left_out": unused,
            "experts": m.experts, "experts_used": m.experts_used,
            "routed_counts": (0..m.experts).map(|e| routed.routed[e].len()).collect::<Vec<_>>(),
            "calibration": settings.calibration, "held_out": settings.held_out,
            "min_calibration": settings.min_calibration, "headroom": settings.headroom,
            "gate": GATE, "pass": ok, "blocks": rows,
        });
        std::fs::write(
            out,
            serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("write {out}: {e}"))?;
    }
    Ok(ok)
}

fn main() -> ExitCode {
    let a: Vec<String> = std::env::args().collect();
    match run(&a) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("evelyn-verify-experts: {e}");
            ExitCode::from(2)
        }
    }
}

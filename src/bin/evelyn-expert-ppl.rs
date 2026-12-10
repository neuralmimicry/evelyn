//! `evelyn-expert-ppl <model.gguf> <token-ids.txt> <tokens> <layers>=<bank> ... [--report FILE]`
//!
//! Stage Q4-4 gate. It scores the same teacher-forced text twice in
//! lockstep: once with every block from the checkpoint weights, and once
//! with the experts of the listed mixture-of-experts layers served by AARNN
//! expert banks (`aarnn-knowledge-serve --bank`), for example
//! `0,1=127.0.0.1:38200`. The router stays in Evelyn.
//!
//! It reports the relative perplexity change, top-1 agreement, bank latency,
//! dense fallbacks and blocks computed from the weights in the served
//! layers, and exits 0 only if perplexity rises by less than 5 % with no
//! fallback and no served block taken from the weights. The token file holds
//! token ids separated by whitespace (lines are joined); the first `tokens`
//! are scored. The checkpoint is mapped, not read.

use evelyn::expert_regions::read_token_documents;
use evelyn::remote::ExpertBankFfn;
use evelyn::runtime::{DenseFfn, LoadOptions, Model, Session, argmax, log_prob};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

const USAGE: &str = "usage: evelyn-expert-ppl <model.gguf> <token-ids.txt> <tokens> <layers>=<host:port> ... [--report FILE]";

fn run(a: &[String]) -> Result<bool, String> {
    let mut args: Vec<&String> = Vec::new();
    let mut report_path = None;
    let mut i = 1;
    while i < a.len() {
        if a[i] == "--report" {
            report_path = Some(a.get(i + 1).ok_or(USAGE)?.clone());
            i += 2;
        } else {
            args.push(&a[i]);
            i += 1;
        }
    }
    if args.len() < 4 {
        return Err(USAGE.into());
    }
    let n: usize = args[2].parse().map_err(|_| "invalid tokens")?;
    let mut banks = BTreeMap::new();
    for spec in &args[3..] {
        let (layers, addr) = spec
            .split_once('=')
            .ok_or_else(|| format!("bad bank spec {spec}"))?;
        for l in layers.split(',') {
            let l: usize = l.trim().parse().map_err(|_| format!("bad layer {l:?}"))?;
            banks.insert(l, addr.to_string());
        }
    }
    let toks: Vec<u32> = read_token_documents(Path::new(args[1]))
        .map_err(|e| format!("tokens: {e}"))?
        .into_iter()
        .flatten()
        .take(n)
        .collect();
    if toks.len() < 2 {
        return Err("need at least two tokens".into());
    }
    let model = Model::load_with(
        args[0],
        LoadOptions {
            mmap: true,
            ..LoadOptions::default()
        },
    )
    .map_err(|e| format!("load: {e}"))?;
    let served: Vec<usize> = banks.keys().copied().collect();
    if let Some(l) = served.iter().find(|&&l| l >= model.cfg.layers) {
        return Err(format!("layer {l} of {}", model.cfg.layers));
    }
    let remote = ExpertBankFfn::new(&model, banks.clone(), Duration::from_secs(1800));
    let dense = DenseFfn(&model);
    let (mut sd, mut sa) = (Session::new(&model), Session::new(&model));
    let (mut nll_d, mut nll_a) = (Vec::new(), Vec::new());
    let (mut top_d, mut top_a) = (Vec::new(), Vec::new());
    let (mut t_d, mut t_a) = (Duration::ZERO, Duration::ZERO);
    eprintln!(
        "scoring {} tokens; layers {served:?} on AARNN banks {:?}",
        toks.len(),
        banks.values().collect::<std::collections::BTreeSet<_>>()
    );
    for (i, &tok) in toks.iter().enumerate() {
        let t = Instant::now();
        let ld = sd.step(tok, &dense).map_err(|e| e.to_string())?;
        t_d += t.elapsed();
        let t = Instant::now();
        let la = sa.step(tok, &remote).map_err(|e| e.to_string())?;
        t_a += t.elapsed();
        top_d.push(argmax(&ld));
        top_a.push(argmax(&la));
        if let Some(&next) = toks.get(i + 1) {
            nll_d.push(-log_prob(&ld, next) as f64);
            nll_a.push(-log_prob(&la, next) as f64);
        }
        if (i + 1).is_multiple_of(8) || i + 1 == toks.len() {
            let m = nll_d.len().max(1) as f64;
            let (pd, pa) = (
                (nll_d.iter().sum::<f64>() / m).exp(),
                (nll_a.iter().sum::<f64>() / m).exp(),
            );
            eprintln!(
                "{:4} tokens: perplexity {pd:.4} dense, {pa:.4} AARNN ({:+.2} %); {:.2} s/token dense, {:.2} s/token AARNN; fallbacks {}",
                i + 1,
                (pa / pd - 1.0) * 100.0,
                t_d.as_secs_f64() / (i + 1) as f64,
                t_a.as_secs_f64() / (i + 1) as f64,
                remote.fallbacks.lock().map_or(0, |f| *f)
            );
        }
    }
    let m = nll_d.len() as f64;
    let ppl_d = (nll_d.iter().sum::<f64>() / m).exp();
    let ppl_a = (nll_a.iter().sum::<f64>() / m).exp();
    let delta = ppl_a / ppl_d - 1.0;
    let agree = top_d.iter().zip(&top_a).filter(|(x, y)| x == y).count() as f64 / toks.len() as f64;
    let fallbacks = *remote.fallbacks.lock().map_err(|_| "lock")?;
    let from_weights: BTreeMap<usize, u64> = served
        .iter()
        .map(|&l| (l, sa.blocks_from_weights[l]))
        .collect();
    let stats = remote.endpoint_stats();
    let failures: u64 = stats.values().map(|(_, s)| s.failures).sum();
    for (layer, (addr, s)) in &stats {
        println!(
            "layer {layer} bank {addr}: {} calls, mean {:.2}s, max {:.2}s, {} retries, {} failures, {} blocks from the weights",
            s.calls,
            s.total_ns as f64 / s.calls.max(1) as f64 / 1e9,
            s.max_ns as f64 / 1e9,
            s.retries,
            s.failures,
            from_weights[layer]
        );
    }
    println!(
        "dense:  perplexity {ppl_d:.4} over {} tokens ({:.2} s/token)",
        toks.len(),
        t_d.as_secs_f64() / toks.len() as f64
    );
    println!(
        "aarnn:  perplexity {ppl_a:.4} with layers {served:?} on AARNN ({:.2} s/token); change {:+.2} %; top-1 agreement {:.1} %; dense fallbacks {fallbacks}",
        t_a.as_secs_f64() / toks.len() as f64,
        delta * 100.0,
        agree * 100.0
    );
    let pass =
        delta < 0.05 && fallbacks == 0 && failures == 0 && from_weights.values().all(|&b| b == 0);
    println!(
        "GATE {}",
        if pass {
            "PASS (perplexity change < 5 %, no fallbacks, every served block from AARNN)"
        } else {
            "FAIL"
        }
    );
    if let Some(path) = report_path {
        let report = json!({
            "model": Path::new(args[0]).file_name().map(|f| f.to_string_lossy().into_owned()),
            "tokens": toks.len(),
            "served_layers": served,
            "banks": banks,
            "perplexity_dense": ppl_d,
            "perplexity_aarnn": ppl_a,
            "change": delta,
            "top1_agreement": agree,
            "fallbacks": fallbacks,
            "blocks_from_weights": from_weights,
            "seconds_per_token_dense": t_d.as_secs_f64() / toks.len() as f64,
            "seconds_per_token_aarnn": t_a.as_secs_f64() / toks.len() as f64,
            "endpoints": stats.iter().map(|(l, (addr, s))| json!({
                "layer": l, "addr": addr, "calls": s.calls, "retries": s.retries,
                "failures": s.failures, "mean_seconds": s.total_ns as f64 / s.calls.max(1) as f64 / 1e9,
                "max_seconds": s.max_ns as f64 / 1e9,
            })).collect::<Vec<_>>(),
            "token_ids": toks,
            "nll_dense": nll_d,
            "nll_aarnn": nll_a,
            "top1_dense": top_d,
            "top1_aarnn": top_a,
            "pass": pass,
        });
        std::fs::write(
            &path,
            serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("{path}: {e}"))?;
    }
    Ok(pass)
}

fn main() -> ExitCode {
    let a: Vec<String> = std::env::args().collect();
    match run(&a) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("evelyn-expert-ppl: {e}");
            ExitCode::from(2)
        }
    }
}

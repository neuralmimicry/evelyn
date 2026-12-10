//! `evelyn-expert-check <model.gguf> <token-ids.txt> <tokens> <layers>=<bank> ... [--out FILE]`
//!
//! Stage Q4-4 diagnostic. It runs only the layers up to the last served one,
//! twice in lockstep: with every block from the weights, and with the listed
//! mixture-of-experts layers served by AARNN expert banks. For each token
//! and served layer it reports the relative error of the layer's FFN output
//! (`ffn_out`) and of the residual streams after the layer (`l_last`), so
//! positions where the regions depart from the exact blocks stand out. The
//! served layers' inputs include the drift from earlier served layers, as in
//! the full model. Per-token rows go to `--out` (TSV).

use evelyn::expert_regions::read_token_documents;
use evelyn::relative_error;
use evelyn::remote::ExpertBankFfn;
use evelyn::runtime::{DenseFfn, LoadOptions, Model, Session};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

const USAGE: &str = "usage: evelyn-expert-check <model.gguf> <token-ids.txt> <tokens> <layers>=<host:port> ... [--out FILE]";

type Captured = BTreeMap<(String, usize), Vec<f32>>;

fn step(
    s: &mut Session,
    tok: u32,
    ffn: &dyn evelyn::runtime::FfnBackend,
    depth: usize,
) -> Result<Captured, String> {
    let mut got = Captured::new();
    s.step_prefix(
        tok,
        ffn,
        &mut |name, layer, v| {
            if let Some(l) = layer
                && matches!(name, "ffn_out" | "l_last" | "l_out" | "ffn_moe_topk")
            {
                got.insert((name.to_string(), l), v.to_vec());
            }
        },
        depth,
    )
    .map_err(|e| e.to_string())?;
    Ok(got)
}

fn run(a: &[String]) -> Result<(), String> {
    let mut args: Vec<&String> = Vec::new();
    let mut out = None;
    let mut i = 1;
    while i < a.len() {
        if a[i] == "--out" {
            out = Some(a.get(i + 1).ok_or(USAGE)?.clone());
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
    let model = Model::load_with(
        args[0],
        LoadOptions {
            mmap: true,
            ..LoadOptions::default()
        },
    )
    .map_err(|e| format!("load: {e}"))?;
    let served: Vec<usize> = banks.keys().copied().collect();
    let depth = served.iter().max().map_or(0, |l| l + 1);
    let remote = ExpertBankFfn::new(&model, banks, Duration::from_secs(3600));
    let dense = DenseFfn(&model);
    let (mut sd, mut sb) = (Session::new(&model), Session::new(&model));
    let mut tsv = match &out {
        Some(p) => Some(std::fs::File::create(p).map_err(|e| format!("{p}: {e}"))?),
        None => None,
    };
    if let Some(f) = tsv.as_mut() {
        writeln!(
            f,
            "pos\ttoken\tlayer\tffn_out_error\tresidual_error\tffn_out_rms\texperts_differ"
        )
        .map_err(|e| e.to_string())?;
    }
    let mut worst: Vec<(f32, usize, usize)> = Vec::new();
    let mut sums: BTreeMap<usize, (f64, f64, usize)> = BTreeMap::new();
    for (pos, &tok) in toks.iter().enumerate() {
        let d = step(&mut sd, tok, &dense, depth)?;
        let b = step(&mut sb, tok, &remote, depth)?;
        for &l in &served {
            let key = |name: &str| (name.to_string(), l);
            let (fd, fb) = (&d[&key("ffn_out")], &b[&key("ffn_out")]);
            let res = if d.contains_key(&key("l_last")) {
                "l_last"
            } else {
                "l_out"
            };
            let e_ffn = relative_error(fd, fb);
            let e_res = relative_error(&d[&key(res)], &b[&key(res)]);
            let rms = (fd.iter().map(|v| v * v).sum::<f32>() / fd.len() as f32).sqrt();
            let differ = d.get(&key("ffn_moe_topk")) != b.get(&key("ffn_moe_topk"));
            let s = sums.entry(l).or_default();
            s.0 += e_ffn as f64;
            s.1 += e_res as f64;
            s.2 += 1;
            worst.push((e_ffn, pos, l));
            if let Some(f) = tsv.as_mut() {
                writeln!(
                    f,
                    "{pos}\t{tok}\t{l}\t{e_ffn:.6}\t{e_res:.6}\t{rms:.6}\t{differ}"
                )
                .map_err(|e| e.to_string())?;
            }
        }
        if (pos + 1).is_multiple_of(16) {
            eprintln!("{} tokens", pos + 1);
        }
    }
    for (l, (f, r, c)) in &sums {
        println!(
            "layer {l}: mean FFN output error {:.2} %, mean residual error {:.3} % over {c} tokens",
            f / *c as f64 * 100.0,
            r / *c as f64 * 100.0
        );
    }
    worst.sort_by(|x, y| y.0.total_cmp(&x.0));
    for (e, pos, l) in worst.iter().take(8) {
        println!(
            "  worst: layer {l} position {pos} (token {}): FFN output error {:.2} %",
            toks[*pos],
            e * 100.0
        );
    }
    println!(
        "dense fallbacks {}",
        remote.fallbacks.lock().map_or(0, |f| *f)
    );
    Ok(())
}

fn main() -> ExitCode {
    let a: Vec<String> = std::env::args().collect();
    match run(&a) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("evelyn-expert-check: {e}");
            ExitCode::from(2)
        }
    }
}

//! `evelyn-oracle <model.gguf> <dump.bin> [--generated N] [--mmap] [--forced]
//!                [--ggml-numerics] [--errors FILE] [--tolerance T]`
//!
//! Replays a llama.cpp b13141 oracle dump (`tools/qwen4-oracle/dump.cpp`)
//! through Evelyn's runtime on the same checkpoint: llama.cpp's tokens are
//! fed one per step, and every intermediate Evelyn traces that the dump also
//! holds (named as llama.cpp names them) is compared, with each step's
//! greedy token. The last `N` greedy tokens of the dump (default 32) are the
//! generation.
//!
//! `--mmap` maps the checkpoint instead of reading it (for models larger
//! than the memory budget). `--forced` also feeds llama.cpp's block inputs,
//! layer outputs and head input, so each error is one piece's own instead
//! of accumulating through the layers. `--ggml-numerics` rounds every
//! product's input as llama.cpp's CPU backend does (Q8_0, Q8_K or BF16 by
//! weight type) instead of keeping it in f32. `--errors FILE` writes every
//! comparison (step, tensor, relative error) as tab-separated lines. Exits 0 when every greedy token is identical
//! (and, with `--tolerance`, every compared tensor is within that relative
//! error), 1 otherwise.

use evelyn::oracle::{self, Mode};
use evelyn::runtime::{DenseFfn, LoadOptions, Model, argmax};
use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "usage: evelyn-oracle <model.gguf> <dump.bin> [--generated N] [--mmap] \
                     [--forced] [--ggml-numerics] [--errors FILE] [--tolerance T]";

fn run(args: &[String]) -> Result<bool, String> {
    let mut positional = Vec::new();
    let mut generated = 32usize;
    let mut tolerance: Option<f32> = None;
    let mut opts = LoadOptions::default();
    let mut mode = Mode::Free;
    let mut errors_path: Option<String> = None;
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--mmap" => opts.mmap = true,
            "--forced" => mode = Mode::Forced,
            "--ggml-numerics" => opts.ggml_numerics = true,
            "--errors" => errors_path = Some(it.next().ok_or("--errors needs a file")?.clone()),
            "--generated" => {
                generated = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .ok_or("--generated needs a count")?
            }
            "--tolerance" => {
                tolerance = Some(
                    it.next()
                        .and_then(|v| v.parse().ok())
                        .ok_or("--tolerance needs a number")?,
                )
            }
            "-h" | "--help" => return Err(USAGE.into()),
            _ => positional.push(a.clone()),
        }
    }
    let [model_path, dump] = positional.as_slice() else {
        return Err(USAGE.into());
    };
    let steps = oracle::read(dump).map_err(|e| format!("{dump}: {e}"))?;
    let t0 = Instant::now();
    let model = Model::load_with(model_path, opts).map_err(|e| format!("load: {e}"))?;
    println!(
        "loaded {} ({} layers, dim {}) in {:.1}s{}; {} steps, {generated} generated, {mode:?} replay",
        model.cfg.arch,
        model.cfg.layers,
        model.cfg.dim,
        t0.elapsed().as_secs_f32(),
        match (opts.mmap, opts.ggml_numerics) {
            (false, false) => "",
            (true, false) => " (mapped)",
            (false, true) => " (ggml numerics)",
            (true, true) => " (mapped, ggml numerics)",
        },
        steps.len()
    );
    let ffn = DenseFfn(&model);
    let report = oracle::replay_with(&model, &steps, generated, &ffn, mode, |pos, r| {
        let step = &steps[pos];
        let logit_err = r.worst.get("logits").map_or(0.0, |w| w.0);
        let greedy = if pos + generated >= steps.len() {
            let (ours, theirs) = *r.greedy.last().expect("generated step");
            format!(
                "  greedy {ours} vs {theirs}{}",
                if ours == theirs { "" } else { "  DIFFERS" }
            )
        } else {
            String::new()
        };
        println!(
            "step {pos:>3} token {:>6}: llama.cpp argmax {:>6}, worst logits err so far {logit_err:.2e}{greedy}  ({:.1}s)",
            step.tokens[0],
            argmax(step.logits()),
            r.seconds
        );
    })
    .map_err(|e| format!("replay: {e}"))?;
    println!("{report}");
    if let Some(path) = errors_path {
        let mut w = std::io::BufWriter::new(
            std::fs::File::create(&path).map_err(|e| format!("{path}: {e}"))?,
        );
        for (step, name, e) in &report.errors {
            writeln!(w, "{step}\t{name}\t{e:e}").map_err(|e| format!("{path}: {e}"))?;
        }
        w.flush().map_err(|e| format!("{path}: {e}"))?;
    }
    let within = tolerance.is_none_or(|t| report.max_error() < t);
    if let Some(t) = tolerance {
        println!(
            "  max relative error {:.2e} {} tolerance {t:.0e}",
            report.max_error(),
            if within { "within" } else { "OUTSIDE" }
        );
    }
    Ok(report.greedy_identical() && within)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(2)
        }
    }
}

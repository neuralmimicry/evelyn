//! `evelyn-capture-moe <model.gguf> <token-ids.txt> <outdir> <layers> [max-tokens] [context]`
//!
//! Stage Q4-4 capture. Runs real text through the first layers of a
//! mixture-of-experts model and records, for each listed layer (`0,1`), each
//! FFN input and the experts the router chose for it (see
//! `evelyn::expert_regions`). Only the layers up to the last one listed are
//! computed: a layer's inputs do not depend on later layers.
//!
//! `token-ids.txt` holds one document per line (token ids separated by
//! spaces, as `qwen4-oracle-dump --tokenize` writes them). Each document
//! starts a new session; documents longer than `context` tokens (default
//! 1024) continue in a fresh session. The run stops after `max-tokens`
//! tokens (default: all). The checkpoint is mapped, not read.

use evelyn::expert_regions::{MoeCapture, read_token_documents};
use evelyn::runtime::{LoadOptions, Model, Session};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "usage: evelyn-capture-moe <model.gguf> <token-ids.txt> <outdir> <layers> [max-tokens] [context]";

fn run(a: &[String]) -> Result<(), String> {
    if a.len() < 5 {
        return Err(USAGE.into());
    }
    let layers: Vec<usize> = a[4]
        .split(',')
        .map(|s| s.trim().parse().map_err(|_| format!("bad layer {s:?}")))
        .collect::<Result<_, _>>()?;
    let max_tokens: usize = a
        .get(5)
        .map_or(Ok(usize::MAX), |s| s.parse())
        .map_err(|_| "invalid max-tokens")?;
    let context: usize = a
        .get(6)
        .map_or(Ok(1024), |s| s.parse())
        .map_err(|_| "invalid context")?;
    if context == 0 || layers.is_empty() {
        return Err(USAGE.into());
    }
    let docs = read_token_documents(Path::new(&a[2])).map_err(|e| format!("tokens: {e}"))?;
    let t0 = Instant::now();
    let model = Model::load_with(
        &a[1],
        LoadOptions {
            mmap: true,
            ..LoadOptions::default()
        },
    )
    .map_err(|e| format!("load: {e}"))?;
    let depth = layers.iter().max().map_or(0, |l| l + 1);
    eprintln!(
        "loaded {} ({} layers) in {:.1}s; capturing layers {layers:?} ({depth} computed) from {} documents",
        model.cfg.arch,
        model.cfg.layers,
        t0.elapsed().as_secs_f32(),
        docs.len()
    );
    let capture = MoeCapture::create(&model, Path::new(&a[3]), &layers)
        .map_err(|e| format!("capture: {e}"))?;
    let t = Instant::now();
    let mut fed = 0usize;
    'docs: for doc in &docs {
        for window in doc.chunks(context) {
            let mut s = Session::new(&model);
            for &tok in window {
                if fed >= max_tokens {
                    break 'docs;
                }
                s.step_prefix(tok, &capture, &mut |_, _, _| {}, depth)
                    .map_err(|e| format!("token {fed}: {e}"))?;
                fed += 1;
                if fed.is_multiple_of(2000) {
                    eprintln!(
                        "{fed} tokens, {:.1} ms/token",
                        t.elapsed().as_secs_f64() * 1e3 / fed as f64
                    );
                }
            }
        }
    }
    let source = format!(
        "{} ({} documents, context {context})",
        Path::new(&a[2])
            .file_name()
            .map_or_else(|| a[2].clone(), |f| f.to_string_lossy().into_owned()),
        docs.len()
    );
    let info = capture
        .finish(fed as u64, &source)
        .map_err(|e| format!("capture: {e}"))?;
    println!(
        "captured {fed} tokens in {:.1}s ({:.1} ms/token): {}",
        t.elapsed().as_secs_f64(),
        t.elapsed().as_secs_f64() * 1e3 / fed.max(1) as f64,
        info.layers
            .iter()
            .map(|(l, n)| format!("layer {l}: {n} inputs"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(())
}

fn main() -> ExitCode {
    let a: Vec<String> = std::env::args().collect();
    match run(&a) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("evelyn-capture-moe: {e}");
            ExitCode::from(2)
        }
    }
}

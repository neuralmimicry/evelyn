//! `evelyn-expert-regions <model.gguf> <calibration-capture> <held-out-capture> <curves.json> <neuron> <outdir> <layers> [headroom] [steps] [min-inputs]`
//!
//! Stage Q4-4 bank export. For every listed layer (`0,1`) it fits a
//! knowledge region for each routed expert and the shared expert on the
//! real activations of `evelyn-capture-moe` (every routed input sets the
//! ranges and up gains), scores each region's analog output on the routed
//! inputs of the held-out capture, and writes the meshes, `bank.json` (for
//! `aarnn-knowledge-serve --bank`) and `report.json` into `outdir`.
//!
//! Defaults: headroom 2.0, 1000 neuron steps (warm-up 100), and at least
//! 256 calibration inputs per routed expert (rarely routed experts are
//! topped up with their nearest-to-routed real inputs).

use evelyn::curve::MeasuredCurve;
use evelyn::expert_regions::{LayerCapture, RegionSettings, fit_regions, write_bank};
use evelyn::gguf::Gguf;
use evelyn::import::{FfnBlock, moe_layout};
use serde_json::json;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const USAGE: &str = "usage: evelyn-expert-regions <model.gguf> <calibration-capture> <held-out-capture> <curves.json> <neuron> <outdir> <layers> [headroom] [steps] [min-inputs]";

fn quantile(v: &[f32], q: f32) -> f32 {
    let mut s = v.to_vec();
    s.sort_by(f32::total_cmp);
    s.get(((s.len() as f32 - 1.0) * q).round() as usize)
        .copied()
        .unwrap_or(f32::NAN)
}

fn run(a: &[String]) -> Result<bool, String> {
    if a.len() < 8 {
        return Err(USAGE.into());
    }
    let model = Path::new(&a[1]);
    let layers: Vec<usize> = a[7]
        .split(',')
        .map(|s| s.trim().parse().map_err(|_| format!("bad layer {s:?}")))
        .collect::<Result<_, _>>()?;
    let s = RegionSettings {
        headroom: a
            .get(8)
            .map_or(Ok(2.0), |v| v.parse())
            .map_err(|_| "invalid headroom")?,
        steps: a
            .get(9)
            .map_or(Ok(1000), |v| v.parse())
            .map_err(|_| "invalid steps")?,
        min_inputs: a
            .get(10)
            .map_or(Ok(256), |v| v.parse())
            .map_err(|_| "invalid min-inputs")?,
    };
    if s.steps == 0 {
        return Err("neuron steps must be greater than zero".into());
    }
    let curves = MeasuredCurve::load_all(&a[4])?;
    let curve = curves
        .iter()
        .find(|c| c.neuron == a[5])
        .ok_or_else(|| format!("no curve {}", a[5]))?;
    let outdir = Path::new(&a[6]);
    std::fs::create_dir_all(outdir).map_err(|e| format!("{}: {e}", outdir.display()))?;
    let g = Gguf::open(model).map_err(|e| format!("open: {e}"))?;
    let dim = g
        .tensors
        .get("token_embd.weight")
        .ok_or("no token_embd.weight")?
        .dims[0] as usize;
    let mut all = Vec::new();
    let mut summary = Vec::new();
    let mut ok = true;
    for &layer in &layers {
        let layout = moe_layout(&g, layer)
            .ok_or_else(|| format!("layer {layer} is not a mixture-of-experts layer"))?;
        let t = Instant::now();
        let calibration = LayerCapture::read(Path::new(&a[2]), layer)
            .map_err(|e| format!("calibration capture: {e}"))?;
        let held_out = LayerCapture::read(Path::new(&a[3]), layer)
            .map_err(|e| format!("held-out capture: {e}"))?;
        let mut blocks: Vec<FfnBlock> = (0..layout.experts).map(FfnBlock::Expert).collect();
        if layout.shared_hidden.is_some() {
            blocks.push(FfnBlock::Shared);
        }
        eprintln!(
            "layer {layer}: {} calibration and {} held-out inputs; fitting {} regions",
            calibration.inputs.len(),
            held_out.inputs.len(),
            blocks.len()
        );
        let n = AtomicUsize::new(0);
        let total = blocks.len();
        let done = |r: &Result<evelyn::expert_regions::RegionReport, String>| {
            let i = n.fetch_add(1, Ordering::Relaxed) + 1;
            match r {
                Ok(r) => eprintln!(
                    "  [{i}/{total}] {}: {} routed (+{} near), {} held out, mean {}",
                    r.key,
                    r.routed,
                    r.near_routed,
                    r.held_out,
                    r.mean.map_or("-".into(), |m| format!("{:.2} %", m * 100.0))
                ),
                Err(e) => eprintln!("  [{i}/{total}] {e}"),
            }
        };
        let results = fit_regions(
            model,
            layer,
            &calibration,
            &held_out,
            &blocks,
            curve,
            s,
            outdir,
            &done,
        )
        .map_err(|e| format!("layer {layer}: {e}"))?;
        let mut reports = Vec::new();
        for r in results {
            match r {
                Ok(r) => reports.push(r),
                Err(e) => {
                    eprintln!("layer {layer}: {e}");
                    ok = false;
                }
            }
        }
        let means: Vec<f32> = reports.iter().filter_map(|r| r.mean).collect();
        let unscored = reports.iter().filter(|r| r.mean.is_none()).count();
        let topped_up = reports.iter().filter(|r| r.near_routed > 0).count();
        let worst = reports
            .iter()
            .filter(|r| r.mean.is_some())
            .max_by(|x, y| x.mean.unwrap_or(0.0).total_cmp(&y.mean.unwrap_or(0.0)));
        let not_met = reports.iter().filter(|r| !r.gate_met || !r.up_met).count();
        println!(
            "layer {layer}: {} regions in {:.0}s; held-out analog error mean {:.2} %, median {:.2} %, 95th percentile {:.2} %, worst {} ({}); {unscored} without held-out inputs; {topped_up} topped up with near-routed inputs; {not_met} codes outside tolerance",
            reports.len(),
            t.elapsed().as_secs_f64(),
            means.iter().sum::<f32>() / means.len().max(1) as f32 * 100.0,
            quantile(&means, 0.5) * 100.0,
            quantile(&means, 0.95) * 100.0,
            worst.map_or("-".into(), |w| format!(
                "{:.2} %",
                w.mean.unwrap_or(0.0) * 100.0
            )),
            worst.map_or("-", |w| w.key.as_str()),
        );
        summary.push(json!({
            "layer": layer,
            "regions": reports.len(),
            "calibration_inputs": calibration.inputs.len(),
            "held_out_inputs": held_out.inputs.len(),
            "mean": means.iter().sum::<f32>() / means.len().max(1) as f32,
            "median": quantile(&means, 0.5),
            "p95": quantile(&means, 0.95),
            "unscored": unscored,
            "topped_up": topped_up,
            "codes_outside_tolerance": not_met,
        }));
        all.extend(reports);
    }
    let name = format!(
        "{}-layers{}",
        g.architecture().unwrap_or("model"),
        layers
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("-")
    );
    write_bank(outdir, &name, dim, &all).map_err(|e| format!("bank.json: {e}"))?;
    std::fs::write(
        outdir.join("report.json"),
        serde_json::to_vec_pretty(&json!({
            "model": model.file_name().map(|f| f.to_string_lossy().into_owned()),
            "calibration_capture": a[2],
            "held_out_capture": a[3],
            "neuron": curve.neuron,
            "headroom": s.headroom,
            "steps": s.steps,
            "warmup": s.steps / 10,
            "min_inputs": s.min_inputs,
            "layers": summary,
            "regions": all,
        }))
        .map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("report.json: {e}"))?;
    println!(
        "wrote {} regions and bank.json to {}",
        all.len(),
        outdir.display()
    );
    Ok(ok)
}

fn main() -> ExitCode {
    let a: Vec<String> = std::env::args().collect();
    match run(&a) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("evelyn-expert-regions: {e}");
            ExitCode::from(2)
        }
    }
}

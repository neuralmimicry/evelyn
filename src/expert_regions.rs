//! Expert-bank knowledge regions calibrated on real activations (Qwen4
//! stage Q4-4).
//!
//! Q4-2 fitted every expert mesh on proxy inputs (token embeddings through
//! the layer's own FFN mixer). Q4-4 calibrates the meshes on the inputs the
//! experts really receive and serves them from AARNN:
//!
//! 1. **Capture.** Evelyn's runtime, which matches llama.cpp b13141, runs
//!    real text through the first layers ([`Session::step_prefix`]).
//!    [`MoeCapture`] records each FFN input of the chosen layers together
//!    with the experts the router chose for it.
//! 2. **Fit.** Each routed expert's mesh is planned on every captured input
//!    the router sent to it, so its gate range and its per-channel up gains
//!    cover all of them (Q4-2 used a sample of at most 512). The shared
//!    expert sees every input. An expert with fewer than `min_inputs` routed
//!    inputs also gets the captured inputs that came closest to being routed
//!    to it (largest router logit relative to the k-th best), which are real
//!    activations from the same layer.
//! 3. **Check.** Each mesh's analog output is scored against the exact
//!    block on the routed inputs of separate, held-out text.
//! 4. **Export.** Every mesh is written as an AARNN knowledge region and
//!    listed in `bank.json` under its key (`N:E`, `N:shared`), for
//!    `aarnn-knowledge-serve --bank`. [`crate::remote::ExpertBankFfn`] then
//!    serves the layers from the bank while the router stays in Evelyn.
//!
//! [`Session::step_prefix`]: crate::runtime::Session::step_prefix

use crate::curve::MeasuredCurve;
use crate::dense::MatVec;
use crate::experts::check_mesh;
use crate::gguf::Gguf;
use crate::import::{FfnBlock, import_block, import_router};
use crate::mesh::export;
use crate::remote::bank_key;
use crate::runtime::{FfnBackend, Model};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Read token ids written one document per line (ids separated by
/// whitespace), as `tools/qwen4-oracle`'s dumper writes them with
/// `--tokenize`. Empty lines are skipped.
pub fn read_token_documents(path: &Path) -> io::Result<Vec<Vec<u32>>> {
    std::fs::read_to_string(path)?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split_whitespace()
                .map(|t| {
                    t.parse::<u32>().map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidData, format!("bad token id {t:?}"))
                    })
                })
                .collect()
        })
        .collect()
}

/// `capture.json`: what a capture directory holds.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CaptureInfo {
    pub schema_version: u32,
    /// Model width: the length of every captured input.
    pub dim: usize,
    /// Experts the router chose per input.
    pub experts_used: usize,
    /// Tokens fed.
    pub tokens: u64,
    /// Inputs captured per layer.
    pub layers: BTreeMap<usize, u64>,
    /// Free-form description of the text.
    pub source: String,
}

struct LayerWriter {
    inputs: BufWriter<File>,
    experts: BufWriter<File>,
    count: u64,
}

fn input_file(dir: &Path, layer: usize) -> PathBuf {
    dir.join(format!("layer{layer}.inputs.f32"))
}

fn experts_file(dir: &Path, layer: usize) -> PathBuf {
    dir.join(format!("layer{layer}.experts.u16"))
}

/// A feed-forward backend that runs every block from the weights and
/// records, for the chosen mixture-of-experts layers, each FFN input and the
/// experts the router chose for it. Files are written as the run goes:
/// `layerN.inputs.f32` (row-major little-endian f32, one model-width row per
/// token) and `layerN.experts.u16` (the chosen experts per token, best
/// first), then `capture.json` on [`MoeCapture::finish`].
pub struct MoeCapture<'m> {
    model: &'m Model,
    dir: PathBuf,
    writers: Mutex<BTreeMap<usize, LayerWriter>>,
    error: Mutex<Option<io::Error>>,
}

impl<'m> MoeCapture<'m> {
    /// Start a capture of `layers` into `dir` (created if needed).
    pub fn create(model: &'m Model, dir: &Path, layers: &[usize]) -> io::Result<Self> {
        if model.cfg.experts_used == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the model has no mixture-of-experts layers",
            ));
        }
        std::fs::create_dir_all(dir)?;
        let mut writers = BTreeMap::new();
        for &l in layers {
            if l >= model.cfg.layers {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("layer {l} of {}", model.cfg.layers),
                ));
            }
            writers.insert(
                l,
                LayerWriter {
                    inputs: BufWriter::new(File::create(input_file(dir, l))?),
                    experts: BufWriter::new(File::create(experts_file(dir, l))?),
                    count: 0,
                },
            );
        }
        Ok(Self {
            model,
            dir: dir.to_path_buf(),
            writers: Mutex::new(writers),
            error: Mutex::new(None),
        })
    }

    /// Inputs captured so far, per layer.
    pub fn counts(&self) -> BTreeMap<usize, u64> {
        self.writers
            .lock()
            .map(|w| w.iter().map(|(l, w)| (*l, w.count)).collect())
            .unwrap_or_default()
    }

    /// Flush the files and write `capture.json`.
    pub fn finish(self, tokens: u64, source: &str) -> io::Result<CaptureInfo> {
        if let Some(e) = self.error.into_inner().map_err(|_| poisoned())? {
            return Err(e);
        }
        let mut layers = BTreeMap::new();
        for (l, mut w) in self.writers.into_inner().map_err(|_| poisoned())? {
            w.inputs.flush()?;
            w.experts.flush()?;
            layers.insert(l, w.count);
        }
        let info = CaptureInfo {
            schema_version: 1,
            dim: self.model.cfg.dim,
            experts_used: self.model.cfg.experts_used,
            tokens,
            layers,
            source: source.to_string(),
        };
        std::fs::write(
            self.dir.join("capture.json"),
            serde_json::to_vec_pretty(&info)?,
        )?;
        Ok(info)
    }

    fn record(&self, layer: usize, blocks: &[FfnBlock], x: &[f32]) -> io::Result<()> {
        let mut writers = self.writers.lock().map_err(|_| poisoned())?;
        let Some(w) = writers.get_mut(&layer) else {
            return Ok(());
        };
        let experts: Vec<u16> = blocks
            .iter()
            .filter_map(|b| match b {
                FfnBlock::Expert(e) => Some(*e as u16),
                _ => None,
            })
            .collect();
        if experts.len() != self.model.cfg.experts_used {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "layer {layer}: {} experts chosen, expected {}",
                    experts.len(),
                    self.model.cfg.experts_used
                ),
            ));
        }
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        w.inputs.write_all(&bytes)?;
        let ids: Vec<u8> = experts.iter().flat_map(|e| e.to_le_bytes()).collect();
        w.experts.write_all(&ids)?;
        w.count += 1;
        Ok(())
    }
}

fn poisoned() -> io::Error {
    io::Error::other("capture lock poisoned")
}

impl FfnBackend for MoeCapture<'_> {
    fn ffn(&self, layer: usize, x: &[f32]) -> Vec<f32> {
        self.model.dense_ffn(layer, x)
    }

    fn blocks(&self, layer: usize, blocks: &[FfnBlock], x: &[f32]) -> Vec<Option<Vec<f32>>> {
        if let Err(e) = self.record(layer, blocks, x)
            && let Ok(mut slot) = self.error.lock()
            && slot.is_none()
        {
            *slot = Some(e);
        }
        vec![None; blocks.len()]
    }
}

/// The captured inputs of one layer.
pub struct LayerCapture {
    pub layer: usize,
    pub inputs: Vec<Vec<f32>>,
    /// Per input, the experts the router chose, best first.
    pub experts: Vec<Vec<u16>>,
}

impl LayerCapture {
    /// Read layer `layer` of the capture in `dir`.
    pub fn read(dir: &Path, layer: usize) -> io::Result<Self> {
        let info: CaptureInfo = serde_json::from_slice(&std::fs::read(dir.join("capture.json"))?)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let count = *info.layers.get(&layer).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("{}: layer {layer} was not captured", dir.display()),
            )
        })? as usize;
        let (dim, k) = (info.dim, info.experts_used);
        let mut raw = Vec::new();
        File::open(input_file(dir, layer))?.read_to_end(&mut raw)?;
        let mut ids = Vec::new();
        File::open(experts_file(dir, layer))?.read_to_end(&mut ids)?;
        if raw.len() != count * dim * 4 || ids.len() != count * k * 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{}: layer {layer} files do not hold {count} inputs",
                    dir.display()
                ),
            ));
        }
        let inputs = raw
            .chunks_exact(dim * 4)
            .map(|row| {
                row.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            })
            .collect();
        let experts = ids
            .chunks_exact(k * 2)
            .map(|row| {
                row.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect()
            })
            .collect();
        Ok(Self {
            layer,
            inputs,
            experts,
        })
    }

    /// Indices of the inputs the router sent to `expert`.
    pub fn routed(&self, expert: usize) -> Vec<usize> {
        self.experts
            .iter()
            .enumerate()
            .filter(|(_, ids)| ids.iter().any(|&e| e as usize == expert))
            .map(|(i, _)| i)
            .collect()
    }
}

/// Settings for [`fit_regions`].
#[derive(Clone, Copy, Debug)]
pub struct RegionSettings {
    /// Range headroom over the calibrated extremes (gain control).
    pub headroom: f32,
    /// AARNN neuron steps per evaluation (warm-up is a tenth of it).
    pub steps: usize,
    /// Fewest calibration inputs per routed expert; rarely routed experts
    /// are topped up with the nearest-to-routed inputs.
    pub min_inputs: usize,
}

/// One region's calibration and held-out check.
#[derive(Clone, Debug, Serialize)]
pub struct RegionReport {
    /// Bank key (`N:E`, `N:shared`).
    pub key: String,
    /// Mesh directory, relative to the bank.
    pub mesh: String,
    /// Captured inputs the router sent to the block (all inputs for the
    /// shared expert).
    pub routed: usize,
    /// Nearest-to-routed inputs added because the expert was rarely routed.
    pub near_routed: usize,
    /// Held-out inputs scored.
    pub held_out: usize,
    /// Mean, median and largest per-input relative analog error on the
    /// held-out inputs (`None` without held-out inputs).
    pub mean: Option<f32>,
    pub median: Option<f32>,
    pub max: Option<f32>,
    /// Held-out inputs with a nearly silent exact output, and the mean error
    /// over the others.
    pub near_silent: usize,
    pub mean_without_near_silent: Option<f32>,
    /// Gate and up hidden channels clipped on the worst held-out input.
    pub worst_gate_clipped: usize,
    pub worst_up_clipped: usize,
    pub gate_units: usize,
    pub up_units: usize,
    pub gate_met: bool,
    pub up_met: bool,
    pub gate_range: (f32, f32),
}

/// Router logit of every expert minus the k-th largest logit, per input: an
/// expert is routed where this is at least zero, and the largest negative
/// values are the inputs that came closest to being routed to it.
fn router_margins(router: &crate::dense::Dense, inputs: &[Vec<f32>], k: usize) -> Vec<Vec<f32>> {
    inputs
        .par_iter()
        .map(|x| {
            let logits = router.matvec(x);
            let mut sorted = logits.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let kth = sorted[k.clamp(1, sorted.len()) - 1];
            logits.iter().map(|l| l - kth).collect()
        })
        .collect()
}

/// Calibration input indices of a block: the routed inputs, topped up to
/// `min_inputs` with the nearest-to-routed ones for a rarely routed expert.
fn calibration_indices(
    capture: &LayerCapture,
    block: FfnBlock,
    margins: Option<&[Vec<f32>]>,
    min_inputs: usize,
) -> (Vec<usize>, usize) {
    let FfnBlock::Expert(e) = block else {
        return ((0..capture.inputs.len()).collect(), 0);
    };
    let mut idx = capture.routed(e);
    let routed = idx.len();
    if routed >= min_inputs {
        return (idx, 0);
    }
    let Some(margins) = margins else {
        return (idx, 0);
    };
    let taken: BTreeSet<usize> = idx.iter().copied().collect();
    let mut near: Vec<usize> = (0..capture.inputs.len())
        .filter(|i| !taken.contains(i))
        .collect();
    near.sort_by(|&a, &b| margins[b][e].total_cmp(&margins[a][e]).then(a.cmp(&b)));
    near.truncate(min_inputs - routed);
    let added = near.len();
    idx.extend(near);
    idx.sort_unstable();
    (idx, added)
}

/// Fit, check and export the regions of `blocks` of `layer` into `outdir`,
/// calibrated on `calibration` and checked on `held_out` (see the module
/// docs). `path` is the checkpoint; each worker opens its own reader.
/// `done` is called after each block.
#[allow(clippy::too_many_arguments)]
pub fn fit_regions(
    path: &Path,
    layer: usize,
    calibration: &LayerCapture,
    held_out: &LayerCapture,
    blocks: &[FfnBlock],
    curve: &MeasuredCurve,
    s: RegionSettings,
    outdir: &Path,
    done: &(dyn Fn(&Result<RegionReport, String>) + Sync),
) -> io::Result<Vec<Result<RegionReport, String>>> {
    let mut g = Gguf::open(path)?;
    let k = calibration.experts.first().map_or(0, Vec::len);
    let needs_margins = blocks.iter().any(|b| match b {
        FfnBlock::Expert(e) => calibration.routed(*e).len() < s.min_inputs,
        _ => false,
    });
    let margins = if needs_margins {
        let router = import_router(&mut g, layer)?;
        Some(router_margins(&router, &calibration.inputs, k))
    } else {
        None
    };
    let readers: Mutex<Vec<Gguf>> = Mutex::new(vec![g]);
    let results = blocks
        .par_iter()
        .map(|&block| {
            let reader = readers.lock().expect("reader pool").pop();
            let mut g = match reader {
                Some(g) => g,
                None => Gguf::open(path).map_err(|e| format!("open {}: {e}", path.display()))?,
            };
            let r = fit_one(
                &mut g,
                layer,
                calibration,
                held_out,
                block,
                margins.as_deref(),
                curve,
                s,
                outdir,
            );
            readers.lock().expect("reader pool").push(g);
            done(&r);
            r
        })
        .collect();
    Ok(results)
}

#[allow(clippy::too_many_arguments)]
fn fit_one(
    g: &mut Gguf,
    layer: usize,
    calibration: &LayerCapture,
    held_out: &LayerCapture,
    block: FfnBlock,
    margins: Option<&[Vec<f32>]>,
    curve: &MeasuredCurve,
    s: RegionSettings,
    outdir: &Path,
) -> Result<RegionReport, String> {
    let key = bank_key(layer, block);
    let ffn = import_block(g, layer, block).map_err(|e| format!("{key}: import: {e}"))?;
    let (idx, near_routed) = calibration_indices(calibration, block, margins, s.min_inputs);
    if idx.is_empty() {
        return Err(format!("{key}: no calibration inputs"));
    }
    let shared;
    let picked: Vec<Vec<f32>>;
    let calib: &[Vec<f32>] = if idx.len() == calibration.inputs.len() {
        shared = &calibration.inputs;
        shared
    } else {
        picked = idx.iter().map(|&i| calibration.inputs[i].clone()).collect();
        &picked
    };
    let held: Vec<Vec<f32>> = match block {
        FfnBlock::Expert(e) => held_out
            .routed(e)
            .into_iter()
            .map(|i| held_out.inputs[i].clone())
            .collect(),
        _ => held_out.inputs.clone(),
    };
    let check = check_mesh(&ffn.mlp, ffn.activation, calib, &held, curve, s.headroom);
    let dir_name = match block {
        FfnBlock::Expert(e) => format!("l{layer}-e{e}"),
        FfnBlock::Shared => format!("l{layer}-shared"),
        FfnBlock::Dense => format!("l{layer}"),
    };
    export(
        &outdir.join(&dir_name),
        &format!("{}-{}-{}", ffn.arch, block.label(layer), curve.neuron),
        &ffn.mlp,
        &check.plan,
        curve,
        s.steps,
        s.steps / 10,
    )
    .map_err(|e| format!("{key}: export: {e}"))?;
    let scored = !held.is_empty();
    Ok(RegionReport {
        key,
        mesh: format!("{dir_name}/mesh.json"),
        routed: idx.len() - near_routed,
        near_routed,
        held_out: held.len(),
        mean: scored.then_some(check.mean),
        median: scored.then_some(check.median),
        max: scored.then_some(check.max),
        near_silent: check.near_silent,
        mean_without_near_silent: scored.then_some(check.mean_without_near_silent),
        worst_gate_clipped: check.worst.gate_clipped,
        worst_up_clipped: check.worst.up_clipped,
        gate_units: check.plan.gate_code.units.len() + 1,
        up_units: check.plan.up_code.units.len() + 1,
        gate_met: check.plan.gate_met,
        up_met: check.plan.up_met,
        gate_range: check.plan.gate_range,
    })
}

/// Write `bank.json` for `aarnn-knowledge-serve --bank`: every region's key
/// and mesh, relative to `outdir`.
pub fn write_bank(
    outdir: &Path,
    name: &str,
    dim: usize,
    regions: &[RegionReport],
) -> io::Result<()> {
    let map: BTreeMap<&str, &str> = regions
        .iter()
        .map(|r| (r.key.as_str(), r.mesh.as_str()))
        .collect();
    let bank = json!({
        "schema_version": 1,
        "name": name,
        "inputs": dim,
        "outputs": dim,
        "regions": map,
    });
    std::fs::write(outdir.join("bank.json"), serde_json::to_vec_pretty(&bank)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capture(experts: Vec<Vec<u16>>) -> LayerCapture {
        LayerCapture {
            layer: 0,
            inputs: experts.iter().map(|_| vec![0.0]).collect(),
            experts,
        }
    }

    #[test]
    fn rarely_routed_experts_get_the_nearest_inputs() {
        let c = capture(vec![vec![0, 1], vec![0, 2], vec![1, 2], vec![0, 1]]);
        // Expert 2 has two routed inputs; the margin ranks the other two.
        let margins = vec![
            vec![0.0, 0.0, -3.0],
            vec![0.0, -1.0, 0.0],
            vec![-2.0, 0.0, 0.0],
            vec![0.0, 0.0, -0.5],
        ];
        let (idx, added) = calibration_indices(&c, FfnBlock::Expert(2), Some(&margins), 3);
        assert_eq!((idx, added), (vec![1, 2, 3], 1));
        let (idx, added) = calibration_indices(&c, FfnBlock::Expert(0), Some(&margins), 3);
        assert_eq!((idx, added), (vec![0, 1, 3], 0));
        let (idx, added) = calibration_indices(&c, FfnBlock::Shared, Some(&margins), 9);
        assert_eq!((idx, added), (vec![0, 1, 2, 3], 0));
        assert_eq!(c.routed(1), [0, 2, 3]);
    }

    #[test]
    fn margins_are_zero_at_the_kth_expert() {
        let router = crate::dense::Dense::new(1, 4, vec![1.0, 3.0, 2.0, -1.0], vec![0.0; 4]);
        let m = router_margins(&router, &[vec![1.0]], 2);
        assert_eq!(m[0], [-1.0, 1.0, 0.0, -3.0]);
    }
}

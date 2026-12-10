//! Reader for llama.cpp oracle dumps (`tools/qwen4-oracle/dump.cpp`).
//!
//! A dump records one llama.cpp b13141 run: for every `llama_decode` call
//! (a step) the tokens fed, the named graph tensors the callback saw (in
//! graph order, so a name that occurs twice in a layer, like `hc_mixed`,
//! appears twice) and the last token's logits (record `logits`). The
//! prompt is decoded one token per call, then greedy tokens (the lowest id
//! on ties), so every step is one token.
//!
//! [`replay`] feeds the same tokens through Evelyn and compares every
//! intermediate Evelyn traces (named as llama.cpp names them) with the
//! dump, and each step's greedy token.

use crate::relative_error;
use crate::runtime::{FfnBackend, Model, Session, argmax};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io;
use std::path::Path;
use std::time::Instant;

/// One named tensor of a step. Integer tensors (`ffn_moe_topk`,
/// `indexer_top_k`) are converted to f32.
#[derive(Clone, Debug)]
pub struct Record {
    pub name: String,
    /// ggml order: `ne[0]` is the contiguous dimension.
    pub ne: [usize; 4],
    pub is_int: bool,
    pub data: Vec<f32>,
}

/// One `llama_decode` call.
#[derive(Clone, Debug)]
pub struct Step {
    pub index: usize,
    pub tokens: Vec<u32>,
    pub records: Vec<Record>,
}

impl Step {
    /// The `occurrence`-th record named `name` (0 = first in graph order).
    pub fn get(&self, name: &str, occurrence: usize) -> Option<&Record> {
        self.records
            .iter()
            .filter(|r| r.name == name)
            .nth(occurrence)
    }

    /// The `occurrence`-th record of `name` in layer `layer` (`name-layer`).
    pub fn layer(&self, name: &str, layer: usize, occurrence: usize) -> Option<&[f32]> {
        self.get(&format!("{name}-{layer}"), occurrence)
            .map(|r| r.data.as_slice())
    }

    /// The step's last-token logits.
    pub fn logits(&self) -> &[f32] {
        &self
            .get("logits", 0)
            .expect("every step records its logits")
            .data
    }
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(n)
            .filter(|e| *e <= self.data.len())
            .ok_or_else(|| invalid("oracle dump is truncated"))?;
        let s = &self.data[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> io::Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// Parse a dump file.
pub fn read(path: impl AsRef<Path>) -> io::Result<Vec<Step>> {
    parse(&std::fs::read(path)?)
}

/// Parse dump bytes.
pub fn parse(data: &[u8]) -> io::Result<Vec<Step>> {
    let mut c = Cursor { data, at: 0 };
    if c.take(4)? != b"Q4OR" {
        return Err(invalid("not a qwen4-oracle dump"));
    }
    let version = c.u32()?;
    if version != 1 {
        return Err(invalid(format!("oracle dump version {version}")));
    }
    let mut steps = Vec::new();
    while c.at < data.len() {
        if c.take(4)? != b"STEP" {
            return Err(invalid("oracle dump: step marker missing"));
        }
        let index = c.u32()? as usize;
        let n_tokens = c.u32()? as usize;
        let tokens = (0..n_tokens)
            .map(|_| c.u32())
            .collect::<io::Result<Vec<u32>>>()?;
        let n_records = c.u32()? as usize;
        let mut records = Vec::with_capacity(n_records);
        for _ in 0..n_records {
            let len = c.u16()? as usize;
            let name = String::from_utf8(c.take(len)?.to_vec())
                .map_err(|_| invalid("oracle dump: tensor name is not UTF-8"))?;
            let head = c.take(4)?;
            let is_int = head[0] == 1;
            let mut ne = [0usize; 4];
            for n in &mut ne {
                *n = usize::try_from(c.i64()?).map_err(|_| invalid("negative extent"))?;
            }
            let count: usize = ne.iter().product();
            let raw = c.take(count * 4)?;
            let data = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| {
                    if is_int {
                        i32::from_le_bytes(b) as f32
                    } else {
                        f32::from_le_bytes(b)
                    }
                })
                .collect();
            records.push(Record {
                name,
                ne,
                is_int,
                data,
            });
        }
        steps.push(Step {
            index,
            tokens,
            records,
        });
    }
    Ok(steps)
}

/// Name without its `-<layer>` suffix.
pub fn kind(name: &str) -> &str {
    match name.rsplit_once('-') {
        Some((b, l)) if !l.is_empty() && l.bytes().all(|c| c.is_ascii_digit()) => b,
        _ => name,
    }
}

fn layer_of(name: &str) -> Option<usize> {
    name.rsplit_once('-').and_then(|(_, l)| l.parse().ok())
}

/// What [`replay`] found.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub steps: usize,
    /// Tensors compared.
    pub compared: usize,
    /// Largest relative (RMS-normalised) error per tensor kind, with the
    /// step and full name where it occurred.
    pub worst: BTreeMap<String, (f32, usize, String)>,
    /// Routed experts or indexer blocks chosen differently, per kind.
    pub selection_mismatches: BTreeMap<String, Vec<String>>,
    /// Selections compared, per kind.
    pub selections: BTreeMap<String, usize>,
    /// The largest relative gap, in llama.cpp's own router probabilities,
    /// between an expert only llama.cpp chose and one only Evelyn chose
    /// (`(p_theirs - p_ours) / p_theirs`). Small values mean the differing
    /// choices were near ties.
    pub moe_tie_gap: f32,
    /// Every comparison: step, tensor name, relative error.
    pub errors: Vec<(usize, String, f32)>,
    /// Structural problems: a tensor llama.cpp has under another shape, a
    /// traced tensor missing from a dump that has its kind, a block whose
    /// pooled key Evelyn did not produce.
    pub failures: Vec<String>,
    /// The kinds Evelyn traced.
    pub traced: BTreeSet<String>,
    /// Per generated position: Evelyn's greedy token and llama.cpp's.
    pub greedy: Vec<(u32, u32)>,
    /// Per generated position: llama.cpp's margin between its best and
    /// second-best logit (small margins are near ties).
    pub margins: Vec<f32>,
    pub seconds: f64,
}

impl Report {
    /// Greedy tokens Evelyn reproduces before the first difference, which
    /// is what a free-running Evelyn would match.
    pub fn greedy_prefix(&self) -> usize {
        self.greedy.iter().take_while(|(a, b)| a == b).count()
    }

    /// Every greedy token identical and nothing structurally wrong.
    pub fn greedy_identical(&self) -> bool {
        self.failures.is_empty() && self.greedy_prefix() == self.greedy.len()
    }

    /// The largest relative error over all kinds.
    pub fn max_error(&self) -> f32 {
        self.worst.values().map(|w| w.0).fold(0.0, f32::max)
    }

    fn value(&mut self, step: usize, name: &str, theirs: &[f32], ours: &[f32]) {
        self.compared += 1;
        if theirs.len() != ours.len() {
            self.failures.push(format!(
                "step {step} {name}: {} values, llama.cpp has {}",
                ours.len(),
                theirs.len()
            ));
            return;
        }
        if ours.is_empty() {
            // Nothing visible yet (the indexer before its first full block).
            return;
        }
        let e = relative_error(theirs, ours);
        let e = if e.is_nan() { f32::INFINITY } else { e };
        self.errors.push((step, name.to_string(), e));
        let w = self
            .worst
            .entry(kind(name).to_string())
            .or_insert((0.0, step, name.to_string()));
        if e > w.0 {
            *w = (e, step, name.to_string());
        }
    }

    /// Compare two selections as sets; `probs` (llama.cpp's router
    /// probabilities) measures how close a differing expert choice was.
    fn selection(
        &mut self,
        step: usize,
        name: &str,
        theirs: &[usize],
        ours: &[usize],
        probs: Option<&[f32]>,
    ) {
        self.compared += 1;
        *self.selections.entry(kind(name).to_string()).or_default() += 1;
        let mut a = theirs.to_vec();
        let mut b = ours.to_vec();
        a.sort_unstable();
        b.sort_unstable();
        if a == b {
            return;
        }
        let mut msg = format!("step {step} {name}: Evelyn {b:?}, llama.cpp {a:?}");
        if let Some(p) = probs {
            let p_of = |e: &usize| p.get(*e).copied().unwrap_or(f32::NAN);
            let only_theirs: Vec<f32> = a.iter().filter(|e| !b.contains(e)).map(p_of).collect();
            let only_ours: Vec<f32> = b.iter().filter(|e| !a.contains(e)).map(p_of).collect();
            let lo = only_theirs.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = only_ours.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let gap = (lo - hi) / lo;
            if gap.is_finite() {
                self.moe_tie_gap = self.moe_tie_gap.max(gap);
            }
            msg += &format!(
                " (llama.cpp probabilities: its own {only_theirs:?}, Evelyn's {only_ours:?}, gap {gap:.1e})"
            );
        }
        self.selection_mismatches
            .entry(kind(name).to_string())
            .or_default()
            .push(msg);
    }
}

impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "compared {} tensors over {} steps in {:.1}s",
            self.compared, self.steps, self.seconds
        )?;
        for (kind, (e, step, name)) in &self.worst {
            writeln!(f, "  {kind:<24} max rel err {e:.2e}  (step {step}, {name})")?;
        }
        for (kind, v) in &self.selection_mismatches {
            writeln!(
                f,
                "  {kind}: {} of {} selections differ",
                v.len(),
                self.selections.get(kind).copied().unwrap_or(0)
            )?;
            for m in v.iter().take(5) {
                writeln!(f, "    {m}")?;
            }
        }
        if self.moe_tie_gap > 0.0 {
            writeln!(
                f,
                "  largest router-probability gap between swapped experts: {:.2e} (relative)",
                self.moe_tie_gap
            )?;
        }
        for m in self.failures.iter().take(20) {
            writeln!(f, "  FAIL {m}")?;
        }
        let ours: Vec<String> = self.greedy.iter().map(|g| g.0.to_string()).collect();
        let theirs: Vec<String> = self.greedy.iter().map(|g| g.1.to_string()).collect();
        writeln!(f, "  greedy Evelyn    {}", ours.join(" "))?;
        writeln!(f, "  greedy llama.cpp {}", theirs.join(" "))?;
        if let Some((i, m)) = self
            .margins
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
        {
            writeln!(
                f,
                "  llama.cpp's smallest greedy margin: {m:.3} (generated token {})",
                i + 1
            )?;
        }
        let k = self.greedy_prefix();
        if let Some(m) = self.margins.get(k).filter(|_| k < self.greedy.len()) {
            writeln!(
                f,
                "  first difference at generated token {}, where llama.cpp's margin is {m:.3}",
                k + 1
            )?;
        }
        write!(
            f,
            "  greedy: {}/{} identical before the first difference",
            self.greedy_prefix(),
            self.greedy.len()
        )
    }
}

/// What [`replay_with`] feeds the runtime besides llama.cpp's tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Only the tokens: errors accumulate through the layers, as in a real
    /// run.
    Free,
    /// Also llama.cpp's block inputs (`hc_mixed`), layer outputs (`l_last`)
    /// and head input (`result_norm`), so each error is one piece's own.
    Forced,
}

/// Replay a dump through Evelyn: feed llama.cpp's tokens (teacher forcing)
/// and compare every traced tensor and each step's greedy token. The last
/// `generated` greedy tokens of the dump are the generation (the final one
/// is the argmax of the last step's logits). `progress` sees each step.
pub fn replay(
    model: &Model,
    steps: &[Step],
    generated: usize,
    ffn: &dyn FfnBackend,
    progress: impl FnMut(usize, &Report),
) -> io::Result<Report> {
    replay_with(model, steps, generated, ffn, Mode::Free, progress)
}

/// [`replay`] in the given [`Mode`].
pub fn replay_with(
    model: &Model,
    steps: &[Step],
    generated: usize,
    ffn: &dyn FfnBackend,
    mode: Mode,
    mut progress: impl FnMut(usize, &Report),
) -> io::Result<Report> {
    if generated == 0 || generated > steps.len() + 1 {
        return Err(invalid(format!(
            "{generated} generated tokens in a dump of {} steps",
            steps.len()
        )));
    }
    let prompt = steps.len() + 1 - generated;
    let t0 = Instant::now();
    let mut session = Session::new(model);
    let mut report = Report {
        steps: steps.len(),
        ..Report::default()
    };
    // Visible indexer blocks per layer at the previous step.
    let mut visible_before: HashMap<String, usize> = HashMap::new();
    for (pos, step) in steps.iter().enumerate() {
        if step.tokens.len() != 1 {
            return Err(invalid(format!(
                "step {pos} decodes {} tokens; replay needs one per step",
                step.tokens.len()
            )));
        }
        let mut traced: Vec<(String, Vec<f32>)> = Vec::new();
        let mut forced: HashMap<String, usize> = HashMap::new();
        let logits = session.step_forced(
            step.tokens[0],
            ffn,
            &mut |name, layer, v| {
                let name = match layer {
                    Some(l) => format!("{name}-{l}"),
                    None => name.to_string(),
                };
                traced.push((name, v.to_vec()));
            },
            &mut |name, layer, v| {
                if mode != Mode::Forced {
                    return;
                }
                let name = match layer {
                    Some(l) => format!("{name}-{l}"),
                    None => name.to_string(),
                };
                let occ = forced.entry(name.clone()).or_default();
                if let Some(r) = step.get(&name, *occ)
                    && r.data.len() == v.len()
                {
                    v.copy_from_slice(&r.data);
                }
                *occ += 1;
            },
        )?;
        let kinds_in_dump: BTreeSet<&str> = step.records.iter().map(|r| kind(&r.name)).collect();
        let mut occurrences: HashMap<&str, usize> = HashMap::new();
        let mut chosen: HashMap<usize, Vec<usize>> = HashMap::new();
        for (name, ours) in &traced {
            let k = kind(name);
            report.traced.insert(k.to_string());
            let occ = occurrences.entry(name.as_str()).or_default();
            let at = *occ;
            *occ += 1;
            if !kinds_in_dump.contains(k) {
                continue;
            }
            let Some(rec) = step.get(name, at) else {
                report.failures.push(format!(
                    "step {pos} {name}#{at}: llama.cpp has no such tensor"
                ));
                continue;
            };
            let theirs = &rec.data;
            match k {
                // Scores cover every block of the cache, -inf where not
                // visible; Evelyn reports the visible blocks.
                "indexer_score" => {
                    let visible = theirs.iter().filter(|s| s.is_finite()).count();
                    if theirs[..visible.min(theirs.len())]
                        .iter()
                        .any(|s| !s.is_finite())
                    {
                        report.failures.push(format!(
                            "step {pos} {name}: llama.cpp scores are not a prefix"
                        ));
                    }
                    report.value(pos, name, &theirs[..visible], ours);
                }
                // Chosen blocks as sets. Below the budget llama.cpp pads
                // the choice with invisible blocks (masked causally); only
                // the visible ones count.
                "indexer_top_k" => {
                    let scores = step
                        .layer("indexer_score", layer_of(name).unwrap_or(0), 0)
                        .unwrap_or(&[]);
                    let visible = scores.iter().filter(|s| s.is_finite()).count();
                    let a: Vec<usize> = theirs
                        .iter()
                        .map(|&p| p as usize)
                        .filter(|&p| p < visible)
                        .collect();
                    let b: Vec<usize> = ours.iter().map(|&p| p as usize).collect();
                    report.selection(pos, name, &a, &b, None);
                }
                // Only meaningful when a block completes (the dump pads it
                // at other steps); Evelyn traces it only then.
                "indexer_pool_k_new" => report.value(pos, name, theirs, ours),
                "ffn_moe_topk" => {
                    let a: Vec<usize> = theirs.iter().map(|&e| e as usize).collect();
                    let b: Vec<usize> = ours.iter().map(|&e| e as usize).collect();
                    let l = layer_of(name).unwrap_or(0);
                    chosen.insert(l, b.clone());
                    let probs = step.layer("ffn_moe_probs", l, 0);
                    report.selection(pos, name, &a, &b, probs);
                }
                // Weights in selection order: compare per expert, and only
                // when the same experts were chosen.
                "ffn_moe_weights_norm" => {
                    let l = layer_of(name).unwrap_or(0);
                    let theirs_e = step.layer("ffn_moe_topk", l, 0).unwrap_or(&[]);
                    let ours_e = chosen.get(&l).cloned().unwrap_or_default();
                    let mut a: Vec<(usize, f32)> = theirs_e
                        .iter()
                        .map(|&e| e as usize)
                        .zip(theirs.iter().copied())
                        .collect();
                    let mut b: Vec<(usize, f32)> =
                        ours_e.into_iter().zip(ours.iter().copied()).collect();
                    a.sort_by_key(|p| p.0);
                    b.sort_by_key(|p| p.0);
                    if a.iter().map(|p| p.0).eq(b.iter().map(|p| p.0)) {
                        let a: Vec<f32> = a.iter().map(|p| p.1).collect();
                        let b: Vec<f32> = b.iter().map(|p| p.1).collect();
                        report.value(pos, name, &a, &b);
                    }
                }
                _ => report.value(pos, name, theirs, ours),
            }
        }
        // A block completed in llama.cpp: Evelyn must have pooled its key.
        for rec in step
            .records
            .iter()
            .filter(|r| kind(&r.name) == "indexer_score")
        {
            let visible = rec.data.iter().filter(|s| s.is_finite()).count();
            let before = visible_before
                .insert(rec.name.clone(), visible)
                .unwrap_or(0);
            if visible > before {
                let pooled = rec.name.replace("indexer_score", "indexer_pool_k_new");
                if !traced.iter().any(|(n, _)| *n == pooled) {
                    report
                        .failures
                        .push(format!("step {pos} {pooled}: Evelyn pooled no key"));
                }
            }
        }
        if let Some(rec) = step.get("logits", 0) {
            report.value(pos, "logits", &rec.data, &logits);
        }
        if pos + 1 >= prompt {
            let theirs = match steps.get(pos + 1) {
                Some(next) => next.tokens[0],
                None => argmax(step.logits()),
            };
            report.greedy.push((argmax(&logits), theirs));
            let l = step.logits();
            let best = argmax(l) as usize;
            let second = l
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != best)
                .map(|(_, v)| *v)
                .fold(f32::NEG_INFINITY, f32::max);
            report.margins.push(l[best] - second);
        }
        report.seconds = t0.elapsed().as_secs_f64();
        progress(pos, &report);
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_step_with_float_and_integer_records() {
        let mut b = Vec::new();
        b.extend(b"Q4OR");
        b.extend(1u32.to_le_bytes());
        b.extend(b"STEP");
        b.extend(0u32.to_le_bytes());
        b.extend(1u32.to_le_bytes());
        b.extend(7u32.to_le_bytes());
        b.extend(2u32.to_le_bytes());
        for (name, int, vals) in [("x-0", 0u8, [1.5f32, -2.0]), ("top-0", 1, [3.0, 1.0])] {
            b.extend((name.len() as u16).to_le_bytes());
            b.extend(name.as_bytes());
            b.extend([int, 0, 0, 0]);
            for n in [2i64, 1, 1, 1] {
                b.extend(n.to_le_bytes());
            }
            for v in vals {
                if int == 1 {
                    b.extend((v as i32).to_le_bytes());
                } else {
                    b.extend(v.to_le_bytes());
                }
            }
        }
        let steps = parse(&b).unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].tokens, vec![7]);
        assert_eq!(steps[0].layer("x", 0, 0), Some(&[1.5f32, -2.0][..]));
        assert!(steps[0].get("top-0", 0).unwrap().is_int);
        assert_eq!(steps[0].layer("top", 0, 0), Some(&[3.0f32, 1.0][..]));
        assert!(parse(&b[..b.len() - 1]).is_err());
    }
}

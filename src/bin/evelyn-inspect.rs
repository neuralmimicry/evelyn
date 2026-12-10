//! `evelyn-inspect <model.gguf> [layer]`: architecture, FFN layout and
//! quantisation of a checkpoint (stage 2 importer front end), and whether
//! Evelyn can convert its knowledge and run it (see `evelyn::compat`).
//! For a split checkpoint pass the first shard.
use evelyn::compat::{Conversion, assess};
use evelyn::gguf::{Gguf, Value, type_name};

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let g = Gguf::open(&args[1])?;
    let arch = g.architecture().unwrap_or("?").to_string();
    println!(
        "GGUF v{}  arch={arch}  tensors={}",
        g.version,
        g.tensors.len()
    );
    for (k, v) in &g.metadata {
        if k.starts_with(&format!("{arch}.")) || k.starts_with("general.") && !k.contains("license")
        {
            let s = match v {
                Value::Array(a) => format!("[array {}]", a.len()),
                other => format!("{other:?}"),
            };
            println!("  {k} = {}", &s[..s.len().min(100)]);
        }
    }
    let layer = args.get(2).map(String::as_str).unwrap_or("0");
    let prefix = format!("blk.{layer}.");
    for t in g.tensors.values().filter(|t| t.name.starts_with(&prefix)) {
        println!(
            "  {:<40} {:<5} {:?}",
            t.name,
            type_name(t.ggml_type),
            t.dims
        );
    }
    let mut hist = std::collections::BTreeMap::new();
    for t in g.tensors.values() {
        *hist.entry(type_name(t.ggml_type)).or_insert(0usize) += 1;
    }
    println!("tensor types: {hist:?}");
    if g.shard_count() > 1 {
        println!("split checkpoint: {} shards", g.shard_count());
    }
    let c = assess(&g);
    match &c.conversion {
        Conversion::DenseLayers => println!(
            "conversion: dense gated FFN, one mesh per layer ({} layers)",
            c.dense_layers
        ),
        Conversion::ExpertBanks(m) => println!(
            "conversion: mixture of experts, one mesh per expert ({} MoE layers x {} experts of {} -> {} -> {}{}); \
             {:.2} GiB of f32 mesh weights per layer, {} hidden units active per token",
            c.moe_layers,
            m.experts,
            m.model,
            m.expert_hidden,
            m.model,
            m.shared_hidden
                .map_or(String::new(), |h| format!(", shared expert of {h}")),
            m.layer_weights() as f64 * 4.0 / (1u64 << 30) as f64,
            m.active_hidden()
        ),
        Conversion::None => println!("conversion: no convertible FFN found"),
    }
    if c.runtime_ready() {
        println!("runtime: supported by evelyn-serve");
    } else {
        println!("runtime: NOT supported by evelyn-serve yet; missing:");
        for gap in &c.runtime_gaps {
            println!("  - {gap}");
        }
    }
    Ok(())
}

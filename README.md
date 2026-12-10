# Evelyn

Evelyn is NeuralMimicry's transformer language system. Its feed-forward knowledge layers run as spiking neuron/synapse populations in the **AARNN** system neural network, which is dynamic and self-evolving, instead of as static weights. Gail serves Evelyn alongside its other LLMs and SNNs.

Evelyn is written entirely in Rust. The staged plan, with a verification gate for each stage, is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```
cargo test --release -- --nocapture                          # stage 0-2 unit and conversion gates
cargo run --release --bin evelyn-inspect -- model.gguf 0     # architecture, FFN layout, quantisation
cargo run --release --bin evelyn-verify-layer -- model.gguf 0 # stage 2 gate on a real layer
```

Current status: stages 0–4c pass. The Stage 5 OpenAI-compatible shadow
provider is implemented, with its hosted 200-chat, quality, and regression
gate pending. Stage 4c was verified on qwen3:8b across qc04/qc05; see the
stage table and measured latency/quality results in `docs/ARCHITECTURE.md`.

To score increasing numbers of AARNN-served layers across multiple hosts,
create a route manifest as shown in `docs/ARCHITECTURE.md`, then run:

```
cargo run --release --bin evelyn-scale -- model.gguf http://llama-server:8080 eval.txt 256 routes.json 1,2,4
```

The report includes per-layer latency, retries and fallbacks alongside the
perplexity and total runtime latency. It exits non-zero if any sweep changes
perplexity by 5% or more or uses a dense fallback, and reports the fastest
passing multi-host layer count from the measured sweep.

For Stage 5 shadow serving, `evelyn-serve` exposes the runtime at an
OpenAI-compatible `/v1` endpoint. See the architecture document for the route
manifest, tokenizer, API-key, and opt-in Gail profile requirements.

Qwen4-35B-A3B (`qwen4exp`, a mixture-of-experts model) can be inspected and
its knowledge converted: one mesh per expert. Pass the first file of a split
checkpoint and select an expert as `layer:expert` or `layer:shared`:

```
cargo run --release --bin evelyn-inspect -- Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf 0
cargo run --release --bin evelyn-export-mesh -- Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf 0:17 curves.json lif mesh-l0-e17
```

The stage Q4-2 gate fits the expert meshes of one layer on the proxy inputs
its router sends to each expert and checks them on held-out routed inputs:
the shared expert plus the 16 most-routed experts, `all` of them, or listed
experts (`e168,e1`):

```
cargo run --release --bin evelyn-verify-experts -- Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf 0 data/aarnn-transfer-curves.json lif 16
cargo run --release --bin evelyn-verify-experts -- Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf 0 data/aarnn-transfer-curves.json lif all 512 128 2.0 0 report.json
cargo run --release --bin evelyn-verify-experts -- Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf 0 data/aarnn-transfer-curves.json lif e168,e1
```

Since stage Q4-3 the runtime runs Qwen4 itself (mixture of experts,
hyper-connections, QSA sparse attention, the PLE n-gram table read from disk
and the fused gated-delta layers). `evelyn-oracle` replays a
llama.cpp b13141 dump (built with `tools/qwen4-oracle/`) and compares every
intermediate tensor and greedy token. `--mmap` maps the checkpoint instead of
reading it. `--forced` feeds llama.cpp's block inputs and layer outputs back
in, so each error is local to one piece, and `--ggml-numerics` rounds every
product's input the way ggml's CPU backend does:

```
cargo run --release --bin evelyn-oracle -- tests/fixtures/qwen4-tiny/qwen4-tiny.gguf tests/fixtures/qwen4-tiny/oracle.bin --tolerance 1e-4
cargo run --release --bin evelyn-oracle -- Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf real.bin --mmap
```

Stage Q4-4 serves the experts of chosen layers from AARNN expert banks while
the router stays in Evelyn. Tokenize text with the b13141 vocabulary
(`qwen4-oracle-dump --tokenize`, one document per line), capture the real FFN
inputs and routing of the layers, fit and export every expert and the shared
expert into a bank, serve it with aarnn_rust's
`aarnn-knowledge-serve --bank`, then score the perplexity change and, per
token, the error of each served layer's FFN output:

```
qwen4-oracle-dump -m Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -o calibration.ids --tokenize calibration.txt
cargo run --release --bin evelyn-capture-moe -- Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf calibration.ids capture-calib 0,1 64000
cargo run --release --bin evelyn-capture-moe -- Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf held-out.ids capture-held 0,1 16000
cargo run --release --bin evelyn-expert-regions -- Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf capture-calib capture-held data/aarnn-transfer-curves.json lif bank 0,1
aarnn-knowledge-serve --bank bank/bank.json 127.0.0.1:38440 12 3072
cargo run --release --bin evelyn-expert-ppl -- Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf eval.ids 459 0,1=127.0.0.1:38440 --report gate.json
cargo run --release --bin evelyn-expert-check -- Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf eval.ids 128 0,1=127.0.0.1:38440 --out check.tsv
```

`tools/qwen4-q4-4/build_corpus.py` builds the calibration and held-out texts
from public documentation. The staged plan is in the "Qwen4" section of
`docs/ARCHITECTURE.md`.

## Container

After CI passes on `main`, the build publishes the amd64/arm64 image as
`ghcr.io/neuralmimicry/evelyn:latest` and a commit-specific tag. The image
contains `evelyn-serve`; mount the GGUF and route manifest at runtime, and pass
the matching tokenizer API URL. Supply `EVELYN_API_KEY` from the deployment's
secret store.

```sh
podman run --rm --name evelyn-qwen35 \
  -p 8080:8080 \
  -e EVELYN_API_KEY \
  -v /srv/models/qwen3.5-9b.gguf:/models/qwen3.5-9b.gguf:ro \
  -v /srv/evelyn/routes.json:/config/routes.json:ro \
  ghcr.io/neuralmimicry/evelyn:latest \
  /models/qwen3.5-9b.gguf http://llama-server:8080 \
  /config/routes.json 0.0.0.0:8080
```

`/healthz` is the container health check. `/v1/models` and chat requests
require the bearer key. Deployments should pin the published digest and supply
model files, route configuration and secrets through their native volume and
secret managers.

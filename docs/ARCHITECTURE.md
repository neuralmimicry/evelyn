# Evelyn: architecture and staged delivery

Evelyn is a transformer language system. Its feed-forward ("perceptron")
layers, where a transformer stores most of its factual knowledge, are replaced
by spiking neuron/synapse populations in the AARNN system neural network.
Attention, embeddings and normalisation stay as tensor operations curated by
Evelyn. The knowledge path is AARNN's dynamic, self-evolving network, so Evelyn
keeps learning after import rather than staying a static set of weights.

Everything is Rust. Gail serves Evelyn as one more model (`evelyn/<variant>`)
alongside its LLMs and SNNs.

## Design principles (owner requirements, 2026-10-05)

1. **Distributed and low-latency.** Evelyn and AARNN use every available
   compute node.
   - Converted FFN populations are sharded across AARNN authoritative shards on
     the qc, sm, n1sdp and DeskPi nodes.
   - Layers are pipelined across nodes, and each layer's populations are split
     within it (tensor-parallel style). Hidden states travel over AARNN's AER
     transport.
   - Placement uses estate telemetry (Prometheus, capacity planner,
     estate_balancer). Latency is measured and budgeted at every stage.
2. **AARNN biology is authoritative.** The conversion targets AARNN's own
   biomimetic neuron and synapse models, and its automated
   computational-detail selection, which chooses the level of detail per region.
   - It never replaces them with simplified neurons.
   - The integrate-and-fire neurons in this crate are only a verification proxy
     for the maths.
   - The import emits a description of the neuron mesh (populations, synapses,
     dynamics targets) that AARNN instantiates at whatever detail level it
     selects. Verification then runs against AARNN's real dynamics.
3. **Model-agnostic conversion.** Any open-weights model's perceptron section
   must convert into the equivalent neuron mesh, with no per-model code:
   - architecture discovered from the checkpoint and its config: dense FFN;
     gated FFN (SwiGLU, GeGLU, ReGLU); mixture-of-experts expert banks and
     routers; any activation (ReLU, GELU, SiLU, tanh and others);
   - each activation mapped by fitting a neuron-response or population code to
     it, not by hard-coding;
   - weight formats: safetensors f16/bf16/f32, and GGUF quantisations
     (dequantised);
   - per-layer conversion error reported against the source model.

## Components

| Component | Role | Where |
|---|---|---|
| `evelyn::dense` | Reference ANN blocks: dense, ReLU MLP, SwiGLU MLP. The ground truth for verification. | this crate |
| `evelyn::snn` | ANN→SNN conversion: IF neurons, data-based threshold balancing, coincidence gating, signed E/I channels | this crate |
| importer | Reads open-weights checkpoints (safetensors/GGUF) and extracts per-layer FFN tensors | this crate (stage 2) |
| AARNN knowledge region | Hosts converted FFN populations as neuron/synapse entanglements; serves FFN queries and direct SNN stimuli | aarnn_rust (stage 3) |
| Evelyn runtime | Tokeniser, embeddings, attention, norms; calls AARNN for each FFN; OpenAI-compatible API | this crate (stage 4) |
| Gail provider | `evelyn/*` models routed by Gail, governed by Aria | gail (stage 5) |

AARNN must serve two kinds of request side by side:
- **Direct SNN stimuli:** the existing AER/peripheral-session path.
- **Evelyn FFN queries:** a batch of token hidden states in, the FFN output out.

Both run on the same populations, so learning from either one changes the knowledge.

## Conversion method

- **ReLU units → IF neurons:** reset by subtraction. The threshold is the
  99.9th-percentile calibration activation. Rate × threshold converges to ReLU,
  clipped at the threshold.
- **Readout:** the output layer is a non-spiking integrator (membrane readout),
  so signed outputs need no spike encoding.
- **Gated FFN** (`down(act(gate x) ⊙ up x)`, as in Llama/Qwen/Gemma):
  - gate and up neurons fire stochastically;
  - a coincidence-detecting unit's rate is the product of the two rates;
  - signed up-projections use excitatory and inhibitory channel pairs.

## Stages and verification gates

Each stage ships only when its gate passes. Results are recorded here.

| Stage | Deliverable | Gate | Status |
|---|---|---|---|
| 0 | Conversion core (ReLU MLP, coincidence-gated FFN), deterministic tests | ReLU MLP rel. error < 5 % at T=2048; gated < 10 % at T=4096; error falls with T | **PASS 2026-10-05**: 3.9 %, 5.0 % |
| 1 | Generic activation mapping: fit a neuron or population response to any activation (SiLU, GELU, tanh, …) rather than hard-coding, expressed in AARNN-native neuron terms | SwiGLU (true SiLU) rel. error < 5 % on random and real FFN blocks | **PASS 2026-10-05 (random blocks)**: true SwiGLU 1.40 %, GeGLU 1.37 % (stage-0 ReLU-fication gap 25 %); activation fits ReLU/SiLU/GELU/tanh/sigmoid/custom < 0.003 max error with 25–49 units. Real-model blocks are checked in stage 2. |
| 2 | Importer for one real FFN layer of a ~9 B open-weights model (candidate: Qwen 3.5 9B, already served by llama.cpp on qc02; also Gemma/Llama 8–9 B), dequantised to f32 | per-layer rel. error < 5 % on activations captured from real prompts | **PASS 2026-10-05 (proxy inputs)**: Qwen 3.5 9B (`qwen35`, Q4_K/Q6_K) layers 0/16/31: spiking 2.74 % / 2.00 % / 1.42 %, analog population 0.37 % / 0.35 % / 0.21 %. Inputs were real token embeddings RMS-normalised with each layer's own norm; captured mid-network activations follow in stage 4. |
| 3a | Fit population codes against AARNN's *measured* transfer curves (its own kernels, with membrane noise), with automatic population sizing per neuron model and detail depth | every activation < 0.01 max error on measured AARNN neurons | **PASS 2026-10-05**: LIF 0.007–0.009 (65–97 units); Izhikevich RS depth 0 and 2: 0.008 (129–385 units) |
| 3b | AARNN knowledge region: instantiate the emitted neuron mesh with AARNN's biomimetic models and automatic detail selection, sharded across nodes; FFN-query API next to AER stimuli; plasticity off by default | AARNN layer output matches stage 2 within 1 % extra error; direct SNN stimuli unaffected | **PASS 2026-10-05**: Qwen 3.5 9B layer 0 executed by AARNN (`aarnn-knowledge-run`, real LIF kernels, membrane noise, 40 shards): **1.84 %** vs exact layer (gate 3.74 %); spiking noise 0.78 %; analog mesh 1.57 %. 1.38 M neurons, 6.1 G neuron-steps, 7.5 s per token per layer on 40 qc02 cores. AARNN lib suite: see aarnn_rust#32 |
| 4a | Pure-Rust transformer runtime (GGUF, quantised in memory, parallel, KV cache, pluggable FFN) | greedy output identical to llama.cpp | **PASS 2026-10-05**: qwen3:8b, 24/24 tokens identical; PPL 2.874; 1.14 tok/s on qc02 |
| 4b | One real layer's FFN served live by AARNN (network service) inside the runtime, calibrated on real activations | ΔPPL < 5 %, no fallbacks | **PASS 2026-10-05**: qwen3:8b layer 18 on AARNN LIF: PPL 4.0337 → 4.0332 (−0.01 %), top-1 agreement 100 %, 0 fallbacks; 7.2 s/token (vs 0.9 dense) |
| 4c | Scale to many layers across estate nodes; minimize measured latency | ΔPPL < 5 % with N layers; latency trend; zero dense fallbacks | **PASS 2026-10-05**: qwen3:8b real-activation LIF layers 18–21 served across qc04/qc05. The lowest complete passing budget tested was 119 neuron steps / 11 warm-up steps: N=1/2/4 all pass; N=2 spans both hosts at +4.288 % ΔPPL, 100 % top-1, 1.313 s/token and zero retries/fallbacks on 32 README tokens. A 64-token confirmation passes at +3.755 % ΔPPL, 98.44 % top-1 and 1.311 s/token. Lower budgets 118, 117, 112, 100 and 62 fail the N=2 quality gate. Full evidence is in `swarmhpc/docs/evidence/evelyn-stage4c-20261005-*`. |
| 5 | Gail provider `evelyn/qwen3.5-9b-aarnn` (shadow first) | governed chats 200; quality spot-checks; no regression to other Gail routes | **IMPLEMENTATION IN PROGRESS 2026-10-06**: authenticated `evelyn-serve`, opt-in Gail profile, and Qwen3.5 hybrid attention/gated-delta runtime are merged to `main`. Dense greedy output matched llama.cpp for 32/32 generated tokens on the live 9B GGUF. Real-activation layer-0 and layer-1 mesh calibrations pass the analog 5% gate at 4x headroom (4.36% and 3.48% held-out error over 32 samples each); AARNN execution and the hosted 200-chat/quality/regression gate remain pending. |
| 6 | Continuous learning: AARNN plasticity on the knowledge region, with drift guards and rollback snapshots | no catastrophic-forgetting regressions on a fixed eval set; snapshots restorable | |

### Stage 4c sweep tool

`evelyn-scale` reads a versioned JSON route manifest mapping model layer indexes
to `host:port` AARNN knowledge-region endpoints, then evaluates increasing
layer counts against the same teacher-forced text. Its largest sweep must use
at least two distinct hosts. The report includes perplexity delta, top-1
agreement, whole-runtime seconds per token, and each remote layer's calls,
mean/max latency, retries and failures. It exits non-zero unless every sweep
stays within an absolute 5% perplexity delta with zero dense fallbacks. It
reports the measured latency trend at each layer count so placements can be
ranked by the lowest observed latency; there is no arbitrary ceiling.

Example manifest (replace the endpoints with the deployed AARNN service
addresses):

```json
{
  "schema_version": 1,
  "routes": {
    "12": "aarnn-qc02.example:38112",
    "18": "aarnn-qc03.example:38118",
    "24": "aarnn-sm01.example:38124",
    "30": "aarnn-n1sdp.example:38130"
  }
}
```

Run the requested increasing layer counts with:

```sh
cargo run --release --bin evelyn-scale -- model.gguf http://llama-server:8080 eval.txt 256 routes.json 1,2,4
```

The executable provides the sweep and evidence format; it does not provision
knowledge regions. **Stage 4c passed on 2026-10-05.** On qc04/qc05, the 119-step
N=1/2/4 sweep passed with zero fallbacks; the fastest multi-host point was
N=2 at 1.313 s/token. Its 64-token confirmation passed at 1.311 s/token.
Lower budgets were measured through 62 steps; 119/11 was the lowest complete
passing configuration among the tested counts. The dense baseline measured
0.595 s/token on 32 tokens and 0.642 s/token on 64 tokens, so the AARNN-backed multi-host path remains slower than dense; 119/11 is the fastest passing SNN configuration measured, and reducing that gap remains future performance work.

Mesh runtime is a second latency variable. `evelyn-layer-mesh` accepts an
optional final `steps` argument (default 4000) and sets warm-up to one tenth
of that count. Re-export the same routed layers at successively lower step
counts, then run the same text and layer-count sweep; retain the lowest
measured latency only while every perplexity and fallback gate still passes.
This makes the biological simulation budget evidence-driven rather than
assuming the stage-3b 4000-step setting is optimal for transformer quality.

```sh
cargo run --release --bin evelyn-layer-mesh -- model.gguf 18 curves.json lif mesh-layer18 http://llama-server:8080 eval.txt 256 2.0 1000
```

### Stage 5 shadow provider

`evelyn-serve` exposes the Rust runtime through Gail's existing OpenAI-compatible
provider adapter. It accepts text-only Qwen chat completions, tokenises and
detokenises through the matching llama.cpp tokenizer endpoint, and routes the
configured FFN layers to the AARNN endpoints in a version-1 route manifest.
The tokenizer parses Qwen special tokens, and the AARNN TCP connections remain
open between requests. The manifest must use at least two distinct hosts. The
service requires `EVELYN_API_KEY` with at least 32 bytes; health is available
at `/healthz`, while `/v1/models` and `/v1/chat/completions` require the bearer
key. If any AARNN layer falls back to dense weights, Evelyn rejects that
completion with HTTP 503 so Gail never receives a response that silently
bypassed AARNN. Greedy and temperature sampling are supported; text-only
JSON-object mode is validated before a response is returned.

The `qwen35` runtime handles its three gated-delta layers followed by one full
attention layer, using the GGUF's layer-indexed KV-head counts, post-attention
normalisation, interleaved 64-dimension MRoPE, query gates, causal depthwise
convolution, and per-session recurrent state. Full attention and SSM state are
kept separate per request. On qc02's Q4_K_M Qwen3.5 9B model, `evelyn-generate`
matched llama.cpp's greedy continuation exactly for 32 tokens (and for two
shorter 1- and 16-token checks). A fresh run of the AArch64 release binary on
qc02 matched 32/32 tokens at 1.37 tokens/s; its `/v1/models` endpoint returned
HTTP 200 for `qwen3.5:9b`. This is dense-runtime parity; it does not yet verify
an AARNN-routed mesh.

The first real-activation mesh trials used the measured LIF curve, 119 neuron
steps and 2x headroom. Held-out analog error was 8.76% (128 samples), 6.94%
(256) and 6.27% (512), above the 5% target. A 256-sample calibration with 4x
headroom reduced held-out error to **4.36%** (224 calibration and 32 held-out
samples; 129 gate units and 33 up units), passing the analog mesh gate. This
is a local analog check: the resulting mesh has not yet been executed by
AARNN, so it does not establish spiking quality or a routed chat result.

```sh
EVELYN_API_KEY="$EVELYN_API_KEY" cargo run --release --bin evelyn-serve -- \
  qwen3.5-9b.gguf http://llama-server:8080 docs/evidence/qwen35-routes.json 0.0.0.0:8080
```

Gail's standard `openai` adapter can address this as
`evelyn/qwen3.5-9b-aarnn`. In the SwarmHPC Ansible role, the profile is
optional and appears only when `EVELYN_AARNN_BASE_URL` is set. It has the
dedicated `evelyn_shadow` role and zero candidate weight, so normal `gail-auto`
selection and existing routes are unchanged; governed evaluation requests
select the explicit Evelyn model alias through Gail. The shared bearer secret
is supplied as `EVELYN_API_KEY` to both services.

**Stage 5 is not yet passed.** The full release suite passes (24 tests),
formatting passes, dense greedy parity is exact for 32 generated tokens, and
all binaries cross-build for AArch64 with the explicit GNU cross-linker.
Software tests cover
authentication, the Qwen text-chat template and system instructions, greedy
sampling, rejection of unsupported multimodal/tool input, and the two-host
route requirement. The Qwen 3.5 mesh still needs execution and validation by
AARNN; after its endpoints are staged and the opt-in Gail profile is enabled,
collect 200 governed shadow chats, quality spot-checks, and regression
evidence for existing Gail routes.

## Qwen4 (`qwen4exp`) path

Qwen4-35B-A3B (Apache-2.0, released 3 Dec 2026) was read from the header of
the ggml-org Q4_K_M GGUF (three split files) on 10 Dec 2026, and the Qwen 3.5
9B column from the header of the GGUF served on qc02. It is not a
larger Qwen 3.5. Every one of its 40 layers differs from the dense layers
Evelyn runs today:

| Part | Qwen 3.5 9B (`qwen35`, served today) | Qwen4-35B-A3B (`qwen4exp`) |
|---|---|---|
| Model width | 4096 | 2048 |
| Feed-forward | dense SwiGLU, 12,288 hidden | 256 routed SwiGLU experts of 512 hidden, top-8 per token, plus a sigmoid-gated shared expert of 512 |
| Mixing layers | 3 gated-delta : 1 full attention | 30 gated-delta (fused `attn_qkv_gate`, `ssm_beta_alpha`) : 10 full attention with a sparse-attention indexer (top-2048 keys) |
| Residual stream | one | 4 hyper-connection streams (`hc_*`, low rank 256) |
| Embeddings | token table | token table plus a per-layer n-gram embedding (PLE) table on layer 1: `per_layer_token_embd`, 160 M x 128 values in IQ4_NL (~10.5 GiB), read from disk per token |
| Layers, context | 32, 262,144 | 40, 1,048,576 (vocabulary 248,320) |
| Quantised types (Q4_K_M) | Q4_K, Q6_K, ... | Q4_K, Q8_0, BF16, F32, IQ4_NL |

### What works now

Conversion is model-agnostic, so the knowledge-region method carries over.
Each routed expert and the shared expert is an ordinary gated FFN and becomes
one mesh, built with the same population codes and the same gates as a dense
layer:

- `Gguf::open` reads split checkpoints from their first shard and
  dequantises IQ4_NL.
- `import::import_block` imports `N` (dense layer), `N:E` (routed expert E)
  or `N:shared`, slicing one expert out of the 3-D banks without reading the
  rest; `import::route` applies the layer's router (top-k by logit, softmax
  renormalised over the chosen experts).
- `evelyn-export-mesh <gguf> N:E ...` calibrates an expert mesh on the proxy
  inputs that the router sends to that expert, so each mesh is fitted on its
  own input range.
- `evelyn::hc` is the hyper-connection mixer and combine step of the llama.cpp
  b13141 graph. `import::ffn_input_proxy` uses each layer's own `hc_ffn`
  mixer to turn a token embedding into a proxy FFN input.
- `evelyn-verify-experts <gguf> N <curves> lif [16|all]` is the Q4-2 gate:
  it fits every chosen expert mesh on routed calibration inputs and scores it
  on held-out routed inputs (see "Q4-2 method and results").
- `evelyn-inspect` reports the conversion layout and any runtime gaps; run on
  the real Qwen4 header it reports 40 MoE layers of 256 experts, 3.01 GiB of
  f32 mesh weights per layer and 4,608 hidden units active per token.
- The runtime runs Qwen4 (stage Q4-3), text only, following the llama.cpp
  b13141 `qwen4exp` graph:
  1. **Mixture of experts.** Softmax router over all 256 experts, top 8 by
     probability, the chosen probabilities renormalised, SwiGLU experts read
     as row ranges of the quantised 3-D banks (no f32 copy), plus the shared
     expert scaled by `sigmoid(gate_inp_shexp . x)`. `FfnBackend::block`
     lets a backend serve single blocks (`N:E`, `N:shared`); the router
     always stays in Evelyn, and blocks the backend does not serve are
     computed from the weights and counted (`Session::blocks_from_weights`).
  2. **Hyper-connections.** Four residual streams; before each attention and
     FFN block the layer's mixer (per-stream RMS norm, rank-256 mix, sigmoid
     gates) forms the block input, and the output goes back into every
     stream with its own `2 sigmoid(inject)` weight. The output mixer is the
     final norm.
  3. **QSA sparse attention** on the 10 full-attention layers. Raw indexer
     keys are cached per token. Each completed block of 4 tokens is
     mean-pooled, RMS-normed and roped at its first position. A query scores
     each visible block as `sum over 4 heads of relu(q_h . k)/sqrt(128)`.
     The top 512 blocks (2,048 tokens) and the incomplete tail are kept, and
     gated attention runs over those tokens only.
  4. **PLE.** Per token, 16 n-gram hash rows (2- and 3-grams, 8 heads each,
     cut at the end-of-sequence token) are read from the 10.5 GiB IQ4_NL
     table with positioned reads, so the table is never loaded. Key, value,
     grouped norms, the signed-square-root sigmoid gate and the depthwise
     causal convolution (kernel 4, dilation 3) feed layer 1's streams.
  5. **Fused gated delta.** `attn_qkv_gate` and `ssm_beta_alpha` are split
     by rows at load; the output gate is a sigmoid.
- `LoadOptions { mmap: true }` maps the checkpoint instead of reading it, so
  a run that touches 8 experts per layer per token needs little resident
  memory.
- `evelyn-oracle <gguf> <dump>` replays a llama.cpp b13141 dump
  (`tools/qwen4-oracle/`) through the runtime and compares every
  intermediate tensor and each greedy token (see "Q4-3 method and results").
- Expert banks (stage Q4-4). aarnn_rust's `aarnn-knowledge-serve --bank`
  hosts all the expert regions of a layer in one process, and
  `remote::ExpertBankFfn` serves chosen layers from such banks, one exchange
  per layer per token, while the router stays in Evelyn.
  `evelyn-capture-moe` records the real FFN inputs and routing of chosen
  layers. `evelyn-expert-regions` fits and exports every expert and the
  shared expert on them. `evelyn-expert-ppl` scores the perplexity change
  with the banks serving those layers, and `evelyn-expert-check` reports
  each token's FFN output error per served layer (see "Q4-4 method and
  results").

Mixture-of-experts suits AARNN. For each token only 8 routed experts and the
shared expert receive input, which is 4,608 hidden units against 12,288 for a
dense Qwen 3.5 9B layer, so the per-token spiking load of a layer is about
0.38x. Storage grows instead: 257 meshes per layer hold 3.01 GiB of f32
weights, against 0.56 GiB for a dense Qwen 3.5 9B layer. Only the expert
populations selected for a token are driven, which is closer to the sparse,
input-selected activity of biological circuits than a dense layer is. The
neuron models and detail level are unchanged.

### What does not work yet

1. AARNN beyond layers 0 and 1. Q4-4 serves and gates those two layers; the
   other 38 compute their experts from the checkpoint weights. Each further
   layer needs its own capture, fit and bank (about 3 GiB of mesh weights)
   and adds one bank exchange per token, a median of 1.35-1.67 s at 1,000
   neuron steps on 12 cores.
2. Vision (the mmproj file), which Gail's text chats do not need.
3. Variants the published checkpoint does not use: fused gate/up expert
   banks (`ffn_gate_up_exps`) and PLE on more than one layer. The loader
   refuses them.
4. Speed. The runtime dequantises weight rows in f32 on every token. It is
   a reference and a host for AARNN regions, not a replacement for
   llama.cpp's kernels.

### Staged plan and gates

| Step | Deliverable | Gate |
|---|---|---|
| Q4-1 | Split GGUF, IQ4_NL, expert import, routed expert calibration, runtime refusal with reasons | Unit tests (synthetic split MoE checkpoint); real Qwen4 header inspected. **Done in this change.** |
| Q4-2 | Expert meshes for layers 0 and 1 on proxy inputs | Analog error < 5% on held-out routed inputs for the shared expert and the 16 most-routed experts of each layer, then for all 256. **Shared + top 16: PASS in both layers (worst 2.44 %). All 256: layer 0 PASS (257/257, worst 4.82 %); layer 1 256/257, one near-silent never-trained input (see "Q4-2 method and results"). Accepted by the owner on 10 Dec 2026; the Q4-4 real-activation gate is the binding test.** |
| Q4-3 | Runtime support for MoE routing, hyper-connections, QSA, PLE and fused gated delta | Dense greedy output identical to llama.cpp b13141 for 32 tokens (the same parity gate as Qwen 3.5). **PASS (10 Dec 2026): 32/32 identical on the real Q4_K_M. Every piece matches llama.cpp to f32 rounding on its own inputs, on a tiny model and on the real one (see "Q4-3 method and results").** |
| Q4-4 | Expert-bank knowledge regions: one `aarnn-knowledge-serve` process hosts many meshes keyed by expert (aarnn_rust change), while Evelyn keeps the router | Real-activation calibration, then ΔPPL < 5% with layers 0-1 on AARNN, zero dense fallbacks. **PASS (10 Dec 2026): all 514 regions fitted on real activations (held-out analog error 2.11 % and 2.16 % mean per layer, worst 3.56 %); ΔPPL +2.38 % over a 459-token chat (20.0096 → 20.4855), top-1 agreement 90.2 %, zero fallbacks, every served block from AARNN. Most of the change falls in the first 32 tokens, the template framing (see "Q4-4 method and results").** |
| Q4-5 | Gail provider `evelyn/qwen4-35b-a3b-aarnn`, shadow first | The Stage 5 gate: 200 governed chats, quality spot-checks, no regression |

### Q4-2 method and results

**Proxy inputs.** In the full model an FFN sees the residual after attention,
mixed by the layer's `hc_ffn` mixer. Q4-2 has no runtime yet, so it uses a
proxy: the token embedding, replicated over the four streams as
`hc::init` does, mixed by the layer's own `hc_ffn` mixer (per-stream RMS
norm, rank-256 mix, sigmoid gates). That is the input the layer would get if
attention and earlier layers added nothing. Real activations are the Q4-4
calibration step.

**Routing.** Every vocabulary token except the 243 rows that the GGUF marks
unused (`[PAD…]`, which never occur in text) is routed through the layer's
router (top 8 by logit): 248,077 tokens. Experts are ranked by how many
tokens they receive.

**Fit and check.** For each block, its routed tokens are shuffled and split
into 128 held-out and up to 512 calibration inputs, which never overlap. The
mesh is planned on the calibration inputs with the measured AARNN LIF curve
(`lif` in `data/aarnn-transfer-curves.json`, measured in Stage 3a) and
2x range headroom. Its analog (infinite-time) output is then compared with
the exact block on the held-out inputs. The score is the mean per-input
relative error. The shared expert sees every token, so it draws from the
whole vocabulary.

**Rarely routed experts.** Some experts are almost never chosen for a single
token embedding. They respond to features that context builds up. An expert
with fewer than 256 routed tokens (128 held-out + 128 calibration) gets its
inputs from its own routing region instead: 4-token context windows (the
mean of their embeddings, through the same `hc_ffn` proxy). A greedy search
on the expert's router margin finds a starting window, and a Metropolis walk
then swaps one token at a time. A window is kept only while the router still
chooses the expert. Eight walks give 512 calibration windows; two walks over
a disjoint token set give 128 held-out windows, so no held-out window shares a
token with a calibration window.

**Gate.** Every block's mean held-out analog error is below 5 %.

**Results** (10 Dec 2026; ggml-org Q4_K_M, revision a13293c9; run on qc03).
The reports, with every block's numbers, are in `docs/evidence/qwen4-q4-2/`.

| Layer | Shared + 16 most-routed experts | All 256 experts + shared |
|---|---|---|
| 0 | 17/17 pass; worst mean 2.44 % (shared) | **257/257 pass**: mean 1.88 %, median 1.77 %, 95th percentile 2.59 %, worst 4.82 % |
| 1 | 17/17 pass; worst mean 1.95 % (expert 134) | **256/257 pass**: mean 1.87 %, median 1.84 %, 95th percentile 2.08 %, worst 5.38 % (expert 196, fail) |

Every population code met its fitting tolerance (49-129 gate units, 33 up
units per hidden neuron). Single tokens reach 4 layer-0 experts fewer than
256 times (0-6 tokens) and 17 layer-1 experts (0-201 tokens). For all 21,
every routing-region walk started (10 of 10). They score 1.61-2.29 %.

**Gate status.** The first part of the gate (shared + 16 most-routed
experts) passes in both layers. The second part (all 256) passes in layer 0
and fails on one block of 257 in layer 1.

The failure is a near-silent input, not a poor fit. One of expert 196's
128 held-out inputs is token 185, the byte token for 0xFD. That byte never
occurs in UTF-8 text, so its embedding was never trained. The exact output
for it has an RMS of 9.1e-7, 1/100,000 of the expert's median (0.094). The
mesh's absolute error there is small, but relative to an almost-zero output
it is 485 %. That one input adds 3.8 points to the mean; without it, the
expert scores 1.61 %. Expert 139 has a similar input (token 74511,
full-width digits) and still passes at 3.19 %. Whether a block crosses 5 %
therefore depends on whether a never-trained token lands among its 128
held-out inputs. The first full run included the unused rows (kept in
`pre-unused/`). Three blocks failed then in the same way: layer-0 experts
168 (6.58 %) and 1 (5.09 %), and layer-1 expert 29 (8.98 %). Two of the
three worst inputs were `[PAD]` rows. Leaving those rows out reshuffled most
experts' held-out sets. Expert 168 then passed (2.66 %) because its
near-silent token (178519) dropped out of the held-out set, and expert 196
failed because token 185 came in. How such inputs are scored is for the
owner to decide. The options are to leave out the single-byte tokens that
cannot occur in UTF-8 text (0xC0, 0xC1, 0xF5-0xFF) by the same rule as the
unused rows, to floor the relative-error denominator at a fraction of the
block's median output, or to rely on the Q4-4 real-activation gate.

**Owner decision (10 Dec 2026).** The owner accepted the Q4-2 result as it
stands, taking the third option. The one failure in 514 blocks (layer-1
expert 196 at 5.38 %, caused by the never-trained byte token 0xFD) is
accepted. The scoring is unchanged: no inputs are excluded and the metric is
not modified. The Q4-4 gate on real activations is the binding test of the
expert meshes.

**Thin margins from output outliers.** Five layer-0 experts (201, 112, 87,
215, 125) score 3.7-4.8 %. Each has one held-out token whose output is 6-11x
the median and whose up current on one channel exceeds its calibrated
range. That input scores 39-50 %. Real activations may hold more such
outliers. The Q4-4 calibration should set each up channel's gain on all
routed inputs instead of a 512-input sample. The Qwen 3.5 real-activation
trial passed only with 4x headroom.

**Resources.** qc03 (AArch64, 46 cores, 64 GB). The three GGUF files
(30.6 GiB, SHA-256 verified) were copied from qc00 at 60 MB/s with O_DIRECT
reads and writes. They sit on a 44 GiB scratch logical volume at
`/var/lib/evelyn-qwen4` that is not in fstab and is removed after Q4-4. Each
run was capped at 3-5 GiB and 6-8 cores, at nice 10 and idle I/O. A guard
froze the runs whenever Gail's llama-server on qc03 was busy (141 freezes).
A full layer run took 18-24 min wall clock and 50-65 CPU-minutes, with a peak
RSS of 0.8-1.1 GiB. All Q4-2 runs, including an abandoned random-window
sampler and the diagnostic runs, used about 6 CPU-hours.

### Q4-3 method and results

**Oracle.** The reference is llama.cpp b13141, the first release that runs
`qwen4exp`. `tools/qwen4-oracle/dump.cpp` links its static libraries and
uses the graph callback to record, for every decode call, the tokens fed,
the named graph tensors and the logits. The prompt is decoded one token per
call, then greedy tokens (ties go to the lowest id). K/V and indexer caches
are F32 and flash attention is off, so each step is the same computation the
runtime does. The weights and caches are mapped, not repacked.

**Tiny model.** `tools/qwen4-oracle/build_tiny.py` builds a random 8-layer
model from the Hugging Face reference implementation (`transformers` 5.27,
`Qwen4MoeForCausalLM`, the published config scaled down). It has 6
gated-delta layers and 2 full-attention layers with the indexer (4 heads of
16; a budget of 12 tokens in blocks of 4, so blocks are chosen from the 16th
token on). Each layer has 8 experts, top 3, and a shared expert. There are 4
hyper-connection streams of rank 8, and PLE on layer 1 as in the real model.
The weights are redrawn at unit gain: at the reference initialiser's 0.02
spread every block is close to the identity and the logits are nearly flat,
so errors would go unseen. It is converted by b13141's
`convert_hf_to_gguf.py` (F32), and the vocabulary is cut to 256 tokens with
the end-of-sequence id moved to 255. The fixture is a 2.3 MB GGUF plus a
1.6 MB dump in `tests/fixtures/qwen4-tiny/`. `tools/qwen4-oracle/regen.sh`
rebuilds both; the GGUF rebuilds byte for byte.

**Pieces.** `tests/qwen4_oracle.rs` replays the dump (`oracle::replay`):
16 prompt tokens, one of them the end-of-sequence token so the PLE hash
cuts its window, then 31 generated tokens. Every tensor the runtime traces
is compared with llama.cpp's tensor of the same name, 5,568 tensors in all.
The largest relative (RMS-normalised) error per piece, F32 against F32:

| Piece | Tensors | Max relative error |
|---|---|---|
| PLE | `ple_embd`, `ple_gate`, `ple_gated_value`, `ple_conv_out` | 0, 6.1e-7, 6.1e-7, 2.1e-7 |
| Hyper-connections | `hc_mixed`, `hc_inject`, `l_last` (stream residual after each layer) | 2.0e-6, 4.9e-6, 2.1e-6 |
| Gated delta | `attn_output` (recurrent core), `linear_attn_out` | 1.1e-5, 9.0e-6 |
| QSA indexer | `indexer_k_raw`, `indexer_pool_k_new`, `indexer_q`, `indexer_score` | 2.8e-6, 1.0e-6, 2.0e-6, 3.4e-6 |
| Sparse attention | `attn_pregate`, `attn_output` | 2.5e-6, 1.1e-5 |
| Mixture of experts | `ffn_moe_logits`, `ffn_moe_probs`, `ffn_moe_weights_norm`, `ffn_moe_out`, `ffn_out` | 2.9e-6, 2.9e-6, 2.7e-6, 4.5e-6, 3.9e-6 |
| Head | `result_norm`, logits | 2.1e-6, 2.0e-6 |

Every expert set (8 layers x 47 steps) and every indexer block set is
identical. The test is tight: the smallest greedy logit margin in the run is
0.0017 and the smallest gap between the third and fourth expert
probabilities is 0.00024, so an error in any piece would flip a choice.

**Greedy.** Run on its own, the runtime generates the same 32 tokens as
llama.cpp. The aarch64 build on qc03 gives the same 32 tokens against a dump
made there with a native b13141 build (largest error 1.1e-5).

**Real model** (10 Dec 2026; ggml-org Q4_K_M, revision a13293c9; qc03,
AArch64). llama.cpp b13141 was built natively on qc03 (static libraries,
`GGML_NATIVE`, weights mapped and not repacked). The gate prompt is "Neurons
communicate through electrical and chemical signals. When a neuron fires, an
action potential travels along its axon and" (23 tokens), followed by 32
greedy tokens: 54 decode steps and 30,694 compared tensors. The reports are
in `docs/evidence/qwen4-q4-3/`.

- **Gate.** Running on its own in f32 with the model mapped, Evelyn generates
  the same 32 tokens as llama.cpp (F32 caches, one token per decode).
  **Q4-3: PASS.**
- **Each piece on llama.cpp's own inputs.** The replay used `--forced`
  (llama.cpp's `hc_mixed` block inputs, `l_last` layer outputs and
  `result_norm` replace Evelyn's) and `--ggml-numerics`. That option rounds
  every product's input the way ggml's CPU backend does: Q8_0 blocks for
  Q8_0 and IQ4_NL weights, Q8_K blocks for the Q4_K experts, BF16 for BF16
  weights. The PLE convolution is included, because llama.cpp runs it as a
  product with its BF16 kernel. With that, every piece agrees with llama.cpp
  to f32 rounding. All 2,160 expert choices (40 layers x 54 steps) and every
  indexer block choice are identical. The PLE rows, from the n-gram hash and
  IQ4_NL dequantisation, are bit-identical.

| Piece | Forced, f32 inputs: median | Forced, ggml numerics: median (largest) |
|---|---|---|
| PLE gate / gated value / conv | 5.1e-5 / 6.4e-4 / 9.7e-4 | 1.1e-6 / 1.1e-6 / 3.0e-6 (8.4e-5) |
| Hyper-connection mix / inject / layer output | 4.2e-3 / 7.7e-4 / 3.6e-3 | 3.4e-7 / 2.1e-7 / 2.7e-7 (3.2e-3) |
| Gated delta output | 9.6e-3 | 4.9e-7 (1.0e-3) |
| QSA indexer keys / queries / scores | 1.1e-3 / 9.3e-4 / 1.8e-4 | 1.1e-7 / 1.7e-7 / 1.2e-7 (5.8e-7) |
| Attention before gate / output | 3.5e-3 / 2.6e-3 | 4.4e-7 / 3.2e-7 (2.0e-3) |
| Router logits / probabilities | 1.2e-7 / 6.0e-7 | 1.2e-7 / 6.0e-7 (1.0e-6) |
| Experts / FFN output | 2.0e-2 / 1.8e-2 | 4.8e-7 / 4.4e-7 (6.6e-3) |
| Head norm / logits | 1.6e-4 / 7.4e-3 | 2.6e-7 / 2.9e-7 (6.2e-5) |

  With Evelyn's normal f32 inputs, the forced differences (left column) are
  the size of ggml's own input rounding, and still no expert choice
  differs. The few larger values with ggml numerics (99th percentile at most
  8.5e-4) follow quantised products. There a 1e-7 difference can move one
  element of a Q8 block across a rounding boundary, which changes it by a
  whole quantisation step.
- **Free run.** Fed only the tokens, the two computations drift apart at the
  rounding noise of quantised arithmetic, compounded over 40 layers.
  Evelyn's logits differ from llama.cpp's by 7.6 % (median relative error),
  and 551 of the 2,160 expert sets differ in at least one expert. llama.cpp
  differs from itself by as much. With its default settings (F16 caches,
  flash attention, batched prompt), its logits differ from its own F32 run by
  8 % (median over generated tokens 1-23), and its greedy output departs at
  token 24. Generated token 21 is close to a tie (llama.cpp's top-two margin
  is 0.078 logits). Evelyn with ggml numerics, free-running, departs there.

Four more prompts (logits only; one `evelyn-oracle` replay each) show the
same picture. Evelyn tracks llama.cpp's F32 run more closely than
llama.cpp's own default settings do:

| Prompt | Evelyn = llama.cpp F32 | llama.cpp defaults = llama.cpp F32 |
|---|---|---|
| Gate prompt (above) | 32/32 | 23/32 |
| "The capital of France is Paris. ... The capital of Italy is" | 32/32 | 32/32 |
| A Python `fibonacci` stub | 32/32 | 30/32 |
| A chat-template question about spiking neural networks | 32/32 | 32/32 |
| "In 1905, Albert Einstein published four papers ..." | 21/32 | 6/32 |

On the last prompt, generated token 22 is a three-way near tie in
llama.cpp's own logits (17.82, 17.76 and 17.36). Evelyn picks the third.
llama.cpp's defaults depart at token 7, where its margin is 0.064.

**Speed and resources.** The llama.cpp build took 4 min 19 s on 12 cores.
Each dump took 35-90 s. Evelyn's replays ran with the model mapped, capped
at 6 GiB and 12 cores, at about 1 s per token (54 steps in 57-100 s). All
runs were at nice 10 with idle I/O, and the guard froze them whenever Gail's
llama-server was busy.

### Q4-4 method and results

**Expert banks (aarnn_rust #121).** `aarnn-knowledge-serve --bank
bank.json <addr> [shards] [budget-mib] [--preload]` hosts every region of one
or more layers in one process, keyed `N:E` (routed expert) and `N:shared`.
Regions load from their mesh directories on first use and are evicted, least
recently used first, beyond a memory budget. One request names the blocks a
token needs and carries the layer's FFN input once. The hidden neurons of all
requested regions are pooled and split across the worker shards, so a
token's nine blocks run as one population step. Each region draws its
membrane noise from its own stream, seeded from its key. The regions keep
the full single-region model: LIF neurons with membrane noise on the
measured `lif` transfer curve, 1,000 steps after 100 warm-up steps. The
single-region mode is unchanged.

**Runtime.** `FfnBackend::blocks` hands a backend all the blocks of one
layer for one token. `remote::ExpertBankFfn` sends one exchange per served
layer per token. The router, the routing weights and the shared-expert gate
stay in Evelyn. If a bank fails or returns a wrong-width or non-finite
block, the layer is computed from the weights and the blocks are counted as
dense fallbacks. `Session::step_prefix` runs only the first layers, for
capture and diagnostics.

**Corpus.** `tools/qwen4-q4-4/build_corpus.py` builds the text from public
documentation on the build machine: the README of every crate in the local
Cargo registry (latest version of each), the Python 3.12 standard-library
modules, and the licence texts in `/usr/share/common-licenses`. Documents
shorter than 800 characters are dropped and long ones are cut at 12,000.
They are shuffled with a fixed seed, every eighth is held out, and 30 % are
wrapped as a chat: a user question, then the document as the answer. The
capture used a corpus whose chats were bare ChatML turns, without Qwen4's
system line and empty `<think></think>` block; the real template was checked
only afterwards. The builder now writes the real template by default, and
`--plain-chatml` reproduces the captured corpus byte for byte. The text is
tokenized by llama.cpp b13141's vocabulary (`qwen4-oracle-dump --tokenize`,
vocabulary only, no BOS, special tokens parsed).

**Capture.** `evelyn-capture-moe` runs layers 0 and 1 of the real model
(`step_prefix`, model mapped) and records each token's FFN input (the
`hc_ffn` mixer's output) and the eight experts the router chose. Each
document starts a new session, in windows of 1,024 tokens. The calibration
capture holds 64,000 tokens from 653 documents (4,825 s, 75 ms per token);
the held-out capture holds 16,000 tokens from 93 other documents (1,232 s).

**Fit.** `evelyn-expert-regions` fits each layer's 257 regions on real
activations. Each routed expert is planned on every calibration input the
router sent to it, and the shared expert on all 64,000, so the gate ranges
and up gains cover every routed input, as Q4-2 proposed (2x headroom, the
measured `lif` curve). An expert routed fewer than 256 times is topped up
with the real inputs nearest to choosing it, ranked by router margin (its
logit minus the eighth-highest logit). Each region is then scored by its
analog error on the inputs routed to it in the held-out capture.

| | Layer 0 | Layer 1 |
|---|---|---|
| Held-out analog error: mean / median / 95th percentile | 2.11 % / 2.06 % / 3.00 % | 2.16 % / 2.13 % / 2.67 % |
| Worst region | 3.56 % (expert 15) | 3.19 % (expert 191) |
| Shared expert | 0.57 % (97 gate units) | 2.04 % (129 gate units) |
| Routed calibration inputs per expert: min / median / max | 0 / 1,911 / 7,442 | 1 / 1,396.5 / 17,347 |
| Experts topped up with near-routed inputs | 25 | 30 |
| Experts with no held-out input | 2 (54, 213) | 2 (2, 244) |
| Population codes outside their fitting tolerance | 0 | 0 |
| Fit time (qc03) | 580 s | 679 s |

Every region passes Q4-2's 5 % bound on real held-out activations,
including layer-1 expert 196 (Q4-2's one failure), now at 2.26 %. Single
outlier inputs remain, mostly in layer 0. There, 76 experts have a held-out
input that scores over 10 %, and 9 have one over 40 % (worst: expert 135 at
56.9 %). In layer 1, three experts have one over 10 % (worst 15.6 %). In
every case one or two up channels exceed their calibrated range times the
headroom, the effect Q4-2 predicted. The per-region reports are in
`docs/evidence/qwen4-q4-4/regions-report.json`.

**Eval text.** `docs/evidence/qwen4-q4-4/eval.txt` is one chat in Qwen4's
real template with reasoning off. The system line comes first, the user then
asks "What are Evelyn's design principles?", and the answer is this
document's "Design principles" section. It is 459 tokens long and is in
neither corpus. Its first 32 tokens are template framing, which the model
predicts poorly on its own: for example, `system` after `<|im_start|>` has an
NLL of 12.4, and llama.cpp b13141 gives the same values.

**Gate run.** `evelyn-expert-ppl` steps two sessions in lockstep over the
eval text. One computes every block from the weights. In the other, layers 0
and 1 are served by one bank on the same host (`aarnn-knowledge-serve
--bank`, 12 shards, a 3 GiB region budget), one exchange per layer per
token. Results (10 Dec 2026, qc03; `docs/evidence/qwen4-q4-4/gate-report.json`,
`gate.log` and `gate-bank.log`):

| | From the weights | Layers 0-1 on AARNN |
|---|---|---|
| Perplexity over 459 tokens | 20.0096 | 20.4855 (**+2.38 %**) |
| Top-1 agreement | | 90.2 % (the top token differs at 45 positions) |
| Dense fallbacks, failed exchanges, served blocks taken from the weights | | 0, 0, 0 |
| Seconds per token | 1.65 | 6.71 |

**Gate: PASS.** The perplexity change is under 5 %, there are no dense
fallbacks, and every block of layers 0 and 1 came from AARNN: 8,262 block
evaluations in 918 exchanges, on the full neuron model (LIF neurons with
membrane noise, 1,000 steps).

**Where the change comes from.** The AARNN session's total NLL is
10.8 nats higher over the 458 scored tokens. Of that, 9.3 nats fall in the
first 32 tokens, the template framing. Over the remaining 426 tokens of
prose, perplexity changes by +0.36 %. Token by token, the change goes both
ways: the largest is +3.3 nats and the most negative −1.1, and the
increases add to 47.4 nats against 36.6 nats of decreases. Because the
framing comes first, the running change was above 5 % early in the text:
+33.5 % after 32 tokens and +5.44 % after 128. It stayed between 4.0 % and
5.1 % from 136 to 320 tokens (5.06 % at 240), between 3.6 % and 3.9 % up to
416 tokens, and ended at 2.38 %. A shorter eval of the same chat would have
failed the gate.

**Per-layer error.** `evelyn-expert-check` ran the first 128 tokens of the
eval through layers 0 and 1 only, again in lockstep with and without the
bank, and compared each served layer's FFN output and residual streams
(`docs/evidence/qwen4-q4-4/check-layers.tsv` and `check-layers.log`).
Layer 0 sees the same input in both sessions, so its error is the regions'
own error under spiking. Layer 1's input already carries layer 0's error.

| | Layer 0 | Layer 1 |
|---|---|---|
| FFN output error: mean / median / 95th percentile | 1.61 % / 1.50 % / 1.88 % | 3.85 % / 2.91 % / 10.26 % |
| Same experts chosen as from the weights | 128 of 128 tokens | 105 of 128 tokens: mean 2.88 %, worst 4.50 % |
| At least one expert chosen differently | none | 23 tokens: mean 8.30 %, worst 29.25 % |
| Worst token | 7.84 % (position 5) | 29.25 % (position 50, different experts) |
| Residual stream error after the layer: mean / worst | 1.16 % / 5.04 % | 1.21 % / 4.89 % |

The served FFN output of layer 0 is closer to the exact output than the
per-region analog error (2.11 %) suggests, probably because the nine blocks'
errors partly cancel in the weighted sum. Two layer-0 tokens exceed 5 %
(7.84 % and 5.83 %). They are probably the outlier case above, but the check
does not record clipping. Every layer-1 error above 4.5 % comes with a
routing flip. Layer 0's small error moves the input across a routing
boundary, the router swaps an expert, and the output then differs by that
expert's share. Where the router agrees, layer 1 stays within 4.5 %.

**Bank latency.** Each request named 9 regions, with 200,704-286,720
neurons (mean 238,246 in layer 0 and 233,142 in layer 1). The median
request took 1.35 s in layer 0 and 1.67 s in layer 1, on 12 cores. The means,
2.36 s and 2.76 s, include region loads and guard freezes. The 3 GiB budget
holds about half of the two layers' regions, so regions were re-read from
disk as tokens needed them: 556 loads in layer 0 and 472 in layer 1, fewer
as the run went on. The guard froze both runs about 145 times while Gail's
llama-server was busy.

**Resources.** Everything ran on qc03 at nice 10 with idle I/O, under the
guard. The guard never had to stop a run for low host memory (below 8 GiB
available). The captures and the fit were capped at 6 GiB and 12 cores. The
bank was capped at 5 GiB and 12 cores, and the scoring run at 6 GiB and
8 cores, most of it mapped checkpoint pages. The bank directory (514
regions) is 6.1 GiB on disk, about 3 GiB per layer. The calibration and
held-out captures are 1.0 GiB and 0.25 GiB.

### Hosting

- **Evelyn runtime host.** The runtime keeps quantised weights in memory and
  reads the PLE table from disk. At Q4_K_M that is about 20 GiB resident, plus
  KV cache, so it needs a 64 GB host (qc00, qc02, qc03) or qc01. The model
  must be on SSD or NVMe because the PLE table is read on every token. qc04
  and qc05 (32 GB) cannot host it.
- **Knowledge-region hosts.** One Qwen4 layer is 3.01 GiB of mesh weights
  plus neuron state, so a 32 GB host holds a few layers alongside its other
  services. Place layers by measured free memory, not by host name. In the
  Q4-4 gate one bank served layers 0 and 1 within a 5 GiB cap and a 3 GiB
  region budget, which holds about half of their regions. The others were
  re-read from disk when tokens needed them, so the bank directory belongs
  on SSD, and a budget that holds the whole layer avoids the reloads.
- **Tokenizer.** The tokenizer endpoint must be a llama.cpp server that
  loads `qwen4exp` (b13141 or later; tokenizer `pre = qwen4`).

The SwarmHPC role `continuum_tenant_evelyn_stage5` selects the base model
from a catalogue, with the Qwen 3.5 9B entry as the default. Q4-3 has
passed, so the Qwen4 entry (`qwen4_35b_a3b`) can be enabled once an Evelyn
image built from this change is pinned in the role. It has not been
enabled, and Q4-4 does not change it: serving Qwen4 through Gail with AARNN
regions is stage Q4-5.

## Stage 1 method

Each activation is a *heterogeneous-threshold population*:
`f(z) ~= c + sum a_k relu(z - b_k) + sum d_k relu(b_k - z)`.
- **Units:** each unit is a rate-coded neuron with threshold `b_k`. Its
  signed weight is an excitatory or inhibitory synapse. `c` is a tonic unit.
- **Placement:** thresholds are curvature-adaptive, equidistributed in
  `sqrt(|f''|)` with `f''` estimated numerically, so any activation works.
- **Fit:** weights come from a ridge least-squares fit, then sparse pruning.
- **Gated FFNs:** `act(gate) * up` distributes over the population sum, so
  every unit gets its own coincidence detector with the up neuron. The true
  SiLU/GELU gate converts directly, with no ReLU-fication or fine-tuning.
- **Biology:** the result is the population and threshold-diversity code that
  real neural populations use. AARNN instantiates these units with its own
  neuron models (principle 2).

## Stage 2 method and findings

- **Importer** (`gguf.rs`, `import.rs`): a pure-Rust GGUF v2/v3 reader. It
  reads only the tensors it needs and dequantises F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K.
  The FFN layout comes from tensor names, so there is no per-model code.
  Activation comes from metadata, or failing that the family default.
- **Saturation dominates real layers, not fitting.** With ranges set from 64
  samples at the 99.9th percentile:
  - the fit alone was 0.3–0.7 %;
  - gate and up-neuron clipping took the error to 11 %, because LLM
    activations are heavy-tailed.

  Calibrating 512 samples at the maximum with 2× headroom (gain control)
  gives 0.37 % analog error.
- **Dithered spike timing.** Low-discrepancy, regular-spiking streams with
  rationally independent phase increments reduce coincidence sampling error
  roughly as 1/T, against 1/sqrt(T) for random spikes. At T=1024 that is
  6.0 % against 25.4 %, so the same accuracy needs far fewer timesteps and
  latency stays low.
- **Performance:** calibration and verification run on every core with
  scoped threads. Conversion of one layer takes 2.5 s on qc02, down from 61 s
  single-threaded.
- **Reproduce:** `cargo run --release --bin evelyn-verify-layer -- <model.gguf> <layer>`
  (the defaults are the recommended settings). It exits non-zero on a gate
  failure.
- **Cost signal for stage 3:** about 33–39 M spikes per token per layer at
  T=4096. Sharding across nodes and lowering T, with tighter ranges and
  AARNN's detail selection, are the latency levers.

## Stage 3a method and findings

- **AARNN measures, Evelyn fits** (modular; nothing is duplicated). aarnn_rust's
  `knowledge` module drives its own LIF and Izhikevich/AARNN kernels and
  exports transfer curves (`aarnn-knowledge-curves`). Evelyn fits against
  them as data, with no code dependency on AARNN.
- **Discrete-time staircase.** A constant drive gives an integer firing
  period, so a noiseless AARNN neuron's f-I curve is a staircase (1/6, 1/7,
  ...), with a narrow dynamic range: LIF rheobase 0.049, saturation 0.19.
  Biological membrane noise (20 % of the rheobase-to-saturation span) grades
  it into a smooth response. Knowledge regions must run with the same noise.
- **Saturating units need even spacing.** Shifted copies of one saturating
  response sum to a near-exact line, so thresholds are uniform here, unlike
  the curvature-adaptive placement used for ideal rectifiers. The fit uses a
  15 % margin beyond the range (no edge error), a floor on response width, a
  dense grid and light ridge regularisation.
- **Size cost.** Richer AARNN dynamics (Izhikevich) need about 4x the
  neurons of LIF for the same accuracy. In 3b, AARNN's detail selection
  should therefore choose the model per region, balancing fidelity against
  latency.

## Stage 3b method and findings

- **Mesh description** (`mesh.rs` → `aarnn_rust::knowledge_region::FfnMesh`):
  - input and readout synapse matrices as raw f32 files;
  - gate and up population codes;
  - per-channel up synaptic scales;
  - the exact AARNN neuron spec, membrane noise, steps and warm-up.
- **Execution in AARNN:**
  1. dendritic summation;
  2. each active unit is a real AARNN neuron simulated with noise;
  3. its rate is decoded through its output synapse;
  4. active dendritic multiplication of gate and up;
  5. synaptic readout.

  Hidden channels are sharded in parallel, and noise streams are seeded per
  neuron, so runs are reproducible in any shard layout.
- **Per-channel synaptic scaling was essential.** A single up range shared
  across channels gave 24 % analog error, because small channels were
  swamped. Normalising each channel by its own calibrated range, so that one
  identity code serves every channel, brought it to 1.57 %. Gate tolerances
  must be absolute: most gate currents sit near zero.
- **Latency is now the binding constraint:** 7.5 s per token per layer on
  one 46-core node. Levers for stage 4:
  - shard each layer across nodes (32 layers across the estate's qc, sm and
    n1sdp nodes);
  - fewer steps per token, using the dithered timing of stage 2 and shorter
    warm-up;
  - skip silent units (already done);
  - cheaper neuron models for knowledge regions, chosen by detail selection;
  - GPU kernels.

## Known risks

- **Throughput:** a 9 B model's FFNs hold about 6 B weights. Spiking simulation
  needs T timesteps per token, so cost per token is far above llama.cpp. The
  plan converts layers progressively and measures latency at every step.
  Hybrid operation is the default: unconverted layers stay tensor-based.
- **Quantisation:** GGUF weights must be dequantised. Conversion error compounds
  with quantisation error, so it is measured against f32 references.
- **Memory:** about 6 B synapses at f32 is roughly 24 GB per copy. The estate's
  largest nodes have 64–96 GB, so the AARNN region must be sharded across nodes;
  aarnn_rust has authoritative shards.
- **Learning safety:** plasticity is off until stage 6, and then gated by evals
  and snapshots. This is in line with the estate guard rails (Aria governance,
  verify-or-rollback).

## Attachment to an existing SNN

Evelyn exports `input_placement_policy: "sensory_near_existing_outputs"` in
`mesh.json`. An explicit AARNN attachment must place every converted sensory
input within a caller-calibrated millimetre contact distance of an existing
output neuron. Preserve the existing network, imported identities, fitted
weights and internal geometry; refuse an unplaceable import rather than warp it.
Proximity provides an opportunity for later binding/growth, not evidence that
growth or learning has occurred.

AARNN owns geometry validation and the authorised atomic topology transaction.
Standalone mesh evaluation does not attach to a live brain. The portable
placement proposal requires selected target geometry, generation, capacity and
ownership admission; live attachment, state rollback and biological acceptance
remain separate qualification gates. Older mesh JSON receives the same default
policy in AARNN when attachment is requested.

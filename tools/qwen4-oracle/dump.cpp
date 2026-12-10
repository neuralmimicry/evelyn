// qwen4-oracle-dump: run llama.cpp b13141 on a token sequence and record what Evelyn's
// Qwen4 runtime is checked against: the named graph tensors of every decode step, the
// logits and the greedy continuation.
//
// The prompt is decoded one token per llama_decode call (or as one batch with
// --batch-prompt), then N greedy tokens follow, each decoded alone. A step is one
// llama_decode call. Ties in the greedy argmax go to the lowest token id.
//
// Output file (little endian):
//   "Q4OR" u32 version=1
//   per step: "STEP" u32 step, u32 n_tokens, i32 tokens[n_tokens], u32 n_records, records
//   record:   u16 name_len, name, u8 dtype (0 f32, 1 i32), u8 pad, u16 pad, i64 ne[4], data
// The step's last-token logits are stored as a record named "logits".
//
// With --tokenize FILE it only tokenizes: FILE holds documents separated by the ASCII
// record separator (0x1E); each is tokenized without BOS, with special tokens parsed (chat
// templates), and written to the output as one line of space-separated ids. Only the
// vocabulary is loaded.
//
// Build: see build_dump.sh (links the static b13141 libraries).

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Record {
    std::string name;
    uint8_t dtype;
    int64_t ne[4];
    std::vector<uint8_t> data;
};

struct Dumper {
    bool all = true;
    std::set<std::string> names;  // base names, without the "-<layer>" suffix
    std::vector<Record> records;
    std::vector<uint8_t> scratch;

    bool wanted(const char *name) const {
        if (all) {
            return true;
        }
        std::string n(name);
        if (names.count(n)) {
            return true;
        }
        // "<base>-<layer>" only: views such as "hc_mixed-0 (reshaped)" are left out
        const size_t dash = n.rfind('-');
        if (dash == std::string::npos || dash + 1 == n.size()) {
            return false;
        }
        for (size_t i = dash + 1; i < n.size(); ++i) {
            if (n[i] < '0' || n[i] > '9') {
                return false;
            }
        }
        return names.count(n.substr(0, dash)) > 0;
    }
};

float to_f32(const uint8_t *p, ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: {
            float v;
            std::memcpy(&v, p, 4);
            return v;
        }
        case GGML_TYPE_F16: {
            ggml_fp16_t v;
            std::memcpy(&v, p, 2);
            return ggml_fp16_to_fp32(v);
        }
        case GGML_TYPE_BF16: {
            ggml_bf16_t v;
            std::memcpy(&v, p, 2);
            return ggml_bf16_to_fp32(v);
        }
        default:
            return NAN;
    }
}

bool eval_cb(ggml_tensor *t, bool ask, void *user_data) {
    auto *d = static_cast<Dumper *>(user_data);
    const bool supported = t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16 ||
                           t->type == GGML_TYPE_I32;
    if (ask) {
        return supported && t->name[0] != '\0' && d->wanted(t->name);
    }
    if (!supported || t->name[0] == '\0' || !d->wanted(t->name)) {
        return true;
    }
    const size_t n_bytes = ggml_nbytes(t);
    const uint8_t *src = nullptr;
    if (ggml_backend_buffer_is_host(t->buffer)) {
        src = static_cast<const uint8_t *>(t->data);
    } else {
        d->scratch.resize(n_bytes);
        ggml_backend_tensor_get(t, d->scratch.data(), 0, n_bytes);
        src = d->scratch.data();
    }
    Record r;
    r.name = t->name;
    r.dtype = t->type == GGML_TYPE_I32 ? 1 : 0;
    for (int i = 0; i < 4; ++i) {
        r.ne[i] = t->ne[i];
    }
    r.data.resize(ggml_nelements(t) * 4);
    uint8_t *out = r.data.data();
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    const uint8_t *p = src + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0];
                    if (r.dtype == 1) {
                        std::memcpy(out, p, 4);
                    } else {
                        const float v = to_f32(p, t->type);
                        std::memcpy(out, &v, 4);
                    }
                    out += 4;
                }
            }
        }
    }
    d->records.push_back(std::move(r));
    return true;
}

void put_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }

void write_step(FILE *f, uint32_t step, const std::vector<llama_token> &tokens, const std::vector<Record> &records) {
    fwrite("STEP", 1, 4, f);
    put_u32(f, step);
    put_u32(f, (uint32_t) tokens.size());
    fwrite(tokens.data(), 4, tokens.size(), f);
    put_u32(f, (uint32_t) records.size());
    for (const auto &r : records) {
        const uint16_t len = (uint16_t) r.name.size();
        fwrite(&len, 2, 1, f);
        fwrite(r.name.data(), 1, len, f);
        const uint8_t head[4] = {r.dtype, 0, 0, 0};
        fwrite(head, 1, 4, f);
        fwrite(r.ne, 8, 4, f);
        fwrite(r.data.data(), 1, r.data.size(), f);
    }
}

std::vector<llama_token> parse_ids(const std::string &s) {
    std::vector<llama_token> ids;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            ids.push_back((llama_token) std::stol(item));
        }
    }
    return ids;
}

// Tokenize the 0x1E-separated documents of `in` into one line of ids per document.
int tokenize_documents(const std::string &model_path, const std::string &in, const std::string &out) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model *model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    std::ifstream src(in, std::ios::binary);
    if (!src) {
        fprintf(stderr, "cannot read %s\n", in.c_str());
        return 1;
    }
    const std::string all((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
    FILE *f = fopen(out.c_str(), "w");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", out.c_str());
        return 1;
    }
    size_t docs = 0, total = 0, start = 0;
    while (start <= all.size()) {
        size_t end = all.find('\x1e', start);
        if (end == std::string::npos) {
            end = all.size();
        }
        const std::string doc = all.substr(start, end - start);
        start = end + 1;
        if (doc.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        std::vector<llama_token> toks(doc.size() + 16);
        const int n = llama_tokenize(vocab, doc.c_str(), (int32_t) doc.size(), toks.data(), (int32_t) toks.size(),
                                     false, true);
        if (n < 0) {
            fprintf(stderr, "tokenize failed on document %zu\n", docs);
            return 1;
        }
        for (int i = 0; i < n; ++i) {
            fprintf(f, i ? " %d" : "%d", toks[i]);
        }
        fputc('\n', f);
        ++docs;
        total += (size_t) n;
    }
    fclose(f);
    fprintf(stderr, "%zu documents, %zu tokens\n", docs, total);
    llama_model_free(model);
    return 0;
}

void usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s -m model.gguf -o out.bin (-p ids | -t text) [-n 32] [--threads 4]\n"
            "          [--names a,b,c | --no-tensors] [--f16-kv] [--fa] [--batch-prompt] [--repack] [--ctx 512]\n"
            "       %s -m model.gguf -o ids.txt --tokenize documents.txt\n",
            argv0, argv0);
    exit(2);
}

}  // namespace

int main(int argc, char **argv) {
    std::string model_path, out_path, ids, text, names, tokenize_path;
    int n_predict = 32, threads = 4, n_ctx = 512;
    bool f16_kv = false, fa = false, batch_prompt = false, no_tensors = false, repack = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage(argv[0]);
            }
            return argv[++i];
        };
        if (a == "-m") model_path = next();
        else if (a == "-o") out_path = next();
        else if (a == "-p") ids = next();
        else if (a == "-t") text = next();
        else if (a == "-n") n_predict = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--ctx") n_ctx = std::stoi(next());
        else if (a == "--names") names = next();
        else if (a == "--no-tensors") no_tensors = true;
        else if (a == "--f16-kv") f16_kv = true;
        else if (a == "--fa") fa = true;
        else if (a == "--batch-prompt") batch_prompt = true;
        else if (a == "--repack") repack = true;
        else if (a == "--tokenize") tokenize_path = next();
        else usage(argv[0]);
    }
    if (!tokenize_path.empty()) {
        if (model_path.empty() || out_path.empty()) {
            usage(argv[0]);
        }
        return tokenize_documents(model_path, tokenize_path, out_path);
    }
    if (model_path.empty() || out_path.empty() || (ids.empty() == text.empty())) {
        usage(argv[0]);
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    // repacked weights live in anonymous memory; keep the mmap the only copy
    mp.use_extra_bufts = repack;
    llama_model *model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> prompt;
    if (!ids.empty()) {
        prompt = parse_ids(ids);
    } else {
        prompt.resize(text.size() + 16);
        const int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), prompt.data(), (int32_t) prompt.size(),
                                     false, true);
        if (n < 0) {
            fprintf(stderr, "tokenize failed\n");
            return 1;
        }
        prompt.resize(n);
    }

    Dumper dumper;
    if (!names.empty()) {
        dumper.all = false;
        std::stringstream ss(names);
        std::string item;
        while (std::getline(ss, item, ',')) {
            dumper.names.insert(item);
        }
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = std::max<int>(n_ctx, (int) prompt.size());
    cp.n_ubatch = cp.n_batch;
    cp.n_seq_max = 1;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.type_k = f16_kv ? GGML_TYPE_F16 : GGML_TYPE_F32;
    cp.type_v = f16_kv ? GGML_TYPE_F16 : GGML_TYPE_F32;
    cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.no_perf = true;
    if (!no_tensors) {
        cp.cb_eval = eval_cb;
        cp.cb_eval_user_data = &dumper;
    }
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create the context\n");
        return 1;
    }

    FILE *f = fopen(out_path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", out_path.c_str());
        return 1;
    }
    fwrite("Q4OR", 1, 4, f);
    put_u32(f, 1);

    uint32_t step = 0;
    std::vector<llama_token> generated;
    auto decode = [&](std::vector<llama_token> toks) -> llama_token {
        dumper.records.clear();
        llama_batch batch = llama_batch_get_one(toks.data(), (int32_t) toks.size());
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "decode failed at step %u\n", step);
            exit(1);
        }
        const float *logits = llama_get_logits_ith(ctx, -1);
        Record r;
        r.name = "logits";
        r.dtype = 0;
        r.ne[0] = n_vocab;
        r.ne[1] = r.ne[2] = r.ne[3] = 1;
        r.data.resize((size_t) n_vocab * 4);
        std::memcpy(r.data.data(), logits, (size_t) n_vocab * 4);
        dumper.records.push_back(std::move(r));
        write_step(f, step++, toks, dumper.records);
        llama_token best = 0;
        for (int i = 1; i < n_vocab; ++i) {
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        return best;
    };

    llama_token next = 0;
    if (batch_prompt) {
        next = decode(prompt);
    } else {
        for (llama_token t : prompt) {
            next = decode({t});
        }
    }
    for (int i = 0; i < n_predict; ++i) {
        generated.push_back(next);
        if (i + 1 < n_predict) {
            next = decode({next});
        }
    }
    fclose(f);

    printf("prompt");
    for (llama_token t : prompt) printf(" %d", t);
    printf("\ngreedy");
    for (llama_token t : generated) printf(" %d", t);
    printf("\n");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

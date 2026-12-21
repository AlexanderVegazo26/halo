// Reference outputs of llama.cpp for the tiny Qwen4 model; built and run by make_tiny_qwen4.py.
//   qwen4_oracle <dir>   reads <dir>/tiny.gguf and prompts.txt, writes golden.json and golden.bin
// For every prompt: logits and wide hidden state of each trunk row, then of each MTP row, where
// MTP row i pairs token i + 1 with the hidden state of position i.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "llama.h"

static void need(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "qwen4_oracle: %s failed\n", what);
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    need(argc == 2, "usage: qwen4_oracle <dir>");
    const std::string dir = argv[1];
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.load_mtp = true;
    llama_model* model = llama_model_load_from_file((dir + "/tiny.gguf").c_str(), mp);
    need(model != nullptr, "load");
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const size_t n_vocab = llama_vocab_n_tokens(vocab);
    const size_t width = llama_model_n_embd_nextn(model);

    const auto context = [&](llama_context_type type) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 256;
        cp.n_batch = cp.n_ubatch = 128;
        cp.n_threads = cp.n_threads_batch = 4;
        cp.ctx_type = type;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k = cp.type_v = GGML_TYPE_F32;
        llama_context* ctx = llama_init_from_model(model, cp);
        need(ctx != nullptr, "context");
        llama_set_embeddings_nextn(ctx, true, false);
        return ctx;
    };
    std::ofstream bin(dir + "/golden.bin", std::ios::binary);
    std::ofstream json(dir + "/golden.json");
    json << "{\"n_vocab\": " << n_vocab << ", \"width\": " << width << ", \"prompts\": [";
    std::ifstream in(dir + "/prompts.txt");
    std::string line;
    for (bool first = true; std::getline(in, line); first = false) {
        std::istringstream ss(line);
        std::vector<llama_token> tokens;
        for (llama_token t; ss >> t;) tokens.push_back(t);
        json << (first ? "" : ", ") << "[";
        for (size_t i = 0; i < tokens.size(); ++i) json << (i ? ", " : "") << tokens[i];
        json << "]";
        std::vector<float> hidden;
        const auto run = [&](llama_context_type type, size_t shift) {
            llama_context* ctx = context(type);
            llama_batch_ext* b = llama_batch_ext_init(ctx);
            const size_t n = tokens.size() - shift;
            for (size_t i = 0; i < n; ++i) {
                const llama_pos pos = static_cast<llama_pos>(i + shift);
                const int32_t idx = llama_batch_ext_add_token(b, 0, tokens[i + shift]);
                need(idx >= 0 && llama_batch_ext_set_pos(b, idx, &pos) && llama_batch_ext_set_output_logits(b, idx, true), "batch");
                if (shift > 0) need(llama_batch_ext_set_embd_state(b, idx, {hidden.data() + i * width, 1, width}), "state");
            }
            need(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0, "process");
            for (size_t i = 0; i < n; ++i) {
                bin.write(reinterpret_cast<const char*>(llama_get_logits_ith(ctx, static_cast<int32_t>(i))), n_vocab * sizeof(float));
            }
            const float* h = llama_get_embeddings_nextn(ctx);
            need(h != nullptr, "hidden");
            bin.write(reinterpret_cast<const char*>(h), n * width * sizeof(float));
            if (shift == 0) hidden.assign(h, h + n * width);
            llama_batch_ext_free(b);
            llama_free(ctx);
        };
        run(LLAMA_CONTEXT_TYPE_DEFAULT, 0);
        run(LLAMA_CONTEXT_TYPE_MTP, 1);
    }
    json << "], \"text\": [";
    bool first = true;
    for (const std::string text : {"hello world", "hell or he", " world hello!", "hhello"}) {
        std::vector<llama_token> ids(64);
        const int n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), ids.data(), 64, false, true);
        need(n > 0, "tokenize");
        json << (first ? "" : ", ") << "{\"text\": \"" << text << "\", \"ids\": [";
        for (int i = 0; i < n; ++i) json << (i ? ", " : "") << ids[static_cast<size_t>(i)];
        json << "]}";
        first = false;
    }
    json << "]}\n";
    need(bin.good() && json.good(), "write");
    llama_model_free(model);
}

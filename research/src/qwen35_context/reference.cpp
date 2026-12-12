// Build against llama.cpp 7a7142b. Run in a separate directory for each GGUF.
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

constexpr int window = 32768;
constexpr int prompt_tokens = 32640;
constexpr int batch_size = 512;
constexpr int answers = 8;
using Tokens = std::vector<llama_token>;

static Tokens encode(const llama_vocab *vocab, const std::string &text, bool bos = false) {
    Tokens ids(text.size() + 8);
    int n = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), bos, true);
    if (n <= 0) std::exit(4);
    ids.resize(n);
    return ids;
}

static Tokens archive(const llama_vocab *vocab) {
    Tokens ids = encode(vocab, "<|im_start|>user\nArchive of shipping records. Read the archive and answer the question at the end.\n", true);
    const auto needle = encode(vocab, "\nThe secret color for locker JUNIPER is purple.\n");
    const auto question = encode(vocab, "\nQuestion: What is the secret color for locker JUNIPER? Answer with the color only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    for (int row = 1; ids.size() < prompt_tokens - question.size(); ++row) {
        auto line = encode(vocab, "Shipment " + std::to_string(row) + " was inspected and returned to the warehouse on schedule.\n");
        ids.insert(ids.end(), line.begin(), line.end());
        if (row == 800) ids.insert(ids.end(), needle.begin(), needle.end());
    }
    ids.resize(prompt_tokens - question.size());
    ids.insert(ids.end(), question.begin(), question.end());
    return ids;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: reference CHECKPOINT.gguf\n");
        return 1;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = window;
    cp.n_batch = batch_size;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    auto vocab = llama_model_get_vocab(model);
    auto ids = archive(vocab);
    std::ofstream request("request.json");
    request << "{\"prompt\":[";
    for (size_t i = 0; i < ids.size(); ++i) request << (i ? "," : "") << ids[i];
    request << "],\"generate\":" << answers << ",\"logits\":\"tape.bin\"}";
    request.close();
    if (!request) return 4;

    const auto begin = std::chrono::steady_clock::now();
    for (size_t i = 0; i < ids.size(); i += batch_size) {
        const int n = std::min<size_t>(batch_size, ids.size() - i);
        if (llama_decode(ctx, llama_batch_get_one(ids.data() + i, n))) return 5;
    }
    Tokens generated;
    const int nv = llama_vocab_n_tokens(vocab);
    for (int i = 0; i < answers; ++i) {
        auto logits = llama_get_logits_ith(ctx, -1);
        if (!logits) return 6;
        if (i == 0) {
            std::ofstream output("ref.bin", std::ios::binary);
            output.write(reinterpret_cast<const char *>(logits), sizeof(float) * nv);
            output.close();
            if (!output) return 7;
            const auto dt = std::chrono::steady_clock::now() - begin;
            std::printf("ttft %.4f\n", std::chrono::duration<double>(dt).count());
        }
        llama_token token = std::max_element(logits, logits + nv) - logits;
        generated.push_back(token);
        if (i + 1 < answers && llama_decode(ctx, llama_batch_get_one(&token, 1))) return 8;
    }
    for (auto token : generated) std::printf("%d ", token);
    std::puts("");
    for (auto token : generated) {
        char piece[256];
        int n = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, true);
        if (n > 0) std::fwrite(piece, 1, n, stdout);
    }
    std::puts("");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}

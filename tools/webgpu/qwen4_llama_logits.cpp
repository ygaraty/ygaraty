// Qwen4 numerical probe for llama.cpp 7a7142b20f012d06e9a351e3ab0bc9b6553b9475.
// QWEN4_TRACE_DIR optionally records selected float32 intermediate tensors.
// Usage: probe MODEL.gguf IDS.txt PROMPT_TOKEN_COUNT OUTPUT.f32
// IDS.txt contains whitespace-separated token IDs, including the prompt.
// Prefill uses chunks of 64; subsequent tokens are teacher-forced individually.
#include "llama.h"
#include "ggml-backend.h"
#include <cstdlib>
#include <filesystem>
#include <string>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

static bool trace(ggml_tensor * t, bool ask, void * data) {
    const std::string name = ggml_get_name(t);
    const bool wanted = name.find("l_last") != std::string::npos ||
        name.find("hc_") != std::string::npos || name.find("ple_") != std::string::npos ||
        name.find("linear_attn_out") != std::string::npos || name.find("ffn_out") != std::string::npos ||
        name.find("result_norm") != std::string::npos ||
        name.find("q_conv") != std::string::npos || name.find("k_conv") != std::string::npos ||
        name.find("v_conv") != std::string::npos || name.find("beta") != std::string::npos ||
        name.find("gate-") != std::string::npos || name.find("z-") != std::string::npos ||
        name.find("final_output") != std::string::npos || name.find("linear_attn_qkv") != std::string::npos;
    if (ask) return wanted && t->type == GGML_TYPE_F32;
    if (!wanted || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return true;
    auto path = std::filesystem::path(static_cast<const char *>(data));
    std::filesystem::create_directories(path);
    std::vector<char> bytes(ggml_nbytes(t));
    ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
    std::ofstream out(path / (name + ".f32"), std::ios::binary);
    out.write(bytes.data(), bytes.size());
    std::ofstream shape(path / (name + ".shape"));
    for (auto n : t->ne) shape << n << " ";
    return out.good() && shape.good();
}

int main(int argc, char **argv) {
    if (argc != 5) {
        std::cerr << "Expected MODEL.gguf IDS.txt PROMPT_TOKEN_COUNT OUTPUT.f32\n";
        return 2;
    }
    std::ifstream input(argv[2]);
    std::vector<llama_token> ids;
    int token;
    while (input >> token) ids.push_back(token);
    if (!input.eof() || ids.empty()) return 2;
    int prompt;
    try { prompt = std::stoi(argv[3]); }
    catch (const std::exception &) { return 2; }
    if (prompt < 1 || prompt > static_cast<int>(ids.size()) || ids.size() > 2048) return 2;

    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    if (auto layers = std::getenv("QWEN4_GPU_LAYERS")) {
        try { model_params.n_gpu_layers = std::stoi(layers); }
        catch (const std::exception &) { return 2; }
        if (model_params.n_gpu_layers < 0 || model_params.n_gpu_layers > 99) return 2;
    }
    model_params.lazy_mode = LLAMA_LAZY_MODE_AUTO;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], model_params), llama_model_free);
    if (!model) return 3;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    for (auto id : ids) if (id < 0 || id >= vocab) return 2;

    auto params = llama_context_default_params();
    if (auto directory = std::getenv("QWEN4_TRACE_DIR")) {
        params.cb_eval = trace;
        params.cb_eval_user_data = directory;
    }
    params.n_ctx = 2048;
    params.op_offload = model_params.n_gpu_layers > 0;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.n_batch = params.n_ubatch = 64;
    params.n_threads = params.n_threads_batch = 4;
    params.type_k = params.type_v = GGML_TYPE_F32;
    std::unique_ptr<llama_context, decltype(&llama_free)> context(
        llama_init_from_model(model.get(), params), llama_free);
    if (!context) return 4;
    const bool all = std::getenv("QWEN4_ALL_LOGITS") != nullptr;
    const int chunk = std::getenv("QWEN4_SEQUENTIAL_PREFILL") ? 1 : 64;
    std::vector<float> collected;
    for (int at = 0; at < static_cast<int>(ids.size());) {
        const int count = at < prompt ? std::min(chunk, prompt - at) : 1;
        auto batch = llama_batch_get_one(ids.data() + at, count);
        if (llama_decode(context.get(), batch)) return 5;
        at += count;
        if (all && at >= prompt) {
            const auto * row = llama_get_logits_ith(context.get(), -1);
            if (!row) return 5;
            collected.insert(collected.end(), row, row + vocab);
        }
    }
    const auto *logits = llama_get_logits_ith(context.get(), -1);
    if (!logits) return 5;
    std::ofstream output(argv[4], std::ios::binary);
    if (all) output.write(reinterpret_cast<const char *>(collected.data()), collected.size() * sizeof(float));
    else output.write(reinterpret_cast<const char *>(logits), vocab * sizeof(float));
    output.close();
    std::cout << "{\"logits\":" << vocab << ",\"argmax\":"
              << std::max_element(logits, logits + vocab) - logits << "}\n";
    context.reset();
    model.reset();
    llama_backend_free();
    return output ? 0 : 6;
}

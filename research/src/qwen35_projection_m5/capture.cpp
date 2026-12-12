#include "llama.h"
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static bool captured = false;
static void save(const ggml_tensor *t, const char *path) {
    if (!ggml_is_contiguous(t)) throw std::runtime_error("non-contiguous tensor");
    std::vector<char> bytes(ggml_nbytes(t));
    ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), bytes.size());
    if (!out) throw std::runtime_error("write failed");
}

static bool capture(ggml_tensor *t, bool ask, void *) {
    if (t->op != GGML_OP_MUL_MAT || !t->src[0]) return false;
    auto w = t->src[0], x = t->src[1];
    if (ask && !captured) std::cerr << "projection " << w->name << " " << ggml_type_name(w->type) << "\n";
    if (std::string(w->name) != "blk.0.ffn_gate.weight" || w->type != GGML_TYPE_Q4_K) return false;
    if (ask) return true;
    if (x->ne[1] != 512 || x->type != GGML_TYPE_F32 || t->type != GGML_TYPE_F32)
        throw std::runtime_error("unexpected projection layout");
    std::cout << w->name << " " << w->ne[0] << " " << w->ne[1] << " " << x->ne[1] << "\n";
    save(w, "weights.bin"); save(x, "input.bin"); save(t, "reference.bin");
    captured = true;
    return true;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
    cp.cb_eval = capture;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    std::ifstream in(argv[2]);
    std::vector<llama_token> ids(512);
    for (auto &id : ids) if (!(in >> id)) return 4;
    int status = llama_decode(ctx, llama_batch_get_one(ids.data(), ids.size()));
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return status || !captured;
}

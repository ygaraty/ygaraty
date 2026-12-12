#include "ggml.h"
#include <Accelerate/Accelerate.h>
#include <fstream>
#include <stdexcept>
#include <vector>

template<class T> std::vector<T> load(const char *file, size_t count) {
    std::vector<T> data(count);
    std::ifstream in(file, std::ios::binary);
    if (!in.read(reinterpret_cast<char *>(data.data()), count * sizeof(T)))
        throw std::runtime_error(file);
    return data;
}

int main() {
    constexpr int cols = 4096, rows = 12288, tokens = 512;
    auto packed = load<char>("weights.bin", ggml_row_size(GGML_TYPE_Q4_K, cols) * rows);
    auto input = load<float>("input.bin", tokens * cols);
    std::vector<float> weights(rows * cols), output(tokens * rows);
    ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(packed.data(), weights.data(), weights.size());
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, tokens, rows, cols, 1.0f,
                input.data(), cols, weights.data(), cols, 0.0f, output.data(), rows);
    std::ofstream out("oracle.bin", std::ios::binary);
    out.write(reinterpret_cast<char *>(output.data()), output.size() * sizeof(float));
    return !out;
}

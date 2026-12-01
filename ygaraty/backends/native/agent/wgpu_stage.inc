#include "../c_webgpu.h"
static const char backend_name[] = "wgpu-native";
static void validate_target(void) { check(!field(image,"target"), "expected wgpu-native image"); }
static Stage *gpu;
static uint32_t compile_shader(J *shader) {
    const char *source = str(shader);
    return yg_pipeline(gpu,source,(uint32_t)strlen(source));
}
#include "packed_stage.inc"
static void probe(void) {
        const char *src = "@group(0) @binding(0) var<storage,read_write> x:array<u32>; @compute "
                          "@workgroup_size(1) fn main(){x[0]=42u;}";
        uint32_t b = yg_buffer(gpu, 4, 140), p = yg_pipeline(gpu, src, (uint32_t)strlen(src)),
                 r = yg_buffer(gpu, 4, 9);
        uint32_t entry[] = {b, 0, 4};
        uint32_t group = yg_bind(gpu, p, entry, 1);
        uint32_t cmd[] = {0, group, 1, 1, 1, 0, 1, b, r, 0, 0, 4}, value = 0;
        double unused;
        check(yg_execute(gpu, cmd, 2, 0, &unused) && yg_map(gpu, r, &value, 4) && value == 42,
              "compute probe");
        printf("Standalone C wgpu-native on %s: compute=%u\n", adapter_name, value);
}

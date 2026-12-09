#include "../stage_commands.h"
static const char backend_name[] = "Vulkan";
static Stage *gpu;
extern uint32_t yg_spirv(Stage *, const uint32_t *, size_t, const char *, const uint32_t *, uint32_t);

static void validate_target(void) {
    const char *target = str(need(image, "target"));
    check(!strcmp(target, "vulkan") || !strcmp(target, "vulkan-ir-v2"), "expected a Vulkan stage image");
}
static uint32_t compile_shader(J *shader) {
    J *code = need(shader, "spirv"), *types = need(shader, "bindings");
    uint32_t *instructions = array(count(code), sizeof(uint32_t));
    uint32_t uniforms[32];
    check(count(types) <= 32, "too many Vulkan descriptor slots");
    for (size_t i = 0; i < count(code); ++i) instructions[i] = num(item(code, i));
    for (size_t i = 0; i < count(types); ++i) {
        const char *type = str(item(types, i));
        uniforms[i] = !strcmp(type, "uniform");
        check(uniforms[i] || !strcmp(type, "storage"), "unsupported descriptor type");
    }
    uint32_t id = yg_spirv(gpu, instructions, count(code), str(need(shader, "entry")), uniforms, count(types));
    free(instructions);
    return id;
}
#include "packed_stage.inc"
static void probe(void) {
    // SPIR-V for one compute invocation writing 42 to storage binding zero.
    static const uint32_t shader[] = {
#include "vulkan_probe.inc"
    };
    uint32_t storage = 0, value = 0;
    uint32_t pipeline = yg_spirv(gpu, shader, sizeof(shader)/sizeof(shader[0]), "main", &storage, 1);
    uint32_t buffer = yg_buffer(gpu, 4, 128);
    uint32_t entry[] = {buffer, 0, 4};
    uint32_t group = yg_bind(gpu, pipeline, entry, 1);
    uint32_t cmd[] = {0, group, 1, 1, 1, 0};
    double unused;
    check(yg_execute(gpu, cmd, 1, 0, &unused) && yg_map(gpu, buffer, &value, 4) && value == 42, "Vulkan compute probe");
    printf("Standalone C Vulkan on %s: compute=%u\n", adapter_name, value);
}

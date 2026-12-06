#ifndef YGARATY_C_WEBGPU_H
#define YGARATY_C_WEBGPU_H
#include "stage_commands.h"

int yg_map_handoff(Stage *, uint32_t id, void *out, uint32_t bytes);
uint32_t yg_pipeline(Stage *, const char *wgsl, uint32_t bytes);
void yg_release_bind(Stage *, uint32_t id);
#endif

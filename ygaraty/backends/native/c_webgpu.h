#ifndef YGARATY_C_WEBGPU_H
#define YGARATY_C_WEBGPU_H
#include "stage_commands.h"

uint32_t yg_pipeline(Stage *, const char *wgsl, uint32_t bytes);
void yg_release_bind(Stage *, uint32_t id);
#endif

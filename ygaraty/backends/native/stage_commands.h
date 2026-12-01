#ifndef YGARATY_STAGE_COMMANDS_H
#define YGARATY_STAGE_COMMANDS_H
#include <stdint.h>

/* Context-owned GPU command handles. Zero denotes allocation failure. */
typedef struct Stage Stage;
Stage *yg_open(void);
void yg_close(Stage *);
void yg_name(Stage *, char out[256]);
void yg_limits(Stage *, uint64_t out[6]);
uint32_t yg_buffer(Stage *, uint32_t size, uint32_t usage);
void yg_release_buffer(Stage *, uint32_t id);
int yg_write(Stage *, uint32_t id, uint32_t offset, const void *data, uint32_t bytes);
uint32_t yg_bind(Stage *, uint32_t pipeline, const uint32_t *triples, uint32_t count);
int yg_wait(Stage *);
int yg_map(Stage *, uint32_t id, void *out, uint32_t bytes);
int yg_execute(Stage *, const uint32_t *commands, uint32_t count, int timed, double *ms);
#endif

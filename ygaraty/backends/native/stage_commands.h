#ifndef YGARATY_STAGE_COMMANDS_H
#define YGARATY_STAGE_COMMANDS_H
#include <stdint.h>

/* Context-owned GPU command handles. Zero denotes allocation failure. */
enum {
    YG_CMD_DISPATCH = 0,          /* [0, binding, x, y, z, 0] */
    YG_CMD_COPY = 1,              /* [1, src_buf, dst_buf, src_off, dst_off, bytes] */
    YG_CMD_FILL_ZERO = 2,         /* [2, buf, off, bytes, 0, 0] */
    YG_CMD_DISPATCH_INDIRECT = 3, /* [3, binding, args_buf, args_off, 0, 0] */
    YG_CMD_PUSH_4 = 4,            /* [4, word_offset, w0, w1, w2, w3] */
};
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
int yg_execute_profiled(Stage *, const uint32_t *commands, uint32_t count,
                        double *out_ms, uint32_t max_dispatches, uint32_t *out_dispatches);
#endif

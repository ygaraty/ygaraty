// Local experimental contributor. stdin/stdout are private parent-owned pipes.
#include "model.h"
#include "tokenizer.h"
#include "util.h"

enum { MODEL_WIDTH = 1024, MAX_BATCH = 64 };
static float *(*backend_alloc)(size_t);
static float *batch_rows;

// Tail of the existing backend arena, so Metal can directly bind each row.
static float *alloc_with_batch(size_t floats) {
    size_t extra = MAX_BATCH * MODEL_WIDTH;
    if (floats > SIZE_MAX / sizeof(float) - extra) return NULL;
    float *arena = backend_alloc(floats + extra);
    if (arena) batch_rows = arena + floats;
    return arena;
}

static void receive(void *p, size_t n) {
    if (fread(p, 1, n, stdin) != n) die("short stage request");
}

static void reply_token(Model *m) {
    float *scores = model_logits(m);  // also waits for all prior forwards
    int next = 0;
    for (int i = 1; i < m->c.vocab_size; i++)
        if (scores[i] > scores[next]) next = i;
    fwrite(&next, sizeof(next), 1, stdout);
}

int main(int argc, char **argv) {
    if (argc != 7) die("stage MODEL TOKENIZER BACKEND FIRST END CONTEXT");
    int context = atoi(argv[6]), first = atoi(argv[4]), end = atoi(argv[5]);
    if (context < 2 || context > 4096) die("unsupported context");
    Backend *target = backend_find(argv[3]);
    if (!target) die("unknown backend");
    Backend backend = *target;
    bool batching = getenv("YGARATY_STAGE_BATCH_PROTOCOL") != NULL;
    if (batching) {
        backend_alloc = backend.alloc;
        backend.alloc = alloc_with_batch;
    }
    Model m = {0};
    model_load(&m, argv[1], &backend, context);
    Tokenizer tok;
    tokenizer_load(&tok, argv[2]);
    if (tok.vocab_size != m.c.vocab_size) die("tokenizer vocabulary mismatch");
    if (m.c.n_layers != 24 || m.c.dim != MODEL_WIDTH || m.c.hidden_dim != 3584 ||
        first < 0 || first >= end || end > m.c.n_layers) die("invalid stage");
    printf("%s %d %d\n", batching ? "batch" : "ready", m.c.dim, m.c.n_layers);
    fflush(stdout);
    float *single_row = m.s.x;
    int pos = 0, op;
    while ((op = getchar()) != EOF) {
        if (op == 'R') {
            model_reset(&m);
            pos = 0;
            putchar('R');
        } else {
            bool batch = batching && (op == 'P' || op == 'E');
            if (!batch && op != 'F' && op != 'L') die("invalid command");
            uint32_t count = 1;
            if (batch) receive(&count, sizeof(count));
            if (!count || count > MAX_BATCH || count > (unsigned)(context-pos))
                die("invalid stage request length");
            int ids[MAX_BATCH];
            float *rows = batch ? batch_rows : single_row;
            size_t bytes = (size_t)count * MODEL_WIDTH * sizeof(float);
            if (first == 0) receive(ids, count * sizeof(*ids));
            else receive(rows, bytes);
            for (uint32_t i = 0; i < count; i++) {
                m.s.x = rows + i * MODEL_WIDTH;
                if (first == 0) {
                    if (ids[i] < 0 || ids[i] >= m.c.vocab_size) die("invalid token");
                    backend.embed(m.s.x, m.embed, ids[i]);
                }
                model_forward_layers(&m, first, end, pos++);
            }
            if (end == m.c.n_layers && (op == 'L' || op == 'E')) reply_token(&m);
            else {
                backend.sync();
                if (end < m.c.n_layers) fwrite(rows, 1, bytes, stdout);
                else putchar('F');
            }
            m.s.x = single_row;
        }
        fflush(stdout);
    }
    tokenizer_free(&tok);
    model_free(&m);
}

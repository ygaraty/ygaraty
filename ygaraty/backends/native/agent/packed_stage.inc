// Bind and execute the compiler-prepared packed stage on the selected GPU API.
static uint32_t *buffers, *pipelines, *bindings;
static const int async_feedback = 1;
static const char feedback_counter[] = "copies";
static const char *feedback_detail(void) { return batch_feedback_copy ? ", copy=batched" : ", copy=separate"; }
static void open_device(void) {
    gpu = yg_open();
    check(gpu != NULL, "hardware GPU unavailable");
    yg_name(gpu, adapter_name);
}
static void device_limits(uint64_t caps[6]) { yg_limits(gpu, caps); }
static void close_device(void) { yg_close(gpu); }
static uint32_t *words(J *a) {
    uint32_t *p = array(count(a), 4);
    for (size_t i = 0; i < count(a); i++)
        p[i] = num(item(a, i));
    return p;
}
static uint32_t buffer_id(uint32_t i) {
    check(i < count(need(image, "buffers")) && buffers[i], "missing image buffer");
    return buffers[i];
}
static void load_buffers(size_t start, size_t end) {
    J *table = need(image, "buffers");
    for (size_t i = start; i < end; i++) {
        if (stopping)
            exit(0);
        heartbeat();
        J *b = item(table, i);
        uint32_t size = number(b, "size");
        if (budget)
            check(allocated + size <= budget, "contribution exceeds memory budget");
        buffers[i] = yg_buffer(gpu, size, number(b, "usage"));
        check(buffers[i], "device buffer");
        allocated += size;
        J *files = field(b, "files"), *test = field(b, "test"), *bytes = field(b, "bytes"),
          *gguf = field(b, "gguf");
        if (gguf) {
            const char *rel = str(need(gguf, "path"));
            uint64_t file_off = number64(gguf, "offset");
            uint32_t length = number(gguf, "length");
            check(length <= size, "gguf tensor exceeds allocation");
            char full[4096];
            if (gguf_dir && rel[0] != '/')
                snprintf(full, sizeof(full), "%s/%s", gguf_dir, rel);
            else
                snprintf(full, sizeof(full), "%s", rel);
            int fd = open(full, O_RDONLY);
            check(fd >= 0, "open local gguf shard");
            uint32_t chunk_cap = length < (16u << 20) ? length : (16u << 20);
            unsigned char *buf = array(chunk_cap, 1);
            uint32_t done = 0;
            while (done < length) {
                uint32_t want = length - done;
                if (want > chunk_cap)
                    want = chunk_cap;
                ssize_t got = pread(fd, buf, want, (off_t)(file_off + done));
                check(got == (ssize_t)want, "pread gguf tensor slice");
                check(yg_write(gpu, buffers[i], done, buf, want), "gguf weight upload");
                done += want;
            }
            free(buf);
            close(fd);
            check(yg_wait(gpu), "finish gguf upload");
        } else if (test) {
            Reply r = fetch(str(test), size);
            check(r.n > 0 && r.n <= size, "test size");
            check(yg_write(gpu, buffers[i], 0, r.data, (uint32_t)r.n), "test upload");
            release(&r);
        } else if (files) {
            uint32_t offset = 0;
            for (size_t j = 0; j < count(files); j++) {
                const char *name = str(item(files, j));
                J *spec = need(need(image, "files"), name);
                uint32_t length = number(spec, "length");
                check(length <= size - offset, "tensor exceeds allocation");
                Reply r = fetch(name, length);
                check(r.n == length, "tensor length");
                digest(&r, str(need(spec, "sha256")));
                check(yg_write(gpu, buffers[i], offset, r.data, length), "weight upload");
                downloaded += length;
                offset += length;
                release(&r);
            }
            check(yg_wait(gpu), "finish upload");
        } else if (bytes) {
            size_t n = count(bytes);
            unsigned char *buf = array(n, 1);
            for (size_t j = 0; j < n; j++)
                buf[j] = num(item(bytes, j));
            check(n <= size && yg_write(gpu, buffers[i], 0, buf, (uint32_t)n), "constant upload");
            free(buf);
        }
    }
}
static uint32_t binding(uint32_t i) {
    J *b = item(need(image, "bindings"), i);
    if (bindings[i])
        return bindings[i];
    uint32_t s = num(item(b, 0));
    if (!pipelines[s])
        pipelines[s] = compile_shader(item(need(image, "shaders"), s));
    J *a = item(b, 1);
    size_t n = count(a);
    check(n && n % 3 == 0 && n <= 96, "binding descriptor");
    uint32_t *data = words(a);
    for (size_t j = 0; j < n; j += 3)
        data[j] = buffer_id(data[j]);
    bindings[i] = yg_bind(gpu, pipelines[s], data, (uint32_t)n / 3);
    free(data);
    check(bindings[i], "bind");
    return bindings[i];
}
static void *readback(uint32_t id, uint32_t size);
static uint32_t current_seq_len = 1, current_slot_idx = 0;

static uint32_t float_bits(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static uint32_t resolve_push_var(const char *name, uint32_t expert_slot) {
    if (!strcmp(name, "position")) return position;
    if (!strcmp(name, "seq_len")) return current_seq_len;
    if (!strcmp(name, "slot_idx")) return current_slot_idx;
    if (!strcmp(name, "expert_slot")) return expert_slot;
    if (!strcmp(name, "temperature_bits")) return float_bits(sampler_cfg.temperature);
    if (!strcmp(name, "top_p_bits")) return float_bits(sampler_cfg.top_p);
    if (!strcmp(name, "top_k")) return sampler_cfg.top_k;
    if (!strcmp(name, "seed")) return (uint32_t)(sampler_cfg.rng & 0xFFFFFFFFu);
    return 0;
}

static void push_cmd(uint32_t **buf, size_t *len, size_t *cap, const uint32_t w[6]) {
    if (*len >= *cap) {
        size_t next = *cap ? (*cap * 2) : 64;
        uint32_t *p = realloc(*buf, next * 6 * sizeof(uint32_t));
        check(p != NULL, "command buffer grow");
        *buf = p;
        *cap = next;
    }
    memcpy(*buf + (*len) * 6, w, 6 * sizeof(uint32_t));
    (*len)++;
}

static void emit_push_constants(J *op, uint32_t expert_slot, uint32_t **cmd, size_t *queued, size_t *cap) {
    J *push = field(op, "push");
    if (!push || !count(push)) return;
    size_t n = count(push);
    check(n <= 16, "push constants exceed 64 bytes");
    uint32_t vals[16] = {0};
    for (size_t k = 0; k < n; k++)
        vals[k] = num(item(push, k));
    J *patches = field(op, "pushPatches");
    for (size_t k = 0; patches && k < count(patches); k++) {
        J *p = item(patches, k);
        uint32_t wi = number(p, "word");
        check(wi < n, "push patch word out of range");
        vals[wi] = resolve_push_var(str(need(p, "var")), expert_slot);
    }
    for (uint32_t off = 0; off < n; off += 4) {
        uint32_t w[6] = {YG_CMD_PUSH_4, off, vals[off], vals[off + 1], vals[off + 2], vals[off + 3]};
        push_cmd(cmd, queued, cap, w);
    }
}

static void execute(J *program, const uint32_t *feedback_copy) {
    for (size_t i = 0; i < count(program); i++) {
        J *batch = item(program, i), *args = need(batch, "words"), *patches = need(batch, "positions"),
          *ops = need(batch, "commands");
        uint32_t *u = words(args);
        for (size_t j = 0; j < count(patches); j++) {
            uint32_t at = num(item(patches, j));
            check(at < count(args), "position patch");
            u[at] = position;
        }
        // Copy the argmax into the input before the first compute pass only.
        size_t prefix = i == 0 && feedback_copy != NULL;
        size_t cap = count(ops) + prefix + 16;
        uint32_t *cmd = array(cap, 6 * sizeof(*cmd));
        size_t queued = 0;
        if (prefix)
            push_cmd(&cmd, &queued, &cap, feedback_copy);
        int has_sample = 0;
        uint32_t sample_logits = 0, sample_token = 0, sample_vocab = 0;
        for (size_t j = 0; j < count(ops); j++) {
            J *op = item(ops, j);
            if (json_object_is_type(op, json_type_array)) {
                uint32_t w[6] = {
                    YG_CMD_DISPATCH,
                    binding(num(item(op, 0))),
                    num(item(op, 1)),
                    num(item(op, 2)),
                    num(item(op, 3)),
                    0,
                };
                push_cmd(&cmd, &queued, &cap, w);
            } else {
                const char *kind = str(need(op, "op"));
                if (!strcmp(kind, "dispatch")) {
                    emit_push_constants(op, 0, &cmd, &queued, &cap);
                    J *grid = need(op, "grid");
                    uint32_t w[6] = {
                        YG_CMD_DISPATCH,
                        binding(number(op, "binding")),
                        num(item(grid, 0)),
                        num(item(grid, 1)),
                        num(item(grid, 2)),
                        0,
                    };
                    push_cmd(&cmd, &queued, &cap, w);
                } else if (!strcmp(kind, "dispatch_indirect")) {
                    emit_push_constants(op, 0, &cmd, &queued, &cap);
                    uint32_t w[6] = {
                        YG_CMD_DISPATCH_INDIRECT,
                        binding(number(op, "binding")),
                        buffer_id(number(op, "argsBuffer")),
                        field(op, "argsOffset") ? number(op, "argsOffset") : 0,
                        0,
                        0,
                    };
                    push_cmd(&cmd, &queued, &cap, w);
                } else if (!strcmp(kind, "indexed_dispatch")) {
                    uint32_t cnt = number(op, "count");
                    uint32_t bnd = binding(number(op, "binding"));
                    J *grid = need(op, "grid");
                    uint32_t gx = num(item(grid, 0)), gy = num(item(grid, 1)), gz = num(item(grid, 2));
                    for (uint32_t e = 0; e < cnt; e++) {
                        emit_push_constants(op, e, &cmd, &queued, &cap);
                        uint32_t w[6] = {YG_CMD_DISPATCH, bnd, gx, gy, gz, 0};
                        push_cmd(&cmd, &queued, &cap, w);
                    }
                } else if (!strcmp(kind, "sample")) {
                    has_sample = 1;
                    sample_logits = number(op, "logitsBuffer");
                    sample_token = number(op, "tokenBuffer");
                    sample_vocab = number(op, "vocab");
                } else {
                    die("unsupported Stage Image IR command op");
                }
            }
        }
        J *splits = field(batch, "attentionSplits");
        for (size_t j = 0; splits && j < count(splits); j++) {
            J *p = item(splits, j);
            uint32_t op = number(p, "command"), tile = number(p, "tile"), tokens = number(p, "tokens");
            uint32_t first = number(p, "splitsWord"), second = number(p, "combineWord");
            check(op < count(ops) && tile && tokens && first < count(args) && second < count(args),
                  "attention split patch");
            uint32_t n = (position + tokens - 1) / tile + 1;
            u[first] = u[second] = n;
            cmd[(prefix + op) * 6 + 2] *= n;
        }
        if (count(args))
            check(yg_write(gpu, buffer_id(number(image, "pool")), 0, u, (uint32_t)count(args) * 4),
                  "uniform upload");
        free(u);
        double unused;
        if (queued)
            check(yg_execute(gpu, cmd, (uint32_t)queued, 0, &unused), "compute submission");
        free(cmd);
        if (has_sample) {
            float *logits = readback(sample_logits, sample_vocab * sizeof(float));
            uint32_t tok = qwen4_sample_logits(logits, sample_vocab, &sampler_cfg);
            free(logits);
            check(yg_write(gpu, buffer_id(sample_token), 0, &tok, sizeof(tok)), "sample token write");
        }
    }
}
static void run_speculative_if_present(void) {
    J *spec = field(image, "speculative");
    if (!spec) return;
    J *draft = field(spec, "draftProgram");
    if (draft && count(draft))
        execute(draft, NULL);
    J *verify = field(spec, "verifyProgram");
    if (verify && count(verify))
        execute(verify, NULL);
}
static void *readback(uint32_t id, uint32_t size) {
    uint32_t read = yg_buffer(gpu, size, 9 /* copy destination and readback */);
    uint32_t cmd[] = {1, buffer_id(id), read, 0, 0, size};
    double unused;
    void *out = array(size, 1);
    check(read && yg_execute(gpu, cmd, 1, 0, &unused) && yg_map(gpu, read, out, size), "readback");
    yg_release_buffer(gpu, read);
    return out;
}
static void selftest(void) {
    load_buffers(0, number(image, "testBuffers"));
    J *tests = need(image, "tests");
    for (size_t i = 0; i < count(tests); i++) {
        J *t = item(tests, i);
        execute(need(t, "program"), NULL);
        uint32_t n = number(t, "bytes");
        void *out = readback(number(t, "output"), n);
        char key[32];
        snprintf(key, sizeof(key), "y%zu", i);
        blob(key, out, n);
        free(out);
    }
    J *t = need(image, "f16");
    uint32_t n = number(t, "bytes");
    execute(need(t, "program"), NULL);
    void *bits = readback(number(t, "bits"), n / 2), *back = readback(number(t, "back"), n);
    blob("bits", bits, n / 2);
    blob("back", back, n);
    free(bits);
    free(back);
    Reply r = fetch(str(need(t, "file")), n);
    check(r.n == n && n % 4 == 0, "wire fixture length");
    _Float16 *packed = array(n / 4, 2);
    float *decoded = array(n / 4, 4);
    for (size_t i = 0; i < n / 4; i++) {
        packed[i] = (_Float16)((float *)r.data)[i];
        decoded[i] = (float)packed[i];
    }
    blob("wire", packed, n / 2);
    blob("unwire", decoded, n);
    release(&r);
    free(packed);
    free(decoded);
}
static void reset_state(void) {
    J *reset = need(image, "reset");
    uint32_t *cmd = array(count(reset), 24);
    for (size_t i = 0; i < count(reset); i++) {
        uint32_t id = num(item(reset, i));
        cmd[i * 6] = 2;
        cmd[i * 6 + 1] = buffer_id(id);
        cmd[i * 6 + 3] = number(item(need(image, "buffers"), id), "size");
    }
    double unused;
    check(yg_execute(gpu, cmd, (uint32_t)count(reset), 0, &unused), "reset");
    free(cmd);
    position = 0;
}
static void submit_step(const uint32_t *ids, uint32_t n, int emit) {
    (void)emit;
    current_seq_len = n;
    uint32_t capacity = number(image, "capacity"), vocab = number(image, "vocab");
    check(n && position <= capacity && n <= capacity - position, "context limit");
    uint32_t input = buffer_id(number(image, "ids"));
    uint32_t copy[6] = {1, 0, input, 0, 0, 4};
    if (ids) {
        for (uint32_t i = 0; i < n; i++)
            check(ids[i] < vocab, "token outside vocabulary");
        check(yg_write(gpu, input, 0, ids, 4 * n), "token input");
    } else {
        double unused;
        check(n == 1, "GPU feedback requires one token");
        copy[1] = buffer_id(number(image, "token"));
        if (!batch_feedback_copy)
            check(yg_execute(gpu, copy, 1, 0, &unused), "GPU token feedback");
    }
    execute(item(need(image, "programs"), n - 1), !ids && batch_feedback_copy ? copy : NULL);
    if (n == 1)
        run_speculative_if_present();
    position += n;
}
static uint32_t read_token(void) {
    uint32_t *result = readback(number(image, "token"), 4);
    uint32_t token = *result;
    free(result);
    check(token < number(image, "vocab"), "invalid GPU output");
    return token;
}
static uint32_t chunk_limit(void) { return (uint32_t)count(need(image, "programs")); }
static void *hidden_output(uint32_t bytes) { return readback(number(image, "x"), bytes); }
static void hidden_step(const void *data, uint32_t bytes, uint32_t n) {
    current_seq_len = n;
    check(yg_write(gpu, buffer_id(number(image, "x")), 0, data, bytes), "activation upload");
    execute(item(need(image, "programs"), n-1), NULL);
}
static void prepare_backend(void) {
    validate_target();
    buffers = array(count(need(image, "buffers")), 4);
    bindings = array(count(need(image, "bindings")), 4);
    pipelines = array(count(need(image, "shaders")), 4);
 }
static void load_stage(void) {
    load_buffers(number(image, "testBuffers"), count(need(image, "buffers")));
}
static void close_stage(void) { free(buffers); free(pipelines); free(bindings); }

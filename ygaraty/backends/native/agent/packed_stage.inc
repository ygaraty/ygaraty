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
        J *files = field(b, "files"), *test = field(b, "test"), *bytes = field(b, "bytes");
        if (test) {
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
        uint32_t *cmd = array(count(ops) + prefix, 6 * sizeof(*cmd));
        if (prefix)
            memcpy(cmd, feedback_copy, 6 * sizeof(*cmd));
        for (size_t j = 0; j < count(ops); j++) {
            J *op = item(ops, j);
            uint32_t *w = cmd + (prefix + j) * 6;
            w[1] = binding(num(item(op, 0)));
            for (unsigned k = 1; k <= 3; k++)
                w[k + 1] = num(item(op, k));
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
        check(yg_execute(gpu, cmd, (uint32_t)(count(ops) + prefix), 0, &unused), "compute submission");
        free(cmd);
    }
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

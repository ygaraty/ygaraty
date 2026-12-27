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
static int is_sha256_hex(const char *s) {
    if (!s || strlen(s) != 64) return 0;
    for (int i = 0; i < 64; i++) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
    }
    return 1;
}

static void mkdir_p(const char *path) {
    char tmp[4096];
    size_t len = strlen(path);
    if (!len || len >= sizeof(tmp)) return;
    memcpy(tmp, path, len + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(tmp, 0700);
            *p = '/';
        }
    }
    (void)mkdir(tmp, 0700);
}

static int blob_cache_dir(char *out, size_t cap) {
    const char *disable = getenv("YGARATY_NO_BLOB_CACHE");
    if (disable && (!strcmp(disable, "1") || !strcasecmp(disable, "true"))) return 0;
    const char *custom = getenv("YGARATY_BLOB_CACHE_DIR");
    if (custom && custom[0]) {
        int n = snprintf(out, cap, "%s", custom);
        return n > 0 && (size_t)n < cap;
    }
    const char *xdg = getenv("XDG_CACHE_HOME");
    if (xdg && xdg[0]) {
        int n = snprintf(out, cap, "%s/ygaraty/blobs", xdg);
        return n > 0 && (size_t)n < cap;
    }
    const char *home = getenv("HOME");
    if (home && home[0]) {
        int n = snprintf(out, cap, "%s/.cache/ygaraty/blobs", home);
        return n > 0 && (size_t)n < cap;
    }
    return 0;
}

static int blob_cache_read(const char *dir, const char *sha, uint32_t length, Reply *out) {
    if (!dir || !dir[0] || !is_sha256_hex(sha)) return 0;
    char path[4096];
    int n = snprintf(path, sizeof(path), "%s/%s.bin", dir, sha);
    if (n <= 0 || (size_t)n >= sizeof(path)) return 0;
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || (uint64_t)st.st_size != length) return 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    unsigned char *buf = malloc(length ? length : 1);
    if (!buf) { close(fd); return 0; }
    uint32_t done = 0;
    while (done < length) {
        ssize_t got = pread(fd, buf + done, length - done, (off_t)done);
        if (got <= 0) { free(buf); close(fd); return 0; }
        done += (uint32_t)got;
    }
    close(fd);
    unsigned char hash[32];
    unsigned int hlen = 0;
    if (!EVP_Digest(buf, length, hash, &hlen, EVP_sha256(), NULL) || hlen != 32) {
        free(buf);
        return 0;
    }
    char hex[65];
    for (int i = 0; i < 32; i++) sprintf(hex + 2 * i, "%02x", hash[i]);
    hex[64] = '\0';
    if (strcmp(hex, sha) != 0) {
        free(buf);
        (void)unlink(path);
        return 0;
    }
    memset(out, 0, sizeof(*out));
    out->data = buf;
    out->n = length;
    out->limit = length;
    return 1;
}

static void blob_cache_write(const char *dir, const char *sha, const unsigned char *data, uint32_t length) {
    if (!dir || !dir[0] || !is_sha256_hex(sha) || !data || !length) return;
    mkdir_p(dir);
    char final_path[4096], tmp_path[4096];
    int n1 = snprintf(final_path, sizeof(final_path), "%s/%s.bin", dir, sha);
    int n2 = snprintf(tmp_path, sizeof(tmp_path), "%s/%s.%d.part", dir, sha, (int)getpid());
    if (n1 <= 0 || (size_t)n1 >= sizeof(final_path) || n2 <= 0 || (size_t)n2 >= sizeof(tmp_path)) return;
    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return;
    uint32_t done = 0;
    while (done < length) {
        ssize_t put = write(fd, data + done, length - done);
        if (put <= 0) {
            close(fd);
            (void)unlink(tmp_path);
            return;
        }
        done += (uint32_t)put;
    }
    close(fd);
    if (rename(tmp_path, final_path) != 0) (void)unlink(tmp_path);
}

static void load_buffers(size_t start, size_t end) {
    J *table = need(image, "buffers");
    char blob_dir[4096];
    int has_blob_cache = blob_cache_dir(blob_dir, sizeof(blob_dir));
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
        if (!gguf)
            gguf = field(b, "safetensors");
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
                const char *sha = str(need(spec, "sha256"));
                check(length <= size - offset, "tensor exceeds allocation");
                Reply r;
                if (has_blob_cache && blob_cache_read(blob_dir, sha, length, &r)) {
                    check(yg_write(gpu, buffers[i], offset, r.data, length), "weight upload");
                    cached_bytes += length;
                    offset += length;
                    release(&r);
                } else {
                    r = fetch_piece(name, length);
                    check(r.n == length, "tensor length");
                    digest(&r, sha);
                    check(yg_write(gpu, buffers[i], offset, r.data, length), "weight upload");
                    if (has_blob_cache)
                        blob_cache_write(blob_dir, sha, r.data, length);
                    downloaded += length;
                    offset += length;
                    release(&r);
                }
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
static uint32_t vision_n_patches = 0, vision_n_merged = 0, vision_grid_h = 0, vision_grid_w = 0;
static uint32_t vision_total_ffn = 0, vision_total_merged = 0;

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
    if (!strcmp(name, "n_patches")) return vision_n_patches;
    if (!strcmp(name, "n_merged")) return vision_n_merged;
    if (!strcmp(name, "grid_h")) return vision_grid_h;
    if (!strcmp(name, "grid_w")) return vision_grid_w;
    if (!strcmp(name, "total_ffn")) return vision_total_ffn;
    if (!strcmp(name, "total_merged")) return vision_total_merged;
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
        if (field(p, "offset")) {
            uint32_t row = number(p, "offset");
            check(!strcmp(str(need(p, "var")), "position") && row < current_seq_len,
                  "position outside prompt batch");
            vals[wi] += row;
        }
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
                    uint32_t g[3] = {num(item(grid, 0)), num(item(grid, 1)), num(item(grid, 2))};
                    J *gpatches = field(op, "gridPatches");
                    for (size_t k = 0; gpatches && k < count(gpatches); k++) {
                        J *gp = item(gpatches, k);
                        uint32_t axis = number(gp, "axis");
                        uint32_t val = resolve_push_var(str(need(gp, "var")), 0);
                        if (field(gp, "div")) {
                            uint32_t d = number(gp, "div");
                            if (d > 0) val = (val + d - 1) / d;
                        }
                        if (axis < 3) g[axis] = val;
                    }
                    J *active_tile = field(op, "gridXActiveTiles");
                    if (active_tile) {
                        uint32_t tile = num(active_tile);
                        if (tile > 0) {
                            uint32_t active_gx = (position + current_seq_len - 1) / tile + 1;
                            if (active_gx < g[0])
                                g[0] = active_gx;
                        }
                    }
                    uint32_t w[6] = {
                        YG_CMD_DISPATCH,
                        binding(number(op, "binding")),
                        g[0],
                        g[1],
                        g[2],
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
                    uint32_t sv = number(op, "vocab");
                    if (field(op, "argmaxBinding") && (sampler_cfg.temperature <= 0.0f || sampler_cfg.top_k == 1)) {
                        uint32_t pw[6] = {YG_CMD_PUSH_4, 0, sv, 0, 0, 0};
                        uint32_t dw[6] = {YG_CMD_DISPATCH, binding(number(op, "argmaxBinding")), 1, 1, 1, 0};
                        push_cmd(&cmd, &queued, &cap, pw);
                        push_cmd(&cmd, &queued, &cap, dw);
                    } else {
                        has_sample = 1;
                        sample_logits = number(op, "logitsBuffer");
                        sample_token = number(op, "tokenBuffer");
                        sample_vocab = sv;
                    }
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
    void *out = array(size, 1);
#if defined(YGARATY_PACKED_METAL) || defined(YGARATY_VULKAN)
    check(yg_map(gpu, buffer_id(id), out, size), "readback");
#else
    uint32_t read = yg_buffer(gpu, size, 9 /* copy destination and readback */);
    uint32_t cmd[] = {1, buffer_id(id), read, 0, 0, size};
    double unused;
    check(read && yg_execute(gpu, cmd, 1, 0, &unused) && yg_map(gpu, read, out, size), "readback");
    yg_release_buffer(gpu, read);
#endif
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
    check(yg_execute(gpu, cmd, (uint32_t)count(reset), 0, &unused) && yg_wait(gpu), "reset");
    free(cmd);
    position = 0;
}
static uint32_t prefill_max_tile(void) {
    J *tiles = field(image, "prefillTiles");
    if (tiles) {
        if (field(tiles, "512")) return 512;
        if (field(tiles, "256")) return 256;
        if (field(tiles, "128")) return 128;
        if (field(tiles, "64")) return 64;
        if (field(tiles, "32")) return 32;
    }
    return 64;
}
static void submit_step(const uint32_t *ids, uint32_t n, int emit) {
    if (ids && field(image, "prefillSingle") && (n > 1 || !emit)) {
        uint32_t capacity = number(image, "capacity"), vocab = number(image, "vocab");
        check(n && position <= capacity && n <= capacity - position, "prefill context limit");
        for (uint32_t i = 0; i < n; ++i) check(ids[i] < vocab, "invalid prefill token");
        J *head = field(image, "prefillHead");
        J *tiles = field(image, "prefillTiles");
        int non_final = (model_layers > 0 && last_layer < model_layers);
        if ((head || non_final) && tiles) {
            const char *keys[] = {"512", "256", "128", "64", "32"};
            const uint32_t widths[] = {512, 256, 128, 64, 32};
            char *staged = NULL;
            uint32_t x_id = number(image, "x");
            for (uint32_t i = 0; i < n;) {
                uint32_t rem = n - i;
                J *program = NULL;
                uint32_t tile_w = 0;
                for (int j = 4; j >= 0; j--) {
                    J *cand = field(tiles, keys[j]);
                    if (cand && widths[j] >= rem) {
                        program = cand;
                        tile_w = widths[j];
                        break;
                    }
                }
                if (!program) {
                    for (int j = 0; j < 5; j++) {
                        J *cand = field(tiles, keys[j]);
                        if (cand) {
                            program = cand;
                            tile_w = widths[j];
                            break;
                        }
                    }
                }
                check(program != NULL && tile_w >= 32 && tile_w <= 512, "missing prefill tile");
                uint32_t rows = rem < tile_w ? rem : tile_w;
                if (non_final && n > tile_w && !staged)
                    staged = array(n, hidden_row_bytes);
                uint32_t padded[512] = {0};
                memcpy(padded, ids + i, rows * sizeof(uint32_t));
                check(yg_write(gpu, buffer_id(number(image, "ids")), 0, padded, tile_w * 4), "prefill input");
                current_seq_len = rows;
                execute(program, NULL);
                if (head && emit && i + rows == n)
                    execute(head, NULL);
                if (staged) {
                    void *chunk_out = readback(x_id, rows * hidden_row_bytes);
                    memcpy(staged + (size_t)i * hidden_row_bytes, chunk_out, (size_t)rows * hidden_row_bytes);
                    free(chunk_out);
                }
                position += rows;
                i += rows;
            }
            if (staged) {
                check(yg_write(gpu, buffer_id(x_id), 0, staged, n * hidden_row_bytes),
                      "stage multi-tile hidden rows");
                free(staged);
            }
            return;
        }
        uint32_t intermediate = n - (emit ? 1 : 0);
        for (uint32_t i = 0; i < intermediate;) {
            uint32_t rows = intermediate - i >= 4 && field(image, "prefillFour") ? 4 : 1;
            J *program = need(image, rows == 4 ? "prefillFour" : "prefillSingle");
            if (tiles) {
                const char *keys[] = {"256", "128", "64", "32", "16"};
                const uint32_t widths[] = {256, 128, 64, 32, 16};
                for (unsigned j = 0; j < 5; j++) {
                    uint32_t width = widths[j];
                    J *candidate = field(tiles, keys[j]);
                    if (candidate && width <= intermediate - i) {
                        rows = width;
                        program = candidate;
                        break;
                    }
                }
            }
            check(yg_write(gpu, buffer_id(number(image, "ids")), 0, ids + i, rows * 4), "prefill input");
            current_seq_len = rows;
            execute(program, NULL);
            position += rows;
            i += rows;
        }
        if (emit) submit_step(ids + intermediate, 1, 1);
        return;
    }
    if (n > 1 && field(image, "serialChunk")) {
        check(ids && n <= number(image, "serialChunk"), "invalid serial token chunk");
        if (last_layer < model_layers && hidden_row_bytes) {
            char *staged = array(n, hidden_row_bytes);
            uint32_t x_id = number(image, "x");
            for (uint32_t i = 0; i < n; ++i) {
                submit_step(ids + i, 1, emit && i + 1 == n);
                void *row = readback(x_id, hidden_row_bytes);
                memcpy(staged + (size_t)i * hidden_row_bytes, row, hidden_row_bytes);
                free(row);
            }
            check(yg_write(gpu, buffer_id(x_id), 0, staged, n * hidden_row_bytes),
                  "stage serial hidden rows");
            free(staged);
            return;
        }
        for (uint32_t i=0; i<n; ++i) submit_step(ids+i, 1, emit && i+1==n);
        return;
    }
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
static void upload_mrope_chunk(const uint32_t *mrope_all, size_t total_n, size_t offset, uint32_t rows) {
    J *mrope_field = field(image, "mropePos");
    if (!mrope_field) return;
    uint32_t mrope_id = buffer_id(num(mrope_field));
    uint32_t *tmp = array((size_t)3 * rows, sizeof(uint32_t));
    if (mrope_all && offset + rows <= total_n) {
        memcpy(tmp, mrope_all + offset, rows * sizeof(uint32_t));
        memcpy(tmp + rows, mrope_all + total_n + offset, rows * sizeof(uint32_t));
        memcpy(tmp + 2 * rows, mrope_all + 2 * total_n + offset, rows * sizeof(uint32_t));
    } else {
        for (uint32_t r = 0; r < rows; ++r) {
            uint32_t p = position + r;
            tmp[r] = p;
            tmp[rows + r] = p;
            tmp[2 * rows + r] = p;
        }
    }
    check(yg_write(gpu, mrope_id, 0, tmp, 3 * rows * sizeof(uint32_t)), "mrope_pos upload");
    free(tmp);
}

static void submit_hidden_step(const void *data, uint32_t n, int emit,
                               const uint32_t *mrope_all, size_t total_n, size_t base_offset) {
    uint32_t capacity = number(image, "capacity");
    check(data && n && position <= capacity && n <= capacity - position, "hidden prefill context limit");
    J *head = field(image, "prefillHead");
    J *tiles = field(image, "prefillHiddenTiles");
    J *single = field(image, "prefillHiddenSingle");
    J *four = field(image, "prefillHiddenFour");
    J *prog_hidden = field(image, "programHidden");
    check(tiles || single || prog_hidden, "Stage 0 image missing prefillHidden*/programHidden for multimodal input");
    int non_final = (model_layers > 0 && last_layer < model_layers);
    uint32_t x_id = number(image, "x");
    const unsigned char *src = (const unsigned char *)data;

    if (!tiles && !single && prog_hidden) {
        char *staged = (non_final && n > 1) ? array(n, hidden_row_bytes) : NULL;
        for (uint32_t i = 0; i < n; ++i) {
            check(yg_write(gpu, buffer_id(x_id), 0, src + (size_t)i * hidden_row_bytes,
                           hidden_row_bytes), "hidden step upload");
            upload_mrope_chunk(mrope_all, total_n, base_offset + i, 1);
            current_seq_len = 1;
            execute(prog_hidden, NULL);
            if (staged) {
                void *row = readback(x_id, hidden_row_bytes);
                memcpy(staged + (size_t)i * hidden_row_bytes, row, hidden_row_bytes);
                free(row);
            }
            position += 1;
        }
        if (staged) {
            check(yg_write(gpu, buffer_id(x_id), 0, staged, n * hidden_row_bytes),
                  "stage serial multimodal hidden rows");
            free(staged);
        }
        return;
    }

    if ((head || non_final) && tiles) {
        const char *keys[] = {"512", "256", "128", "64", "32"};
        const uint32_t widths[] = {512, 256, 128, 64, 32};
        char *staged = NULL;
        for (uint32_t i = 0; i < n;) {
            uint32_t rem = n - i;
            J *program = NULL;
            uint32_t tile_w = 0;
            for (int j = 4; j >= 0; j--) {
                J *cand = field(tiles, keys[j]);
                if (cand && widths[j] >= rem) {
                    program = cand;
                    tile_w = widths[j];
                    break;
                }
            }
            if (!program) {
                for (int j = 0; j < 5; j++) {
                    J *cand = field(tiles, keys[j]);
                    if (cand) {
                        program = cand;
                        tile_w = widths[j];
                        break;
                    }
                }
            }
            check(program != NULL && tile_w >= 32 && tile_w <= 512, "missing hidden prefill tile");
            uint32_t rows = rem < tile_w ? rem : tile_w;
            if (non_final && n > tile_w && !staged)
                staged = array(n, hidden_row_bytes);
            check(yg_write(gpu, buffer_id(x_id), 0, src + (size_t)i * hidden_row_bytes,
                           rows * hidden_row_bytes), "hidden prefill upload");
            upload_mrope_chunk(mrope_all, total_n, base_offset + i, rows);
            current_seq_len = rows;
            execute(program, NULL);
            if (head && emit && i + rows == n)
                execute(head, NULL);
            if (staged) {
                void *chunk_out = readback(x_id, rows * hidden_row_bytes);
                memcpy(staged + (size_t)i * hidden_row_bytes, chunk_out, (size_t)rows * hidden_row_bytes);
                free(chunk_out);
            }
            position += rows;
            i += rows;
        }
        if (staged) {
            check(yg_write(gpu, buffer_id(x_id), 0, staged, n * hidden_row_bytes),
                  "stage multi-tile multimodal hidden rows");
            free(staged);
        }
        return;
    }

    for (uint32_t i = 0; i < n;) {
        uint32_t rows = (n - i >= 4 && four) ? 4 : 1;
        J *program = (rows == 4 && four) ? four : single;
        if (tiles) {
            const char *keys[] = {"256", "128", "64", "32", "16"};
            const uint32_t widths[] = {256, 128, 64, 32, 16};
            for (unsigned j = 0; j < 5; j++) {
                J *cand = field(tiles, keys[j]);
                if (cand && widths[j] <= n - i) {
                    rows = widths[j];
                    program = cand;
                    break;
                }
            }
        }
        check(program != NULL, "missing hidden prefill program");
        check(yg_write(gpu, buffer_id(x_id), 0, src + (size_t)i * hidden_row_bytes,
                       rows * hidden_row_bytes), "hidden prefill upload");
        upload_mrope_chunk(mrope_all, total_n, base_offset + i, rows);
        current_seq_len = rows;
        execute(program, NULL);
        if (head && emit && i + rows == n)
            execute(head, NULL);
        position += rows;
        i += rows;
    }
}
static void *run_vision_step(const void *patches, uint32_t bytes, uint32_t n_patches,
                             uint32_t grid_h, uint32_t grid_w, uint32_t *out_bytes) {
    J *cfg = need(need(image, "manifest"), "config");
    uint32_t merge = number(cfg, "spatial_merge_size");
    uint32_t merge_area = merge * merge;
    uint32_t hidden = number(cfg, "hidden");
    uint32_t ffn = number(cfg, "intermediate");
    uint32_t proj_dim = number(image, "projectionDim");
    uint32_t max_p = number(image, "maxPatches");
    check(n_patches > 0 && n_patches <= max_p && n_patches % merge_area == 0, "invalid vision patch count");
    vision_n_patches = n_patches;
    vision_n_merged = n_patches / merge_area;
    vision_grid_h = grid_h;
    vision_grid_w = grid_w;
    vision_total_ffn = n_patches * ffn;
    vision_total_merged = vision_n_merged * merge_area * hidden;
    uint32_t in_id = buffer_id(number(image, "input"));
    uint32_t out_id = number(image, "output");
    check(yg_write(gpu, in_id, 0, patches, bytes), "vision patch upload");
    execute(item(need(image, "programs"), 0), NULL);
    *out_bytes = vision_n_merged * proj_dim * sizeof(float);
    return readback(out_id, *out_bytes);
}

static uint32_t read_token(void) {
    uint32_t *result = readback(number(image, "token"), 4);
    uint32_t token = *result;
    free(result);
    check(token < number(image, "vocab"), "invalid GPU output");
    return token;
}
static uint32_t chunk_limit(void) {
    if (!field(image,"serialChunk") && field(image,"prefillSingle")) return prefill_max_tile();
    return field(image,"serialChunk") ? number(image,"serialChunk") : (uint32_t)count(need(image,"programs"));
}
static void *hidden_output(uint32_t bytes) { return readback(number(image, "x"), bytes); }
static void hidden_step(const void *data, uint32_t bytes, uint32_t n, int emit) {
    J *progs = need(image, "programs");
    uint32_t x_buf = buffer_id(number(image, "x"));
    if (n > 1 && count(progs) == 1) {
        uint32_t row_b = bytes / n;
        uint32_t saved_pos = position;
        J *head = field(image, "prefillHead");
        J *tiles = field(image, "prefillTiles");
        int non_final = (model_layers > 0 && last_layer < model_layers);
        if ((head || non_final) && tiles) {
            const char *keys[] = {"512", "256", "128", "64", "32"};
            const uint32_t widths[] = {512, 256, 128, 64, 32};
            char *staged_tiles = NULL;
            uint32_t x_id = number(image, "x");
            for (uint32_t i = 0; i < n;) {
                uint32_t rem = n - i, tile_w = 0;
                J *program = NULL;
                for (int j = 4; j >= 0; j--) {
                    J *cand = field(tiles, keys[j]);
                    if (cand && widths[j] >= rem) { program = cand; tile_w = widths[j]; break; }
                }
                if (!program) {
                    for (int j = 0; j < 5; j++) {
                        J *cand = field(tiles, keys[j]);
                        if (cand) { program = cand; tile_w = widths[j]; break; }
                    }
                }
                check(program != NULL && tile_w >= 32 && tile_w <= 512, "missing hidden prefill tile");
                uint32_t rows = rem < tile_w ? rem : tile_w;
                if (non_final && n > tile_w && !staged_tiles)
                    staged_tiles = array(n, row_b);
                void *padded = array(tile_w, row_b);
                memcpy(padded, (const char *)data + (size_t)i * row_b, (size_t)rows * row_b);
                check(yg_write(gpu, x_buf, 0, padded, tile_w * row_b), "hidden tile upload");
                free(padded);
                current_seq_len = rows;
                execute(program, NULL);
                if (head && emit && i + rows == n)
                    execute(head, NULL);
                if (staged_tiles) {
                    void *chunk_out = readback(x_id, rows * row_b);
                    memcpy(staged_tiles + (size_t)i * row_b, chunk_out, (size_t)rows * row_b);
                    free(chunk_out);
                }
                position += rows;
                i += rows;
            }
            if (staged_tiles) {
                check(yg_write(gpu, x_buf, 0, staged_tiles, n * row_b),
                      "stage multi-tile middle hidden rows");
                free(staged_tiles);
            }
            position = saved_pos;
            return;
        }
        char *staged = (last_layer < model_layers) ? array(n, row_b) : NULL;
        uint32_t x_id = number(image, "x");
        for (uint32_t t = 0; t < n; t++) {
            current_seq_len = 1;
            check(yg_write(gpu, x_buf, 0, (const char *)data + (size_t)t * row_b, row_b), "activation upload");
            execute(item(progs, 0), NULL);
            if (staged) {
                void *row = readback(x_id, row_b);
                memcpy(staged + (size_t)t * row_b, row, row_b);
                free(row);
            }
            position += 1;
        }
        if (staged) {
            check(yg_write(gpu, x_buf, 0, staged, n * row_b), "stage middle hidden rows");
            free(staged);
        }
        position = saved_pos;
        return;
    }
    (void)emit;
    current_seq_len = n;
    check(yg_write(gpu, x_buf, 0, data, bytes), "activation upload");
    execute(item(progs, n - 1), NULL);
}
static void prepare_backend(void) {
    validate_target();
    buffers = array(count(need(image, "buffers")), 4);
    bindings = array(count(need(image, "bindings")), 4);
    pipelines = array(count(need(image, "shaders")), 4);
 }
static void load_stage(void) {
    J *all_buffers = need(image, "buffers");
    load_buffers(field(image, "testBuffers") ? number(image, "testBuffers") : 0, count(all_buffers));
    J *all_shaders = need(image, "shaders");
    for (size_t s = 0; s < count(all_shaders); s++) {
        if (!pipelines[s])
            pipelines[s] = compile_shader(item(all_shaders, s));
    }
    J *all_bindings = need(image, "bindings");
    for (size_t b = 0; b < count(all_bindings); b++) {
        if (bindings[b]) continue;
        J *entries = item(item(all_bindings, b), 1);
        int ready = 1;
        for (size_t k = 0; k < count(entries); k += 3) {
            uint32_t id = num(item(entries, k));
            if (id >= count(all_buffers) || !buffers[id]) {
                ready = 0;
                break;
            }
        }
        if (ready) (void)binding((uint32_t)b);
    }
#ifdef YGARATY_PACKED_METAL
    metal_flush_archive(gpu);
#endif
}
static void close_stage(void) { free(buffers); free(pipelines); free(bindings); }

// ---------------------------------------------------------------------------
// Multi-token speculative verification, recurrent state rollback & resident drafter
// ---------------------------------------------------------------------------
static int has_verify_program(void) {
    return image != NULL && field(image, "verify") != NULL;
}

static uint32_t verify_max_drafts(void) {
    J *v = image ? field(image, "verify") : NULL;
    return v ? number(v, "maxDrafts") : 0;
}

static void verify_tokens_step(const uint32_t *ids, uint32_t n) {
    J *v = need(image, "verify");
    uint32_t max_tok = number(v, "maxTokens");
    uint32_t capacity = number(image, "capacity"), vocab = number(image, "vocab");
    check(ids && n >= 2 && n <= max_tok && position <= capacity && n <= capacity - position,
          "invalid speculative verify token batch");
    uint32_t padded[8] = {0};
    for (uint32_t i = 0; i < n; ++i) {
        check(ids[i] < vocab, "speculative draft token outside vocabulary");
        padded[i] = ids[i];
    }
    check(yg_write(gpu, buffer_id(number(image, "ids")), 0, padded, max_tok * sizeof(uint32_t)),
          "verify token input");
    current_seq_len = n;
    execute(need(v, "program"), NULL);
}

static void verify_hidden_step(const void *data, uint32_t bytes, uint32_t n) {
    J *v = need(image, "verify");
    uint32_t max_tok = number(v, "maxTokens");
    uint32_t capacity = number(image, "capacity");
    check(data && n >= 2 && n <= max_tok && position <= capacity && n <= capacity - position &&
              bytes == n * hidden_row_bytes,
          "invalid speculative verify hidden batch");
    check(yg_write(gpu, buffer_id(number(image, "x")), 0, data, bytes), "verify hidden upload");
    current_seq_len = n;
    execute(need(v, "program"), NULL);
}

static void read_verify_tokens(uint32_t *out, uint32_t n) {
    J *v = need(image, "verify");
    check(n >= 1 && n <= number(v, "maxTokens"), "invalid verify readback count");
    uint32_t *raw = readback(number(v, "tokensBuffer"), n * sizeof(uint32_t));
    uint32_t vocab = number(image, "vocab");
    for (uint32_t i = 0; i < n; ++i) {
        check(raw[i] < vocab, "invalid GPU verify token");
        out[i] = raw[i];
    }
    free(raw);
}

static void commit_verify_state(uint32_t kept, uint32_t drafted) {
    check(kept <= drafted, "kept exceeds drafted");
    if (kept < drafted) {
        J *v = need(image, "verify");
        uint32_t snap_bytes = number(v, "snapshotBytes");
        J *rb = field(v, "rollback");
        if (snap_bytes > 0 && rb && count(rb) > 0 && field(v, "ckptBuffer") &&
            !json_object_is_type(field(v, "ckptBuffer"), json_type_null)) {
            uint32_t ckpt_id = buffer_id(number(v, "ckptBuffer"));
            size_t n_ops = count(rb);
            uint32_t *cmd = array(n_ops, 6 * sizeof(uint32_t));
            for (size_t i = 0; i < n_ops; ++i) {
                J *e = item(rb, i);
                cmd[i * 6 + 0] = 1; // YG_CMD_COPY
                cmd[i * 6 + 1] = ckpt_id;
                cmd[i * 6 + 2] = buffer_id(number(e, "stateBuffer"));
                cmd[i * 6 + 3] = kept * snap_bytes + number(e, "offset");
                cmd[i * 6 + 4] = 0;
                cmd[i * 6 + 5] = number(e, "bytes");
            }
            double unused = 0;
            check(yg_execute(gpu, cmd, (uint32_t)n_ops, 0, &unused), "verify state rollback");
            free(cmd);
        }
    }
    position += 1 + kept;
}

typedef struct {
    J *image;
    uint32_t *buffers, *pipelines, *bindings;
    uint32_t position, first_layer, last_layer, model_layers, hidden_row_bytes;
} StageSlot;

static StageSlot draft_slot;
static int draft_loaded;
static uint32_t draft_ckpt_gpu;
static uint32_t draft_snap_bytes;
static uint32_t draft_max_k;
static uint32_t draft_last_m;
static uint32_t draft_last_tail_tok;

static void swap_stage_slot(StageSlot *s) {
    J *ti = image; image = s->image; s->image = ti;
    uint32_t *tb = buffers; buffers = s->buffers; s->buffers = tb;
    uint32_t *tp = pipelines; pipelines = s->pipelines; s->pipelines = tp;
    uint32_t *tg = bindings; bindings = s->bindings; s->bindings = tg;
    uint32_t tpos = position; position = s->position; s->position = tpos;
    uint32_t tf = first_layer; first_layer = s->first_layer; s->first_layer = tf;
    uint32_t tl = last_layer; last_layer = s->last_layer; s->last_layer = tl;
    uint32_t tm = model_layers; model_layers = s->model_layers; s->model_layers = tm;
    uint32_t th = hidden_row_bytes; hidden_row_bytes = s->hidden_row_bytes; s->hidden_row_bytes = th;
}

static int draft_is_loaded(void) { return draft_loaded; }

static void draft_open_and_load(const char *file, uint32_t max_k) {
    if (!file || !file[0] || max_k == 0)
        return;
    uint64_t saved_alloc = allocated, saved_budget = budget;
    budget = 0;
    swap_stage_slot(&draft_slot);
    image = json_object_from_file(file);
    check(image != NULL && number(image, "format") == 2, "invalid draft stage image");
    J *cfg = need(need(image, "manifest"), "config");
    first_layer = 0;
    model_layers = last_layer = number(cfg, "layers");
    hidden_row_bytes = number(cfg, "hidden") * sizeof(float);
    prepare_backend();
    load_stage();

    draft_max_k = max_k;
    draft_snap_bytes = 0;
    J *rec = field(image, "recurrentStates");
    J *all_bufs = need(image, "buffers");
    for (size_t i = 0; rec && i < count(rec); ++i) {
        uint32_t bid = num(item(rec, i));
        draft_snap_bytes += number(item(all_bufs, bid), "size");
    }
    if (draft_snap_bytes > 0 && max_k > 1) {
        draft_ckpt_gpu = yg_buffer(gpu, (max_k - 1) * draft_snap_bytes, 140);
        check(draft_ckpt_gpu != 0, "allocate draft checkpoint buffer");
    }
    reset_state();
    swap_stage_slot(&draft_slot);
    uint64_t draft_bytes = allocated - saved_alloc;
    allocated = saved_alloc;
    budget = saved_budget;
    draft_loaded = 1;
    printf("Loaded resident neural drafter (%s): %.1f MiB, up to %u draft tokens/step\n",
           file, (double)draft_bytes / (1024.0 * 1024.0), max_k);
    fflush(stdout);
}

static void draft_copy_recurrent_locked(uint32_t slot, int to_ckpt) {
    if (!draft_ckpt_gpu || draft_snap_bytes == 0)
        return;
    J *rec = field(image, "recurrentStates");
    if (!rec || count(rec) == 0)
        return;
    J *all_bufs = need(image, "buffers");
    size_t n_ops = count(rec);
    uint32_t *cmd = array(n_ops, 6 * sizeof(uint32_t));
    uint32_t off = slot * draft_snap_bytes;
    for (size_t i = 0; i < n_ops; ++i) {
        uint32_t bid = num(item(rec, i));
        uint32_t sz = number(item(all_bufs, bid), "size");
        uint32_t dev_buf = buffer_id(bid);
        cmd[i * 6 + 0] = 1;
        cmd[i * 6 + 1] = to_ckpt ? dev_buf : draft_ckpt_gpu;
        cmd[i * 6 + 2] = to_ckpt ? draft_ckpt_gpu : dev_buf;
        cmd[i * 6 + 3] = to_ckpt ? 0 : off;
        cmd[i * 6 + 4] = to_ckpt ? off : 0;
        cmd[i * 6 + 5] = sz;
        off += sz;
    }
    double unused = 0;
    check(yg_execute(gpu, cmd, (uint32_t)n_ops, 0, &unused), "draft state copy");
    free(cmd);
}

static void draft_reset_state(void) {
    if (!draft_loaded)
        return;
    swap_stage_slot(&draft_slot);
    reset_state();
    swap_stage_slot(&draft_slot);
    draft_last_m = 0;
}

static void draft_prefill(const uint32_t *ids, uint32_t n) {
    if (!draft_loaded || n == 0)
        return;
    swap_stage_slot(&draft_slot);
    uint32_t lim = field(image, "prefillSingle") ? prefill_max_tile() : 1;
    for (uint32_t i = 0; i < n; i += lim) {
        uint32_t k = (n - i < lim) ? (n - i) : lim;
        submit_step(ids + i, k, 0);
    }
    swap_stage_slot(&draft_slot);
    draft_last_m = 0;
}

static void draft_feed_one(uint32_t tok) {
    if (!draft_loaded)
        return;
    swap_stage_slot(&draft_slot);
    submit_step(&tok, 1, 0);
    swap_stage_slot(&draft_slot);
    draft_last_m = 0;
}

static uint32_t draft_propose_neural(uint32_t confirmed_tok, uint32_t max_m,
                                     int (*stop_fn)(uint32_t), uint32_t *out_drafts) {
    if (!draft_loaded || max_m == 0)
        return 0;
    if (max_m > draft_max_k)
        max_m = draft_max_k;
    swap_stage_slot(&draft_slot);
    uint32_t cap = number(image, "capacity");
    if (position + max_m > cap)
        max_m = (position < cap) ? (cap - position) : 0;
    uint32_t actual_m = 0;
    for (uint32_t j = 0; j < max_m; ++j) {
        uint32_t in_tok = (j == 0) ? confirmed_tok : out_drafts[j - 1];
        submit_step(&in_tok, 1, 1);
        uint32_t d = read_token();
        out_drafts[j] = d;
        actual_m = j + 1;
        if (j + 1 < max_m)
            draft_copy_recurrent_locked(j, 1);
        if (stop_fn && stop_fn(d))
            break;
    }
    swap_stage_slot(&draft_slot);
    draft_last_m = actual_m;
    if (actual_m > 0)
        draft_last_tail_tok = out_drafts[actual_m - 1];
    return actual_m;
}

static void draft_commit_state(uint32_t kept) {
    if (!draft_loaded || draft_last_m == 0)
        return;
    uint32_t m = draft_last_m;
    draft_last_m = 0;
    swap_stage_slot(&draft_slot);
    uint32_t base_pos = position - m;
    if (kept + 1 < m) {
        draft_copy_recurrent_locked(kept, 0);
        position = base_pos + 1 + kept;
    } else if (kept + 1 == m) {
        position = base_pos + m;
    } else {
        submit_step(&draft_last_tail_tok, 1, 0);
    }
    swap_stage_slot(&draft_slot);
}

static void draft_close_stage(void) {
    if (!draft_loaded)
        return;
    if (draft_ckpt_gpu) {
        yg_release_buffer(gpu, draft_ckpt_gpu);
        draft_ckpt_gpu = 0;
    }
    swap_stage_slot(&draft_slot);
    json_object_put(image);
    close_stage();
    swap_stage_slot(&draft_slot);
    draft_loaded = 0;
}

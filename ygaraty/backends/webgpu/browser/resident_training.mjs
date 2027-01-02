// Generated output: resident_training.mjs. Edit this TypeScript source.
// A transaction owns GPU state for H local Tape steps. Only a successful final
// readback can be published by DiLoCoTrainer; device loss/cancellation rolls back.
import { tensor } from './sdk_tensor.mjs';
import { BufferScope, checkedGPU, compileProgram } from './webgpu_kernels.mjs';
import { CONV_OPS, convolutionShapeContract } from './convolution.mjs';
import { RESIDENT_OPS, RESIDENT_TRAINING_WGSL, RESIDENT_CONV_WGSL } from './resident_training_kernels.mjs';
import { WGSL_POINT_OPS, WGSL_CONV_OPS, WGSL_POINT_SHADER, WGSL_MATMUL_SHADER, WGSL_CONV_SHADER } from './training_wgsl_generated.mjs';
import { supportsResidentTraining, supportsF32ResidentTraining, stateReferences, regionShape, residentOp, sameShape } from './resident_training_plan.mjs';
/** Free scratch can be reused after its last encoded reader. Queue ordering
 * protects reuse across submissions; uploads are encoded copies, never writes
 * that could overtake commands still being built on the host. */
class Arena {
    device;
    slots = [];
    free = new Map();
    bytes = 0;
    constructor(device) {
        this.device = device;
    }
    take(shape) {
        const bytes = shape[0] * shape[1] * 8;
        let slot = this.free.get(bytes)?.pop();
        if (!slot) {
            if (bytes > Math.min(this.device.limits.maxBufferSize, this.device.limits.maxStorageBufferBindingSize) || this.bytes + bytes > 256 * 1024 * 1024)
                throw Error('Resident training buffer budget exceeded');
            slot = { buffer: this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }), refs: 0 };
            this.slots.push(slot);
            this.bytes += bytes;
        }
        slot.refs = 1;
        return { slot, shape: [...shape], offset: 0, stride: shape[1] };
    }
    retain(v) { v.slot.refs++; return v; }
    release(v) {
        if (--v.slot.refs < 0)
            throw Error('Resident buffer lifetime error');
        if (!v.slot.refs) {
            const size = v.slot.buffer.size;
            let bucket = this.free.get(size);
            if (!bucket) {
                bucket = [];
                this.free.set(size, bucket);
            }
            bucket.push(v.slot);
        }
    }
    destroy() { for (const s of this.slots)
        s.buffer.destroy(); }
}
const portion = (v, region) => !region ? v : { ...v, shape: regionShape(v.shape, region), offset: v.offset + region[0] * v.stride + region[2] };
const descriptor = (v) => [v.shape[0], v.shape[1], v.offset, v.stride];
const stateViews = (m) => [...Object.values(m.m), ...Object.values(m.v)];
class FlatArenaAllocator {
    cursor = 0;
    free = new Map();
    take(shape) {
        const size = shape[0] * shape[1];
        const aligned = (size + 15) & ~15;
        let slot = this.free.get(aligned)?.pop();
        if (!slot) {
            slot = { offset: this.cursor, size: aligned, refs: 0 };
            this.cursor += aligned;
        }
        slot.refs = 1;
        return { slot, shape: [...shape], offset: slot.offset, stride: shape[1] };
    }
    takeFresh(shape) {
        const size = shape[0] * shape[1];
        const aligned = (size + 15) & ~15;
        const slot = { offset: this.cursor, size: aligned, refs: 2 };
        this.cursor += aligned;
        return { slot, shape: [...shape], offset: slot.offset, stride: shape[1] };
    }
    retain(v) { v.slot.refs++; return v; }
    release(v) {
        if (--v.slot.refs < 0)
            throw Error('F32 arena refcount underflow');
        if (!v.slot.refs) {
            let bucket = this.free.get(v.slot.size);
            if (!bucket) {
                bucket = [];
                this.free.set(v.slot.size, bucket);
            }
            bucket.push(v.slot);
        }
    }
}
const arenaPortion = (v, region) => !region ? v : { ...v, shape: regionShape(v.shape, region), offset: v.offset + region[0] * v.stride + region[2] };
function grid2D(total, wgSize) {
    const groups = Math.max(1, Math.ceil(total / wgSize));
    if (groups <= 65535)
        return { gx: groups, gy: 1, stride: groups * wgSize };
    const gx = 65535, gy = Math.ceil(groups / gx);
    return { gx, gy, stride: gx * wgSize };
}
/** Single-source f32 arena WebGPU executor covering all 37 point + 8 conv ops (Llama, Causal LM, EncDec, ConvNet, MLP). */
async function residentTrainingF32GPU(device, request) {
    if (!device || !supportsF32ResidentTraining(request))
        return null;
    request.signal?.throwIfAborted();
    const alloc = new FlatArenaAllocator();
    const zero = alloc.takeFresh([1, 1]);
    const initUploads = [];
    const targetsList = [];
    const dispatches = [];
    const scheduleUpload = (t) => {
        const v = alloc.takeFresh(t.shape);
        initUploads.push({ offset: v.offset, data: Float32Array.from(t.data) });
        return v;
    };
    let wViews = Object.fromEntries(Object.entries(request.weights).map(([n, t]) => [n, scheduleUpload(t)]));
    let mViews = {
        m: Object.fromEntries(Object.entries(request.moments.m).map(([n, t]) => [n, scheduleUpload(t)])),
        v: Object.fromEntries(Object.entries(request.moments.v).map(([n, t]) => [n, scheduleUpload(t)])),
    };
    const lossViews = [];
    let matmulCount = 0;
    const emitPoint = (opCode, args, dest, attrs = {}, targetsOffset = 0) => {
        const [a = zero, b = zero, c = zero] = args;
        const total = dest.shape[0] * dest.shape[1];
        const { gx, gy, stride } = grid2D(total, 64);
        const buf = new ArrayBuffer(128), u = new Uint32Array(buf), f = new Float32Array(buf);
        u[0] = dest.shape[0];
        u[1] = dest.shape[1];
        u[2] = a.shape[1];
        u[3] = opCode;
        u.set([a.shape[0], a.shape[1], a.offset, a.stride], 4);
        u.set([b.shape[0], b.shape[1], b.offset, b.stride], 8);
        u.set([c.shape[0], c.shape[1], c.offset, c.stride], 12);
        u.set([dest.shape[0], dest.shape[1], dest.offset, dest.stride], 16);
        const p0 = Number(opCode === 3 ? attrs.factor ?? 0 : opCode === 16 ? attrs.clip_norm ?? 0 : (opCode === 14 || opCode === 15) ? attrs.label_smoothing ?? 0 : (opCode === 25 || opCode === 26 || opCode === 28 || opCode === 29 || opCode === 30) ? attrs.scale ?? 0 : opCode === 27 ? attrs.prob ?? 0 : (opCode === 35 || opCode === 36) ? attrs.theta ?? 10000 : attrs.learning_rate ?? 0);
        const b1 = Number(attrs.beta1 ?? 0), b2 = Number(attrs.beta2 ?? 0), stepNum = Number(attrs.step ?? 1);
        f[20] = p0;
        f[21] = opCode === 13 ? Number(attrs.weight_decay ?? 0) : b1;
        f[22] = b2;
        f[23] = Number(attrs.epsilon ?? 0);
        f[24] = b1 ? 1 - b1 ** stepNum : 1;
        f[25] = b2 ? 1 - b2 ** stepNum : 1;
        const tArr = attrs.targets;
        const ignoreRaw = (opCode === 28 || opCode === 29 || opCode === 30) ? (attrs.kv_seq_len ?? attrs.src_seq_len) : attrs.ignore_index;
        const ignoreU32 = ignoreRaw == null ? 0xffffffff : (Number(ignoreRaw) >>> 0);
        const countVal = Number(attrs.tag ?? attrs.seq_len ?? attrs.count ?? (tArr ? tArr.filter(x => x !== ignoreRaw).length : 0)) >>> 0;
        const auxIdx = Number(attrs.seed ?? attrs.head_dim ?? attrs.index ?? 0) >>> 0;
        u[26] = countVal;
        u[27] = ignoreU32;
        u[28] = targetsOffset >>> 0;
        u[29] = auxIdx;
        u[30] = stride >>> 0;
        u[31] = 0;
        dispatches.push({ kind: 'point', dims: new Uint8Array(buf), gx, gy });
    };
    const compact = (v) => {
        if (v.offset === v.slot.offset && v.stride === v.shape[1])
            return alloc.retain(v);
        const out = alloc.take(v.shape);
        emitPoint(0, [v], out);
        return out;
    };
    for (const { plan, constants } of request.steps) {
        const refs = stateReferences(plan);
        const values = new Map();
        for (const [id, t] of Object.entries(constants))
            values.set(id, scheduleUpload(t));
        for (const [n, id] of Object.entries(plan.parameters))
            values.set(id, alloc.retain(wViews[n]));
        for (const kind of ['m', 'v'])
            for (const [n, id] of Object.entries(refs[kind]))
                values.set(id, alloc.retain(mViews[kind][n]));
        const keep = new Set([plan.loss, ...Object.values(plan.updates)]);
        const remaining = new Map();
        for (const t of plan.tasks)
            for (const id of new Set(t.inputs.map(r => r.value)))
                remaining.set(id, (remaining.get(id) || 0) + 1);
        for (const t of plan.tasks) {
            const args = t.inputs.map(r => arenaPortion(values.get(r.value), r.region));
            let out;
            if ((t.op === 'assemble' || t.op === 'add_many') && args.length === 1 && sameShape(args[0].shape, t.shape)) {
                out = alloc.retain(args[0]);
            }
            else if (t.op === 'assemble') {
                out = alloc.take(t.shape);
                const blocks = t.attrs.blocks;
                args.forEach((v, i) => emitPoint(0, [v], arenaPortion(out, blocks[i])));
            }
            else if (t.op === 'concat_columns') {
                out = alloc.take(t.shape);
                let colOff = 0;
                for (const v of args) {
                    const w = v.shape[1];
                    emitPoint(0, [v], arenaPortion(out, [0, t.shape[0], colOff, colOff + w]));
                    colOff += w;
                }
            }
            else if (t.op === 'slice_columns') {
                out = alloc.take(t.shape);
                const st = Number(t.attrs.start), wd = Number(t.attrs.width);
                emitPoint(0, [arenaPortion(args[0], [0, t.shape[0], st, st + wd])], out);
            }
            else if (t.op === 'slice_backward') {
                out = alloc.take(t.shape);
                const st = Number(t.attrs.start), wd = Number(t.attrs.width);
                emitPoint(0, [zero], out);
                emitPoint(0, [args[0]], arenaPortion(out, [0, t.shape[0], st, st + wd]));
            }
            else if (t.op === 'add_many') {
                out = alloc.retain(args[0]);
                for (const arg of args.slice(1)) {
                    const nxt = alloc.take(t.shape);
                    emitPoint(1, [out, arg], nxt);
                    alloc.release(out);
                    out = nxt;
                }
            }
            else if (t.op === 'matmul') {
                out = alloc.take(t.shape);
                const buf = new ArrayBuffer(128), u = new Uint32Array(buf);
                u[0] = t.shape[0];
                u[1] = t.shape[1];
                u[2] = args[0].shape[1];
                u[3] = 0;
                u.set([args[0].shape[0], args[0].shape[1], args[0].offset, args[0].stride], 4);
                u.set([args[1].shape[0], args[1].shape[1], args[1].offset, args[1].stride], 8);
                u.set([0, 0, 0, 0], 12);
                u.set([out.shape[0], out.shape[1], out.offset, out.stride], 16);
                dispatches.push({ kind: 'matmul', dims: new Uint8Array(buf), gx: Math.ceil(t.shape[1] / 16), gy: Math.ceil(t.shape[0] / 16) });
                matmulCount++;
            }
            else if (t.op in WGSL_CONV_OPS) {
                out = alloc.take(t.shape);
                const packed = args.map(compact);
                const a = t.attrs, total = t.shape[0] * t.shape[1];
                const { gx, gy, stride } = grid2D(total, 64);
                const buf = new ArrayBuffer(64), u = new Uint32Array(buf);
                u[0] = Number(a.batch);
                u[1] = Number(a.in_channels);
                u[2] = Number(a.height);
                u[3] = Number(a.width);
                u[4] = Number(a.out_channels ?? a.in_channels);
                u[5] = Number(a.kernel ?? 3);
                u[6] = WGSL_CONV_OPS[t.op];
                u[7] = total;
                u[8] = packed[0].offset;
                u[9] = (packed[1] ?? zero).offset;
                u[10] = (packed[2] ?? zero).offset;
                u[11] = out.offset;
                u[12] = stride >>> 0;
                dispatches.push({ kind: 'conv', dims: new Uint8Array(buf), gx, gy });
                packed.forEach(v => alloc.release(v));
            }
            else {
                out = alloc.take(t.shape);
                const code = WGSL_POINT_OPS[t.op];
                let tOff = (code === 28 || code === 29 || code === 30) ? 0xffffffff : 0;
                if (Array.isArray(t.attrs.targets)) {
                    tOff = targetsList.length;
                    for (const x of t.attrs.targets)
                        targetsList.push(x >>> 0);
                }
                else if (Array.isArray(t.attrs.ids)) {
                    tOff = targetsList.length;
                    for (const x of t.attrs.ids)
                        targetsList.push(x >>> 0);
                }
                else if (Array.isArray(t.attrs.src_ids)) {
                    tOff = targetsList.length;
                    for (const x of t.attrs.src_ids)
                        targetsList.push(x >>> 0);
                }
                emitPoint(code, args, out, t.attrs, tOff);
            }
            values.set(t.id, out);
            for (const id of new Set(t.inputs.map(r => r.value))) {
                remaining.set(id, remaining.get(id) - 1);
                if (!remaining.get(id) && !keep.has(id)) {
                    alloc.release(values.get(id));
                    values.delete(id);
                }
            }
            if (!remaining.get(t.id) && !keep.has(t.id)) {
                alloc.release(out);
                values.delete(t.id);
            }
        }
        lossViews.push(alloc.retain(values.get(plan.loss)));
        const nextW = Object.fromEntries(Object.entries(plan.parameters).map(([n, id]) => [n, alloc.retain(values.get(plan.updates[id]))]));
        const nextM = {
            m: Object.fromEntries(Object.entries(refs.m).map(([n, id]) => [n, alloc.retain(values.get(plan.updates[id]))])),
            v: Object.fromEntries(Object.entries(refs.v).map(([n, id]) => [n, alloc.retain(values.get(plan.updates[id]))])),
        };
        for (const v of [...Object.values(wViews), ...Object.values(mViews.m), ...Object.values(mViews.v)])
            alloc.release(v);
        for (const v of values.values())
            alloc.release(v);
        wViews = nextW;
        mViews = nextM;
    }
    const arenaBytes = Math.max(16, alloc.cursor * 4);
    const maxBuf = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize, 512 * 1024 * 1024);
    if (arenaBytes > maxBuf)
        return null;
    return checkedGPU(device, async () => {
        const scope = new BufferScope(device);
        const stats = { cpu_tasks: 0, gpu_tasks: dispatches.length, matmul_tasks: matmulCount, resident_rounds: 1, gpu_submissions: 0, readbacks: 0, uploaded_bytes: 0, downloaded_bytes: 0 };
        try {
            const [pointPipe, matmulPipe, convPipe] = await Promise.all([
                compileProgram(device, WGSL_POINT_SHADER, ['point_f32'], ['storage', 'uniform', 'storage', 'read-only-storage']),
                compileProgram(device, WGSL_MATMUL_SHADER, ['matmul_f32'], ['storage', 'uniform', 'storage']),
                compileProgram(device, WGSL_CONV_SHADER, ['conv_f32'], ['storage', 'uniform', 'storage']),
            ]);
            const hostArena = new Float32Array(alloc.cursor);
            for (const u of initUploads)
                hostArena.set(u.data, u.offset);
            const arenaBuf = scope.upload(hostArena, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
            stats.uploaded_bytes += hostArena.byteLength;
            const targetsArr = new Uint32Array(Math.max(1, targetsList.length));
            if (targetsList.length)
                targetsArr.set(targetsList);
            const targetsBuf = scope.upload(targetsArr, GPUBufferUsage.STORAGE);
            stats.uploaded_bytes += targetsArr.byteLength;
            const faultBuf = scope.empty(4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
            const uniformBytes = Math.max(256, dispatches.length * 256);
            const uniformBuf = device.createBuffer({ size: uniformBytes, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
            scope.buffers.push(uniformBuf);
            const uView = new Uint8Array(uniformBuf.getMappedRange());
            dispatches.forEach((d, i) => uView.set(d.dims, i * 256));
            uniformBuf.unmap();
            const encoder = device.createCommandEncoder();
            const pass = encoder.beginComputePass();
            dispatches.forEach((d, i) => {
                const uBind = { buffer: uniformBuf, offset: i * 256, size: d.dims.byteLength };
                const pipe = d.kind === 'point' ? pointPipe[0] : d.kind === 'matmul' ? matmulPipe[0] : convPipe[0];
                const entries = d.kind === 'point'
                    ? [{ binding: 0, resource: { buffer: arenaBuf } }, { binding: 1, resource: uBind }, { binding: 2, resource: { buffer: faultBuf } }, { binding: 3, resource: { buffer: targetsBuf } }]
                    : [{ binding: 0, resource: { buffer: arenaBuf } }, { binding: 1, resource: uBind }, { binding: 2, resource: { buffer: faultBuf } }];
                pass.setPipeline(pipe);
                pass.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }));
                pass.dispatchWorkgroups(d.gx, d.gy);
            });
            pass.end();
            const outViews = [...Object.values(wViews), ...Object.values(mViews.m), ...Object.values(mViews.v), ...lossViews];
            const totalFloats = outViews.reduce((s, v) => s + v.shape[0] * v.shape[1], 0);
            const readBytes = totalFloats * 4 + 4;
            const readBuf = scope.empty(readBytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
            let dstOff = 0;
            for (const v of outViews) {
                for (let r = 0; r < v.shape[0]; r++) {
                    encoder.copyBufferToBuffer(arenaBuf, (v.offset + r * v.stride) * 4, readBuf, dstOff + r * v.shape[1] * 4, v.shape[1] * 4);
                }
                dstOff += v.shape[0] * v.shape[1] * 4;
            }
            encoder.copyBufferToBuffer(faultBuf, 0, readBuf, readBytes - 4, 4);
            device.queue.submit([encoder.finish()]);
            stats.gpu_submissions++;
            stats.readbacks++;
            stats.downloaded_bytes = readBytes;
            await readBuf.mapAsync(GPUMapMode.READ);
            try {
                request.signal?.throwIfAborted();
                const mem = readBuf.getMappedRange();
                if (new DataView(mem).getUint32(readBytes - 4, true))
                    throw Error('Nonfinite resident training intermediate');
                const raw = new Float32Array(mem, 0, totalFloats);
                let idx = 0;
                const unpack = (shape) => {
                    const len = shape[0] * shape[1], data = new Float64Array(len);
                    for (let j = 0; j < len; j++)
                        data[j] = raw[idx++];
                    if (!data.every(Number.isFinite))
                        throw Error('Nonfinite resident training output');
                    return tensor(shape, data);
                };
                const finalWeights = Object.fromEntries(Object.entries(wViews).map(([n, v]) => [n, unpack(v.shape)]));
                const finalMoments = {
                    m: Object.fromEntries(Object.entries(mViews.m).map(([n, v]) => [n, unpack(v.shape)])),
                    v: Object.fromEntries(Object.entries(mViews.v).map(([n, v]) => [n, unpack(v.shape)])),
                };
                const losses = lossViews.map(v => unpack(v.shape).data[0]);
                stats.gpu_buffer_bytes = scope.buffers.reduce((n, b) => n + b.size, 0);
                return { weights: finalWeights, moments: finalMoments, losses, stats };
            }
            finally {
                readBuf.unmap();
            }
        }
        finally {
            await device.queue.onSubmittedWorkDone().catch(() => { });
            scope.destroy();
        }
    });
}
export async function residentTrainingGPU(device, request, arithmetic) {
    if (arithmetic === 'compensated' && supportsResidentTraining(request)) {
        return residentTrainingCompensatedGPU(device, request);
    }
    return residentTrainingF32GPU(device, request);
}
async function residentTrainingCompensatedGPU(device, request) {
    request.signal?.throwIfAborted();
    return checkedGPU(device, async () => {
        const arena = new Arena(device), scope = new BufferScope(device);
        const stats = { cpu_tasks: 0, gpu_tasks: 0, matmul_tasks: 0, resident_rounds: 1, gpu_submissions: 0, readbacks: 0, uploaded_bytes: 0, downloaded_bytes: 0 };
        try {
            const [generic, conv] = await Promise.all([
                compileProgram(device, RESIDENT_TRAINING_WGSL, ['point', 'matmul'], ['read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'uniform', 'storage', 'read-only-storage']),
                compileProgram(device, RESIDENT_CONV_WGSL, ['main'], ['read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'uniform', 'storage']),
            ]);
            const zero = arena.take([1, 1]);
            const fault = scope.empty(4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
            const lossBuffer = scope.empty(request.steps.length * 8, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
            let weights = {}, moments = { m: {}, v: {} };
            for (let step = 0; step < request.steps.length; step++) {
                request.signal?.throwIfAborted();
                const { plan, constants } = request.steps[step], refs = stateReferences(plan);
                const encoder = device.createCommandEncoder();
                const upload = (value) => {
                    const v = arena.take(value.shape), packed = new Float32Array(value.data.length * 2);
                    value.data.forEach((x, i) => { packed[2 * i] = x; packed[2 * i + 1] = x - packed[2 * i]; });
                    const staging = scope.upload(packed, GPUBufferUsage.COPY_SRC);
                    encoder.copyBufferToBuffer(staging, 0, v.slot.buffer, 0, packed.byteLength);
                    stats.uploaded_bytes += packed.byteLength;
                    return v;
                };
                if (step === 0) {
                    weights = Object.fromEntries(Object.entries(request.weights).map(([n, v]) => [n, upload(v)]));
                    for (const kind of ['m', 'v'])
                        moments[kind] = Object.fromEntries(Object.entries(request.moments[kind]).map(([n, v]) => [n, upload(v)]));
                }
                const values = new Map();
                for (const [id, value] of Object.entries(constants))
                    values.set(id, upload(value));
                for (const [name, id] of Object.entries(plan.parameters))
                    values.set(id, arena.retain(weights[name]));
                for (const kind of ['m', 'v'])
                    for (const [name, id] of Object.entries(refs[kind]))
                        values.set(id, arena.retain(moments[kind][name]));
                const keep = new Set([plan.loss, ...Object.values(plan.updates)]);
                const remaining = new Map();
                for (const t of plan.tasks)
                    for (const id of new Set(t.inputs.map(r => r.value)))
                        remaining.set(id, (remaining.get(id) || 0) + 1);
                const get = (id) => { const v = values.get(id); if (!v)
                    throw Error(`Missing resident value: ${id}`); return v; };
                const count = plan.tasks.reduce((n, t) => n + 5 + t.inputs.length, 0);
                const uniforms = device.createBuffer({ size: count * 256, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
                scope.buffers.push(uniforms);
                const uniformBytes = new Uint8Array(uniforms.getMappedRange());
                let cursor = 0;
                const uniform = (data) => {
                    if (cursor + 256 > uniformBytes.length)
                        throw Error('Resident uniform budget exceeded');
                    uniformBytes.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), cursor);
                    const binding = { buffer: uniforms, offset: cursor, size: data.byteLength };
                    cursor += 256;
                    return binding;
                };
                const pass = encoder.beginComputePass();
                const dispatch = (op, args, output, attrs = {}, labels = zero.slot.buffer) => {
                    const buffer = new ArrayBuffer(144), u = new Uint32Array(buffer), f = new Float32Array(buffer);
                    const [a = zero, b = zero, c = zero] = args;
                    u.set([output.shape[0], output.shape[1], a.shape[1], 0]);
                    u.set(descriptor(a), 4);
                    u.set(descriptor(b), 8);
                    u.set(descriptor(c), 12);
                    const parameter = (index, x) => { f[index] = x; f[index + 1] = x - f[index]; };
                    parameter(16, Number(op === 'scale' ? attrs.factor : op === 'clip_gradient' ? attrs.clip_norm : op === 'cross_entropy' || op === 'ce_backward' ? attrs.label_smoothing ?? 0 : attrs.learning_rate ?? 0));
                    parameter(18, Number(attrs.beta1 ?? 0));
                    parameter(20, Number(attrs.beta2 ?? 0));
                    parameter(22, Number(attrs.epsilon ?? 0));
                    parameter(24, 1 - Number(attrs.beta1 ?? 0) ** Number(attrs.step ?? 1));
                    parameter(26, 1 - Number(attrs.beta2 ?? 0) ** Number(attrs.step ?? 1));
                    const targets = attrs.targets;
                    u.set([RESIDENT_OPS.indexOf(op), Number(attrs.count ?? targets?.filter(x => x !== attrs.ignore_index).length ?? 0), Number(attrs.ignore_index ?? 0xffffffff), 0], 28);
                    u.set(descriptor(output), 32);
                    const pipeline = generic[op === 'matmul' ? 1 : 0];
                    const resources = [a.slot.buffer, b.slot.buffer, c.slot.buffer, output.slot.buffer].map(buffer => ({ buffer }));
                    resources.push(uniform(new Uint8Array(buffer)), { buffer: fault }, { buffer: labels });
                    const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: resources.map((resource, binding) => ({ binding, resource })) });
                    pass.setPipeline(pipeline);
                    pass.setBindGroup(0, bind);
                    if (op === 'matmul') {
                        pass.dispatchWorkgroups(Math.ceil(output.shape[1] / 8), Math.ceil(output.shape[0] / 8));
                        stats.matmul_tasks++;
                    }
                    else
                        pass.dispatchWorkgroups(Math.ceil(output.shape[0] * output.shape[1] / 64));
                    stats.gpu_tasks++;
                };
                const compact = (v) => {
                    if (v.offset === 0 && v.stride === v.shape[1])
                        return arena.retain(v);
                    const result = arena.take(v.shape);
                    dispatch('copy', [v], result);
                    return result;
                };
                for (const task of plan.tasks) {
                    const args = task.inputs.map(r => portion(get(r.value), r.region));
                    let output;
                    if ((task.op === 'assemble' || task.op === 'add_many') && args.length === 1 && sameShape(args[0].shape, task.shape))
                        output = arena.retain(args[0]);
                    else if (task.op === 'assemble') {
                        output = arena.take(task.shape);
                        const blocks = task.attrs.blocks;
                        args.forEach((v, i) => dispatch('copy', [v], portion(output, blocks[i])));
                    }
                    else if (task.op === 'add_many') {
                        output = arena.retain(args[0]);
                        for (const arg of args.slice(1)) {
                            const next = arena.take(task.shape);
                            dispatch('add', [output, arg], next);
                            arena.release(output);
                            output = next;
                        }
                    }
                    else if (CONV_OPS.includes(task.op)) {
                        output = arena.take(task.shape);
                        const packed = args.map(compact), dims = convolutionShapeContract(task.op, task.attrs, args.map(v => v.shape), task.shape);
                        const resources = [0, 1, 2].map(i => ({ buffer: (packed[i] ?? zero).slot.buffer }));
                        resources.push({ buffer: output.slot.buffer }, uniform(new Uint32Array(dims)), { buffer: fault });
                        const pipeline = conv[0], bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: resources.map((resource, binding) => ({ binding, resource })) });
                        pass.setPipeline(pipeline);
                        pass.setBindGroup(0, bind);
                        pass.dispatchWorkgroups(Math.ceil(dims[7] / 64));
                        stats.gpu_tasks++;
                        packed.forEach(v => arena.release(v));
                    }
                    else {
                        output = arena.take(task.shape);
                        const targets = task.attrs.targets;
                        const labels = targets ? scope.upload(new Uint32Array(targets), GPUBufferUsage.STORAGE) : zero.slot.buffer;
                        if (targets)
                            stats.uploaded_bytes += targets.length * 4;
                        dispatch(residentOp(task.op), args, output, task.attrs, labels);
                    }
                    values.set(task.id, output);
                    for (const id of new Set(task.inputs.map(r => r.value))) {
                        remaining.set(id, remaining.get(id) - 1);
                        if (!remaining.get(id) && !keep.has(id)) {
                            arena.release(get(id));
                            values.delete(id);
                        }
                    }
                    if (!remaining.get(task.id) && !keep.has(task.id)) {
                        arena.release(output);
                        values.delete(task.id);
                    }
                }
                pass.end();
                uniforms.unmap();
                const loss = get(plan.loss);
                encoder.copyBufferToBuffer(loss.slot.buffer, loss.offset * 8, lossBuffer, step * 8, 8);
                const nextWeights = Object.fromEntries(Object.entries(plan.parameters).map(([name, id]) => [name, arena.retain(get(plan.updates[id]))]));
                const nextMoments = { m: {}, v: {} };
                for (const kind of ['m', 'v'])
                    nextMoments[kind] = Object.fromEntries(Object.entries(refs[kind]).map(([name, id]) => [name, arena.retain(get(plan.updates[id]))]));
                for (const v of [...Object.values(weights), ...stateViews(moments)])
                    arena.release(v);
                for (const v of values.values())
                    arena.release(v);
                weights = nextWeights;
                moments = nextMoments;
                device.queue.submit([encoder.finish()]);
                stats.gpu_submissions++;
                // Yield to heartbeat/cancellation handlers, without a device synchronization.
                await new Promise(resolve => setTimeout(resolve, 0));
            }
            request.signal?.throwIfAborted();
            const outputs = [...Object.values(weights), ...stateViews(moments)];
            const bytes = outputs.reduce((n, v) => n + v.shape[0] * v.shape[1] * 8, 0) + request.steps.length * 8 + 4;
            const read = scope.empty(bytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ), encoder = device.createCommandEncoder();
            let offset = 0;
            for (const v of outputs) {
                for (let row = 0; row < v.shape[0]; row++)
                    encoder.copyBufferToBuffer(v.slot.buffer, (v.offset + row * v.stride) * 8, read, offset + row * v.shape[1] * 8, v.shape[1] * 8);
                offset += v.shape[0] * v.shape[1] * 8;
            }
            encoder.copyBufferToBuffer(lossBuffer, 0, read, offset, request.steps.length * 8);
            encoder.copyBufferToBuffer(fault, 0, read, bytes - 4, 4);
            device.queue.submit([encoder.finish()]);
            stats.gpu_submissions++;
            stats.readbacks++;
            stats.downloaded_bytes = bytes;
            await read.mapAsync(GPUMapMode.READ);
            try {
                request.signal?.throwIfAborted();
                const memory = read.getMappedRange();
                if (new DataView(memory).getUint32(bytes - 4, true))
                    throw Error('Nonfinite resident training intermediate');
                const raw = new Float32Array(memory, 0, (bytes - 4) / 4);
                let index = 0;
                const unpack = (shape) => {
                    const data = new Float64Array(shape[0] * shape[1]);
                    for (let i = 0; i < data.length; i++) {
                        data[i] = raw[index] + raw[index + 1];
                        index += 2;
                    }
                    if (!data.every(Number.isFinite))
                        throw Error('Nonfinite resident training output');
                    return tensor(shape, data);
                };
                const finalWeights = Object.fromEntries(Object.entries(weights).map(([name, v]) => [name, unpack(v.shape)]));
                const finalMoments = { m: {}, v: {} };
                for (const kind of ['m', 'v'])
                    finalMoments[kind] = Object.fromEntries(Object.entries(moments[kind]).map(([name, v]) => [name, unpack(v.shape)]));
                const losses = Array.from(unpack([1, request.steps.length]).data);
                stats.gpu_buffer_bytes = arena.bytes + scope.buffers.reduce((n, b) => n + b.size, 0);
                return { weights: finalWeights, moments: finalMoments, losses, stats };
            }
            finally {
                read.unmap();
            }
        }
        finally {
            await device.queue.onSubmittedWorkDone().catch(() => { });
            arena.destroy();
            scope.destroy();
        }
    });
}

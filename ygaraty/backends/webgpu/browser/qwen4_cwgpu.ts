// Experimental Qwen4 executor: TypeScript scheduling, Ygaraty C/wgpu command batches.
// This is not a standalone C contributor. Only a trusted, locally built library is loaded.
import { Gpu } from "./qwen35_gpu.mjs";
type BufferBinding = GPUBuffer | GPUBufferBinding;

const ABI = {
  yg_open: { parameters: [], result: "pointer" },
  yg_close: { parameters: ["pointer"], result: "void" },
  yg_name: { parameters: ["pointer", "buffer"], result: "void" },
  yg_limits: { parameters: ["pointer", "buffer"], result: "void" },
  yg_buffer: { parameters: ["pointer", "u32", "u32"], result: "u32" },
  yg_release_buffer: { parameters: ["pointer", "u32"], result: "void" },
  yg_write: {
    parameters: ["pointer", "u32", "u32", "buffer", "u32"],
    result: "i32",
  },
  yg_pipeline: { parameters: ["pointer", "buffer", "u32"], result: "u32" },
  yg_bind: { parameters: ["pointer", "u32", "buffer", "u32"], result: "u32" },
  yg_release_bind: { parameters: ["pointer", "u32"], result: "void" },
  yg_execute: {
    parameters: ["pointer", "buffer", "u32", "i32", "buffer"],
    result: "i32",
  },
  yg_map: { parameters: ["pointer", "u32", "buffer", "u32"], result: "i32" },
  yg_map_handoff: {
    parameters: ["pointer", "u32", "buffer", "u32"],
    result: "i32",
    optional: true,
  },
  yg_wait: { parameters: ["pointer"], result: "i32" },
} as const;

function check(ok: unknown, what: string): asserts ok {
  if (!ok) throw Error(`C/wgpu: ${what}`);
}
function integer(n: number, label: string) {
  check(Number.isSafeInteger(n) && n >= 0 && n <= 0xffffffff, label);
  return n;
}

export function createCwgpu(
  path: string,
  profileHost = false,
) {
  const timing = {
    bufferMs: 0,
    writeMs: 0,
    bindMs: 0,
    pipelineMs: 0,
    writes: 0,
    binds: 0,
  };
  const library = Deno.dlopen(path, ABI), api = library.symbols;
  const context = api.yg_open();
  if (!context) {
    library.close();
    throw Error("C/wgpu: no hardware GPU");
  }
  let closed = false;
  const handles = new WeakMap<GPUBuffer, number>();
  const name = new Uint8Array(256), limits = new BigUint64Array(6);
  api.yg_name(context, name);
  api.yg_limits(context, limits);
  const id = (buffer: GPUBuffer) => {
    check(!closed, "executor closed");
    const n = handles.get(buffer);
    check(n, "foreign or released buffer");
    return n;
  };
  const wait = () =>
    check(!closed && api.yg_wait(context), "GPU completion failed");
  const device = {
    features: new Set<string>(),
    limits: {
      maxBufferSize: Number(limits[0]),
      maxStorageBufferBindingSize: Number(limits[1]),
    },
    createBuffer({ size, usage }: { size: number; usage: number }) {
      check(!closed, "executor closed");
      integer(size, "buffer size");
      check(
        size > 0 && size <= Number(limits[0]),
        "buffer exceeds device limit",
      );
      const started = profileHost ? performance.now() : 0;
      const handle = api.yg_buffer(context, size, usage);
      if (profileHost) timing.bufferMs += performance.now() - started;
      check(handle, "allocation failed");
      const buffer = {
        size,
        usage,
        destroy() {
          if (!closed && handles.has(buffer as GPUBuffer)) {
            api.yg_release_buffer(context, handle);
            handles.delete(buffer as GPUBuffer);
          }
        },
      } as GPUBuffer;
      handles.set(buffer, handle);
      return buffer;
    },
    queue: {
      writeBuffer(
        buffer: GPUBuffer,
        offset: number,
        source: ArrayBuffer | ArrayBufferView<ArrayBuffer>,
        dataOffset = 0,
        size?: number,
      ) {
        const view = ArrayBuffer.isView(source);
        const unit = view && "BYTES_PER_ELEMENT" in source
          ? Number(source.BYTES_PER_ELEMENT)
          : 1;
        const start = integer(dataOffset * unit, "source offset");
        const bytes = size === undefined
          ? source.byteLength - start
          : size * unit;
        integer(bytes, "write size");
        integer(offset, "write offset");
        check(
          start + bytes <= source.byteLength && offset + bytes <= buffer.size,
          "write bounds",
        );
        const data = new Uint8Array(
          view ? source.buffer : source,
          (view ? source.byteOffset : 0) + start,
          bytes,
        );
        const started = profileHost ? performance.now() : 0;
        check(
          api.yg_write(context, id(buffer), offset, data, bytes),
          "upload failed",
        );
        if (profileHost) {
          timing.writeMs += performance.now() - started;
          timing.writes++;
        }
      },
      submit(commands: unknown[]) {
        check(!commands.length, "unsupported raw submission");
        check(
          api.yg_execute(
            context,
            new Uint32Array(0),
            0,
            0,
            new Float64Array(1),
          ),
          "upload flush failed",
        );
      },
      async onSubmittedWorkDone() {
        wait();
      },
    },
    destroy() {
      if (!closed) {
        api.yg_close(context);
        closed = true;
        library.close();
      }
    },
  };
  class NativeGpu extends Gpu {
    private commands: number[] | null = null;
    private groups: number[] = [];
    private nativePipelines = new Map<string, number>();
    private pool?: GPUBuffer;
    private words = new ArrayBuffer(4096 * 256);
    private used = 0;
    // Immutable bindings avoid overwriting the uniform buffer while earlier
    // submissions are reading it. Bound the cache for long-lived sessions.
    private constants?: GPUBuffer;
    private readonly constantBindings = new Map<string, GPUBufferBinding>();
    private readonly constantWords = new Uint32Array(4096 * 64);
    private uploadedConstants = 0;
    override begin() {
      check(!this.commands, "nested submission");
      check(
        !this.profiling,
        "intrusive profiling is not supported by this executor",
      );
      this.pool ??= device.createBuffer({
        size: this.words.byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.commands = [];
      this.groups = [];
      this.used = 0;
    }
    override uniform(
      values: readonly (readonly [string, number])[],
    ): GPUBufferBinding {
      check(this.commands && this.pool, "uniform outside submission");
      const bytes = Math.ceil(values.length / 4) * 16;
      check(
        bytes <= 256 && this.used + 256 <= this.words.byteLength,
        "uniform capacity exceeded",
      );
      const offset = this.used;

      const u = new Uint32Array(this.words, offset, bytes / 4),
        f = new Float32Array(this.words, offset, bytes / 4);
      u.fill(0);
      values.forEach(([kind, value], i) => {
        if (kind === "f") f[i] = value;
        else u[i] = value;
      });
      const key = u.join(",");
      const cached = this.constantBindings.get(key);
      if (cached) return cached;
      const slot = this.constantBindings.size;
      if ((slot + 1) * 64 <= this.constantWords.length) {
        this.constants ??= device.createBuffer({
          size: this.constantWords.byteLength,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.constantWords.set(u, slot * 64);
        const binding = {
          buffer: this.constants,
          offset: slot * 256,
          size: bytes,
        };
        this.constantBindings.set(key, binding);
        return binding;
      }
      this.used += 256;
      return { buffer: this.pool, offset, size: bytes };
    }
    override dispatch(
      _name: string,
      code: string,
      buffers: readonly BufferBinding[],
      groups: readonly number[],
    ) {
      check(this.commands && groups.length === 3, "invalid dispatch");
      let pipeline = this.nativePipelines.get(code);
      if (!pipeline) {
        const source = new TextEncoder().encode(code);
        const started = profileHost ? performance.now() : 0;
        pipeline = api.yg_pipeline(context, source, source.length);
        if (profileHost) timing.pipelineMs += performance.now() - started;
        check(pipeline, "shader compilation failed");
        this.nativePipelines.set(code, pipeline);
      }
      const triples: number[] = [];
      for (const binding of buffers) {
        const buffer = "buffer" in binding ? binding.buffer : binding;
        const offset = "buffer" in binding ? binding.offset ?? 0 : 0;
        const size = "buffer" in binding
          ? binding.size ?? buffer.size - offset
          : buffer.size;
        integer(offset, "binding offset");
        integer(size, "binding size");
        check(size > 0 && offset + size <= buffer.size, "binding bounds");
        triples.push(id(buffer), offset, size);
      }
      const started = profileHost ? performance.now() : 0;
      const group = api.yg_bind(
        context,
        pipeline,
        new Uint32Array(triples),
        buffers.length,
      );
      if (profileHost) {
        timing.bindMs += performance.now() - started;
        timing.binds++;
      }
      check(group, "binding failed");
      this.groups.push(group);
      this.commands.push(
        0,
        group,
        ...groups.map((n) => integer(n, "workgroup count")),
        0,
      );
    }
    override async end() {
      check(this.commands && this.pool, "no active submission");
      try {
        const end = this.constantBindings.size * 64;
        if (this.constants && this.uploadedConstants < end) {
          device.queue.writeBuffer(
            this.constants,
            this.uploadedConstants * 4,
            this.constantWords.subarray(this.uploadedConstants, end),
          );
          this.uploadedConstants = end;
        }
        if (this.used) {
          device.queue.writeBuffer(this.pool, 0, this.words, 0, this.used);
        }
        const started = performance.now();
        check(
          api.yg_execute(
            context,
            new Uint32Array(this.commands),
            this.commands.length / 6,
            0,
            new Float64Array(1),
          ),
          "submission failed",
        );
        this.host.submit += performance.now() - started;
        this.host.submits++;
        if (!this.defer) {
          const t = performance.now();
          wait();
          this.host.wait += performance.now() - t;
        }
      } finally {
        for (const group of this.groups) api.yg_release_bind(context, group);
        this.groups = [];
        this.commands = null;
      }
    }
    override async read(
      buffer: GPUBuffer,
      bytes: number,
      tail?: { buffer: GPUBuffer; bytes: number },
    ) {
      check(!this.commands, "read before submission");
      return this.handoffRead(buffer, bytes, tail);
    }
    private staging?: GPUBuffer;
    reuseStaging = false;
    shortHandoffWait = false;
    async handoffRead(
      buffer: GPUBuffer,
      bytes: number,
      tail?: { buffer: GPUBuffer; bytes: number },
      afterMap?: () => Promise<void>,
    ) {
      check(
        bytes > 0 && bytes % 4 === 0 && bytes <= buffer.size,
        "read out of bounds",
      );
      if (tail) {
        check(
          tail.bytes > 0 && tail.bytes % 4 === 0 &&
            tail.bytes <= tail.buffer.size,
          "read tail out of bounds",
        );
      }
      const size = bytes + (tail?.bytes ?? 0);
      const reuse = this.reuseStaging && !!tail;
      if (reuse && this.staging && this.staging.size !== size) {
        this.staging.destroy();
        this.staging = undefined;
      }
      const staging = (reuse && this.staging) || device.createBuffer({
        size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      try {
        if (reuse) this.staging = staging;
        const dst = id(staging);
        const copies = [1, id(buffer), dst, 0, 0, bytes];
        if (tail) copies.push(1, id(tail.buffer), dst, 0, bytes, tail.bytes);
        if (this.commands) {
          this.commands.push(...copies);
          await this.end();
        } else {
          const t = performance.now();
          check(
            api.yg_execute(
              context,
              new Uint32Array(copies),
              copies.length / 6,
              0,
              new Float64Array(1),
            ),
            "readback copy failed",
          );
          this.host.submit += performance.now() - t;
          this.host.submits++;
        }
        const map = (this.shortHandoffWait && api.yg_map_handoff) ||
          api.yg_map;
        const out = new Float32Array(size / 4), at = performance.now();
        check(
          map(context, dst, out, size),
          "readback mapping failed",
        );
        this.host.map += performance.now() - at;
        this.host.maps++;
        // yg_map polls the entire device. Submit the independent shared expert
        // after that fence so it can run during the subsequent packed CPU call.
        if (afterMap) await afterMap();
        return out;
      } finally {
        if (!reuse) staging.destroy();
      }
    }
  }
  const gpu = new NativeGpu(device as unknown as GPUDevice);
  gpu.adapter = {
    info: {
      description: new TextDecoder().decode(name).split("\0")[0],
      vendor: "native",
      architecture: "",
      device: "",
      isFallbackAdapter: false,
    },
  } as GPUAdapter;
  return Object.assign(gpu, { nativeTiming: timing });
}

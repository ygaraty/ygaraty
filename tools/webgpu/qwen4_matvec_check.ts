// Hardware check of Qwen4's Q8_0 fast path, including output-head row offsets.
import { Gpu } from "../../ygaraty/backends/webgpu/browser/qwen35_gpu.mjs";
const gpu = await Gpu.create();
const cases = [];
if (gpu.adapter!.info.isFallbackAdapter) {
  gpu.device.destroy();
  throw Error("Hardware GPU required");
}
try {
  for (const [rows, cols] of [[513, 2048], [512, 512], [256, 4096]]) {
    const rowBytes = cols / 32 * 34,
      raw = new Uint8Array(rows * rowBytes),
      view = new DataView(raw.buffer);
    const x = new Float32Array(cols);
    for (let i = 0; i < cols; i++) x[i] = Math.sin(i * .17) * .25;
    const expected = new Float64Array(rows);
    for (let r = 0; r < rows; r++) {
      for (let b = 0; b < cols / 32; b++) {
        const at = r * rowBytes + b * 34;
        view.setUint16(at, 0x2400, true);
        for (let j = 0; j < 32; j++) {
          const q = (r * 17 + b * 23 + j * 7) % 255 - 127;
          view.setInt8(at + 2 + j, q);
          expected[r] += q / 64 * x[b * 32 + j];
        }
      }
    }
    const weight = {
      kind: "Q8_0",
      rows,
      cols,
      rowBytes,
      buffer: gpu.upload(raw),
    };
    const input = gpu.upload(x),
      init = new Float32Array(rows + 36).fill(-12345),
      output = gpu.upload(init);
    const results = [];
    for (const fast of [false, true]) {
      gpu.fastQ8 = fast;
      gpu.device.queue.writeBuffer(output, 0, init);
      gpu.begin();
      const options = { yStride: init.length, rowBase: 17 };
      gpu.matmul(weight, input, output, 1, options);
      await gpu.end();
      const actual = new Float32Array(await gpu.read(output, init.byteLength));
      if (
        !actual.subarray(0, 17).every((x) => x === -12345) ||
        !actual.subarray(17 + rows).every((x) => x === -12345)
      ) throw Error("Output offset clobbered");
      let maxAbs = 0, error2 = 0, norm2 = 0;
      for (let i = 0; i < rows; i++) {
        const e = actual[i + 17] - expected[i];
        maxAbs = Math.max(maxAbs, Math.abs(e));
        error2 += e * e;
        norm2 += expected[i] ** 2;
      }
      const relativeL2 = Math.sqrt(error2 / norm2);
      if (!Number.isFinite(relativeL2) || relativeL2 > 2e-6 || maxAbs > 1e-4) {
        throw Error(`Q8_0 numerical check failed ${relativeL2} ${maxAbs}`);
      }
      results.push({ fast, maxAbs, relativeL2 });
    }
    cases.push({ rows, cols, results });
    gpu.release(weight.buffer);
    gpu.release(input);
    gpu.release(output);
  }
  console.log(
    JSON.stringify({
      adapter: gpu.adapter!.info.description,
      fallback: gpu.adapter!.info.isFallbackAdapter,
      cases,
    }),
  );
} finally {
  gpu.device.destroy();
}

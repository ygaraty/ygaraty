const LEVELS = [
    -127,
    -104,
    -83,
    -65,
    -49,
    -35,
    -22,
    -10,
    1,
    13,
    25,
    38,
    53,
    69,
    89,
    113,
];
function half(bits) {
    const sign = bits & 0x8000 ? -1 : 1, exp = (bits >> 10) & 31, frac = bits & 1023;
    return sign *
        (exp === 0
            ? frac * 2 ** -24
            : exp === 31
                ? (frac ? NaN : Infinity)
                : (1024 + frac) * 2 ** (exp - 25));
}
export function decodeIQ4NL(raw, width) {
    if (width % 32 || raw.byteLength !== width / 32 * 18) {
        throw Error("Invalid IQ4_NL row");
    }
    const out = new Float32Array(width), view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    for (let block = 0; block < width / 32; block++) {
        const offset = block * 18, d = half(view.getUint16(offset, true));
        for (let j = 0; j < 16; j++) {
            const v = raw[offset + 2 + j];
            out[block * 32 + j] = d * LEVELS[v & 15];
            out[block * 32 + 16 + j] = d * LEVELS[v >> 4];
        }
    }
    if (!out.every(Number.isFinite))
        throw Error("Non-finite PLE row");
    return out;
}
export function decodeQ80(raw, width) {
    if (width % 32 || raw.byteLength !== (width / 32) * 34) {
        throw Error("Invalid Q8_0 row size");
    }
    const out = new Float32Array(width);
    const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    for (let b = 0, o = 0; b < raw.byteLength; b += 34, o += 32) {
        const d = half(view.getUint16(b, true));
        for (let j = 0; j < 32; j++) {
            out[o + j] = d * view.getInt8(b + 2 + j);
        }
    }
    return out;
}
export function decodeBF16(raw, width) {
    if (raw.byteLength !== width * 2) {
        throw Error("Invalid BF16 row size");
    }
    const out = new Float32Array(width);
    const u32 = new Uint32Array(out.buffer);
    const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    for (let i = 0; i < width; i++) {
        u32[i] = view.getUint16(i * 2, true) << 16;
    }
    return out;
}
export class Qwen4NgramLookup {
    config;
    width;
    read;
    kind;
    previous = [];
    position = 0;
    cache = new Map();
    multipliers;
    maxRows;
    bytesRead = 0;
    constructor(config, width, read, cacheBytes = 16 * 1024 * 1024, kind = "IQ4_NL") {
        this.config = config;
        this.width = width;
        this.read = read;
        this.kind = kind;
        const c = config, n = c.multipliers.length;
        if (n !== 3 || c.heads_per_ngram < 1 ||
            c.offsets.length !== (n - 1) * c.heads_per_ngram ||
            c.sizes.length !== c.offsets.length || width % 32 || width < 32 ||
            cacheBytes < 0)
            throw Error("Invalid n-gram geometry");
        this.multipliers = c.multipliers.map((v) => {
            if (!/^\d+$/.test(v)) {
                throw Error("Hash multipliers must be unsigned integer strings");
            }
            const b = BigInt(v);
            if (b >= (1n << 64n))
                throw Error("Hash multiplier overflow");
            return b;
        });
        for (let i = 0; i < c.sizes.length; i++) {
            if (!Number.isSafeInteger(c.sizes[i]) || c.sizes[i] < 1 ||
                !Number.isSafeInteger(c.offsets[i]) || c.offsets[i] < 0 ||
                c.offsets[i] + c.sizes[i] > 2 ** 31)
                throw Error("Invalid PLE head range");
        }
        this.maxRows = Math.floor(cacheBytes / (width * 4));
    }
    rows(token) {
        if (!Number.isSafeInteger(token) || token < 0 || token >= 2 ** 31) {
            throw Error("Invalid PLE token");
        }
        const c = this.config, ctx = [token];
        let cut = false;
        for (let i = 1; i < this.multipliers.length; i++) {
            const t = this.previous.at(-i) ?? c.eos;
            cut = cut || t === c.eos;
            ctx.push(cut ? c.eos : t);
        }
        let mixed = BigInt.asUintN(64, BigInt(token) * this.multipliers[0]);
        const result = [];
        for (let j = 1; j < ctx.length; j++) {
            mixed ^= BigInt.asUintN(64, BigInt(ctx[j]) * this.multipliers[j]);
            for (let g = 0; g < c.heads_per_ngram; g++) {
                const h = (j - 1) * c.heads_per_ngram + g;
                result.push(Number(mixed % BigInt(c.sizes[h])) + c.offsets[h]);
            }
        }
        return result;
    }
    async lookup(token, position) {
        if (position !== this.position) {
            throw Error("PLE position mismatch; reset the conversation before reuse");
        }
        const rows = this.rows(token), result = new Float32Array(rows.length * this.width);
        for (let i = 0; i < rows.length; i++) {
            const row = rows[i];
            let value = this.cache.get(row);
            if (value) {
                this.cache.delete(row);
                this.cache.set(row, value);
            }
            else {
                const raw = await this.read(row);
                this.bytesRead += raw.byteLength;
                value = this.kind === "Q8_0"
                    ? decodeQ80(raw, this.width)
                    : this.kind === "BF16"
                        ? decodeBF16(raw, this.width)
                        : decodeIQ4NL(raw, this.width);
                if (this.maxRows) {
                    this.cache.set(row, value);
                    while (this.cache.size > this.maxRows) {
                        this.cache.delete(this.cache.keys().next().value);
                    }
                }
            }
            result.set(value, i * this.width);
        }
        this.previous = [...this.previous, token].slice(-(this.multipliers.length - 1));
        this.position++;
        return result;
    }
    copyHistory(source) {
        this.previous = [...source.previous];
        this.position = source.position;
    }
    snapshot() {
        return { previous: [...this.previous], position: this.position };
    }
    restore(snap) {
        this.previous = [...snap.previous];
        this.position = snap.position;
    }
    reset() {
        this.previous = [];
        this.position = 0;
    }
}

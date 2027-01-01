// YGT1 binary frames & chunked streams; interoperates with training/tensor_transport.py.
import { tensor } from './sdk_tensor.mjs';
import { object } from './training_contracts.mjs';
export const MAX_FRAME = 64 * 1024 * 1024;
export const MAX_STREAM = 512 * 1024 * 1024;
const MAX_HEADER = 4 * 1024 * 1024;
export const CONTENT_TYPE = 'application/vnd.ygaraty.tensor';
export const CONTENT_TYPE_STREAM = 'application/vnd.ygaraty.tensor-stream';
export async function digest(data) {
    return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', data)), byte => byte.toString(16).padStart(2, '0')).join('');
}
const _f32Buf = new Float32Array(1);
const _u32Buf = new Uint32Array(_f32Buf.buffer);
function floatToHalf(val) {
    _f32Buf[0] = val;
    const x = _u32Buf[0];
    const sign = (x >>> 16) & 0x8000;
    let exp = ((x >>> 23) & 0xff) - 112;
    let mant = x & 0x007fffff;
    if (exp <= 0) {
        if (exp < -10)
            return sign;
        mant = (mant | 0x00800000) >>> (1 - exp);
        if (mant & 0x00001000)
            mant += 0x00002000;
        return sign | (mant >>> 13);
    }
    if (exp >= 31)
        return sign | 0x7bff;
    if (mant & 0x00001000) {
        mant += 0x00002000;
        if (mant & 0x00800000) {
            mant = 0;
            exp += 1;
            if (exp >= 31)
                return sign | 0x7bff;
        }
    }
    return sign | (exp << 10) | (mant >>> 13);
}
function halfToFloat(h) {
    const s = (h & 0x8000) >>> 15;
    const e = (h & 0x7c00) >>> 10;
    const f = h & 0x03ff;
    if (e === 0)
        return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    if (e === 31)
        return f ? NaN : (s ? -Infinity : Infinity);
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}
const dtypeBytes = (dtype) => dtype === 'f16le' ? 2 : dtype === 'f32le' ? 4 : 8;
export async function encodeFrame(metadata, tensors = {}, dtypes = {}) {
    const entries = Object.entries(tensors);
    let size = 0;
    for (const [name, value] of entries) {
        const dtype = dtypes[name] ?? 'f64le';
        if (dtype !== 'f64le' && dtype !== 'f32le' && dtype !== 'f16le')
            throw Error('Unsupported tensor dtype');
        if (!name || value.shape.length !== 2 || value.shape.some(n => !Number.isSafeInteger(n) || n < 1) ||
            value.shape[0] * value.shape[1] !== value.data.length || value.data.some(n => !Number.isFinite(n)))
            throw Error('Invalid tensor');
        size += value.data.length * dtypeBytes(dtype);
        if (size > MAX_FRAME)
            throw Error('Tensor frame too large');
    }
    const payload = new Uint8Array(size), view = new DataView(payload.buffer);
    let offset = 0;
    for (const [name, value] of entries) {
        const dtype = dtypes[name] ?? 'f64le';
        if (dtype === 'f16le') {
            for (const n of value.data) {
                view.setUint16(offset, floatToHalf(n), true);
                offset += 2;
            }
        }
        else if (dtype === 'f32le') {
            for (const n of value.data) {
                view.setFloat32(offset, n, true);
                offset += 4;
            }
        }
        else {
            for (const n of value.data) {
                view.setFloat64(offset, n, true);
                offset += 8;
            }
        }
    }
    const header = new TextEncoder().encode(JSON.stringify({ metadata,
        tensors: entries.map(([name, value]) => ({ name, shape: value.shape, dtype: dtypes[name] ?? 'f64le' })), sha256: await digest(payload) }));
    if (header.length > MAX_HEADER || 8 + header.length + size > MAX_FRAME)
        throw Error('Tensor frame too large');
    const result = new Uint8Array(8 + header.length + size);
    result.set([89, 71, 84, 49]);
    new DataView(result.buffer).setUint32(4, header.length, true);
    result.set(header, 8);
    result.set(payload, 8 + header.length);
    return result;
}
export async function decodeFrame(bytes) {
    if (bytes.length < 8 || bytes.length > MAX_FRAME || bytes.slice(0, 4).join() !== '89,71,84,49')
        throw Error('Invalid tensor frame');
    const size = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(4, true);
    if (size < 1 || size > MAX_HEADER || 8 + size > bytes.length)
        throw Error('Invalid tensor header');
    const header = object(JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes.slice(8, 8 + size))));
    const payload = bytes.slice(8 + size);
    if (await digest(payload) !== header.sha256)
        throw Error('Tensor checksum mismatch');
    if (!Array.isArray(header.tensors))
        throw Error('Invalid tensor index');
    const tensors = Object.create(null);
    let offset = 0;
    const view = new DataView(payload.buffer);
    for (const raw of header.tensors) {
        const entry = object(raw), shape = entry.shape, dtype = entry.dtype;
        if (typeof entry.name !== 'string' || !entry.name || Object.hasOwn(tensors, entry.name) ||
            (dtype !== 'f64le' && dtype !== 'f32le' && dtype !== 'f16le') ||
            !Array.isArray(shape) || shape.length !== 2 || shape.some(n => typeof n !== 'number' || !Number.isSafeInteger(n) || n < 1))
            throw Error('Invalid tensor descriptor');
        const dimensions = shape, count = dimensions[0] * dimensions[1];
        const stride = dtypeBytes(dtype);
        if (!Number.isSafeInteger(count) || offset + count * stride > payload.length)
            throw Error('Truncated tensor');
        const values = new Float64Array(count);
        if (dtype === 'f16le') {
            for (let i = 0; i < count; i++, offset += 2) {
                values[i] = halfToFloat(view.getUint16(offset, true));
                if (!Number.isFinite(values[i]))
                    throw Error('Nonfinite tensor');
            }
        }
        else if (dtype === 'f32le') {
            for (let i = 0; i < count; i++, offset += 4) {
                values[i] = view.getFloat32(offset, true);
                if (!Number.isFinite(values[i]))
                    throw Error('Nonfinite tensor');
            }
        }
        else {
            for (let i = 0; i < count; i++, offset += 8) {
                values[i] = view.getFloat64(offset, true);
                if (!Number.isFinite(values[i]))
                    throw Error('Nonfinite tensor');
            }
        }
        tensors[entry.name] = tensor(dimensions, values);
    }
    if (offset !== payload.length)
        throw Error('Trailing tensor bytes');
    return { metadata: object(header.metadata), tensors };
}
export async function encodeStream(metadata, tensors = {}, dtypes = {}, maxChunkBytes = MAX_FRAME - 1024 * 1024) {
    const chunks = [];
    let cur = {};
    let curBytes = 0;
    for (const [name, value] of Object.entries(tensors)) {
        const dtype = dtypes[name] ?? 'f64le';
        const nbytes = value.data.length * dtypeBytes(dtype);
        if (Object.keys(cur).length && curBytes + nbytes > maxChunkBytes) {
            chunks.push(cur);
            cur = {};
            curBytes = 0;
        }
        cur[name] = value;
        curBytes += nbytes;
    }
    if (Object.keys(cur).length || !chunks.length)
        chunks.push(cur);
    const frames = [];
    let total = 4;
    for (let i = 0; i < chunks.length; i++) {
        const subDtypes = {};
        for (const k of Object.keys(chunks[i]))
            subDtypes[k] = dtypes[k] ?? 'f64le';
        const fr = await encodeFrame({ ...metadata, _chunk: i, _chunks: chunks.length }, chunks[i], subDtypes);
        frames.push(fr);
        total += 4 + fr.length;
    }
    if (total > MAX_STREAM)
        throw Error('Tensor stream too large');
    const out = new Uint8Array(total);
    const dv = new DataView(out.buffer);
    dv.setUint32(0, frames.length, false);
    let off = 4;
    for (const fr of frames) {
        dv.setUint32(off, fr.length, false);
        off += 4;
        out.set(fr, off);
        off += fr.length;
    }
    return out;
}
export async function decodeStream(bytes) {
    if (bytes.length < 4 || bytes.length > MAX_STREAM)
        throw Error('Invalid tensor stream');
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const nFrames = dv.getUint32(0, false);
    if (nFrames < 1 || nFrames > 1024)
        throw Error('Invalid tensor stream frame count');
    let off = 4;
    const merged = Object.create(null);
    let metaOut = null;
    for (let i = 0; i < nFrames; i++) {
        if (off + 4 > bytes.length)
            throw Error('Truncated tensor stream');
        const flen = dv.getUint32(off, false);
        off += 4;
        if (flen < 8 || off + flen > bytes.length)
            throw Error('Truncated tensor stream frame');
        const frame = await decodeFrame(bytes.slice(off, off + flen));
        off += flen;
        if (frame.metadata._chunk !== i || frame.metadata._chunks !== nFrames)
            throw Error('Chunked YGT1 frame index mismatch');
        if (metaOut === null) {
            metaOut = Object.fromEntries(Object.entries(frame.metadata).filter(([k]) => k !== '_chunk' && k !== '_chunks'));
        }
        for (const [k, v] of Object.entries(frame.tensors))
            merged[k] = v;
    }
    if (off !== bytes.length)
        throw Error('Trailing tensor stream bytes');
    return { metadata: metaOut ?? {}, tensors: merged };
}
export async function encodeHttpBody(metadata, tensors = {}, dtypes = {}, maxChunkBytes = MAX_FRAME - 1024 * 1024) {
    let est = 0;
    for (const [name, value] of Object.entries(tensors)) {
        est += value.data.length * dtypeBytes(dtypes[name] ?? 'f64le');
    }
    if (est <= maxChunkBytes) {
        try {
            return { contentType: CONTENT_TYPE, bytes: await encodeFrame(metadata, tensors, dtypes) };
        }
        catch { /* fall through to chunked stream */ }
    }
    return { contentType: CONTENT_TYPE_STREAM, bytes: await encodeStream(metadata, tensors, dtypes, maxChunkBytes) };
}
export async function decodeHttpBody(contentType, bytes) {
    if (contentType.startsWith(CONTENT_TYPE_STREAM))
        return decodeStream(bytes);
    return decodeFrame(bytes);
}
export async function readFrameBody(body, maxBytes = MAX_FRAME) {
    if (!body)
        throw Error('Missing tensor body');
    const reader = body.getReader(), chunks = [];
    let size = 0;
    try {
        while (true) {
            const { value, done } = await reader.read();
            if (done)
                break;
            size += value.length;
            if (size > maxBytes)
                throw Error('Tensor frame too large');
            chunks.push(value);
        }
    }
    catch (error) {
        await reader.cancel();
        throw error;
    }
    finally {
        reader.releaseLock();
    }
    const result = new Uint8Array(size);
    let offset = 0;
    for (const chunk of chunks) {
        result.set(chunk, offset);
        offset += chunk.length;
    }
    return result;
}

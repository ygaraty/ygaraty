/** Byte-bounded LRU. New buffers are admitted only after their first submission.
 * Evicting while assembling an expert's gate/up/down operands could destroy an
 * operand before it is submitted. pending buffers are temporary working memory,
 * additional to the retained cache budget; submitted work owns its GPU lifetime.
 */
export class ExpertCache {
    limit;
    release;
    entries = new Map();
    pending = [];
    bytes = 0;
    peak = 0;
    hits = 0;
    misses = 0;
    evictions = 0;
    uploaded = 0;
    constructor(limit, release) {
        this.limit = limit;
        this.release = release;
        if (!Number.isSafeInteger(limit) || limit < 0) {
            throw Error("Invalid expert cache budget");
        }
    }
    get(key) {
        const value = this.entries.get(key);
        if (!value) {
            this.misses++;
            return undefined;
        }
        this.hits++;
        this.entries.delete(key);
        this.entries.set(key, value);
        return value;
    }
    stage(key, value) {
        this.uploaded += value.buffer.size;
        this.pending.push([key, value]);
    }
    submitted() {
        for (const [key, value] of this.pending) {
            const size = value.buffer.size;
            if (size > this.limit) {
                this.release(value.buffer);
                continue;
            }
            while (this.bytes + size > this.limit) {
                const [oldKey, old] = this.entries.entries().next().value;
                this.entries.delete(oldKey);
                this.bytes -= old.buffer.size;
                this.evictions++;
                this.release(old.buffer);
            }
            this.entries.set(key, value);
            this.bytes += size;
            this.peak = Math.max(this.peak, this.bytes);
        }
        this.pending = [];
    }
    snapshot() {
        return {
            limitBytes: this.limit,
            residentBytes: this.bytes,
            peakBytes: this.peak,
            hits: this.hits,
            misses: this.misses,
            evictions: this.evictions,
            uploadedBytes: this.uploaded,
        };
    }
    clear() {
        for (const value of this.entries.values())
            this.release(value.buffer);
        for (const [, value] of this.pending)
            this.release(value.buffer);
        this.entries.clear();
        this.pending = [];
        this.bytes = 0;
    }
}

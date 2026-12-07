/** Byte-bounded Aged-LFU (LRU tie-break) with submission-safe buffer lifetimes.
 * Admission can advance after each encoded expert, preserving cache decisions
 * across batch sizes. Evicted and oversized buffers stay alive until submission.
 * Pending/retired buffers are temporary memory beyond the retained cache budget.
 */
export class ExpertCache {
    limit;
    release;
    entries = new Map();
    scores = new Map();
    pending = [];
    ops = 0;
    decayInterval = 256;
    bytes = 0;
    retired = [];
    deferredBytes = 0;
    peakDeferredBytes = 0;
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
    tick() {
        if (++this.ops < this.decayInterval)
            return;
        this.ops = 0;
        for (const [k, s] of this.scores)
            this.scores.set(k, s * 0.5);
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
        this.scores.set(key, (this.scores.get(key) ?? 0) + 1);
        this.tick();
        return value;
    }
    stage(key, value) {
        this.uploaded += value.buffer.size;
        this.pending.push([key, value]);
    }
    // Advance the logical LRU after encoding each expert, but retain evicted
    // buffers until all commands referencing them have been submitted.
    admit() {
        for (const [key, value] of this.pending) {
            const size = value.buffer.size;
            if (size > this.limit) {
                this.retire(value.buffer);
                continue;
            }
            while (this.bytes + size > this.limit) {
                let victimKey = "";
                let victim;
                let minScore = Infinity;
                for (const [k, v] of this.entries) {
                    const s = this.scores.get(k) ?? 0;
                    if (s < minScore) {
                        minScore = s;
                        victimKey = k;
                        victim = v;
                    }
                }
                if (!victim)
                    break;
                this.entries.delete(victimKey);
                this.scores.delete(victimKey);
                this.bytes -= victim.buffer.size;
                this.evictions++;
                this.retire(victim.buffer);
            }
            this.entries.set(key, value);
            this.scores.set(key, 1);
            this.tick();
            this.bytes += size;
            this.peak = Math.max(this.peak, this.bytes);
        }
        this.pending = [];
    }
    retire(buffer) {
        this.retired.push(buffer);
        this.deferredBytes += buffer.size;
        this.peakDeferredBytes = Math.max(this.peakDeferredBytes, this.deferredBytes);
    }
    submitted() {
        this.admit();
        for (const buffer of this.retired)
            this.release(buffer);
        this.retired = [];
        this.deferredBytes = 0;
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
            deferredBytes: this.deferredBytes,
            peakDeferredBytes: this.peakDeferredBytes,
        };
    }
    clear() {
        for (const value of this.entries.values())
            this.release(value.buffer);
        for (const [, value] of this.pending)
            this.release(value.buffer);
        for (const buffer of this.retired)
            this.release(buffer);
        this.retired = [];
        this.deferredBytes = 0;
        this.entries.clear();
        this.scores.clear();
        this.ops = 0;
        this.pending = [];
        this.bytes = 0;
    }
}

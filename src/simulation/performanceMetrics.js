const DEFAULT_SAMPLE_WINDOW = 240;
const MAX_PENDING_GPU_QUERIES = 32;

function summarize(values) {
    if (values.length === 0) return null;
    const sorted = [...values].sort((a, b) => a - b);
    const sum = values.reduce((total, value) => total + value, 0);
    return {
        count: values.length,
        mean: sum / values.length,
        p50: sorted[Math.floor((values.length - 1) * 0.5)],
        p95: sorted[Math.ceil(values.length * 0.95) - 1],
        max: sorted[sorted.length - 1]
    };
}

export class PerformanceMetrics {
    constructor(sampleWindow = DEFAULT_SAMPLE_WINDOW) {
        if (!Number.isInteger(sampleWindow) || sampleWindow < 1) {
            throw new RangeError(`Performance sample window must be a positive integer: ${sampleWindow}`);
        }
        this.sampleWindow = sampleWindow;
        this.enabled = false;
        this.channels = new Map();
        this.gpuTimerSupported = false;
        this.droppedGpuQueries = 0;
    }

    record(name, milliseconds) {
        if (!this.enabled) return;
        if (typeof name !== 'string' || name.length === 0
            || !Number.isFinite(milliseconds) || milliseconds < 0) {
            throw new RangeError('Performance samples require a name and a finite non-negative duration.');
        }
        let channel = this.channels.get(name);
        if (!channel) {
            channel = {
                values: new Float64Array(this.sampleWindow),
                cursor: 0,
                count: 0
            };
            this.channels.set(name, channel);
        }
        channel.values[channel.cursor] = milliseconds;
        channel.cursor = (channel.cursor + 1) % this.sampleWindow;
        channel.count = Math.min(channel.count + 1, this.sampleWindow);
    }

    snapshot() {
        const timings = {};
        for (const [name, channel] of this.channels) {
            const start = channel.count === this.sampleWindow ? channel.cursor : 0;
            const values = [];
            for (let offset = 0; offset < channel.count; offset++) {
                values.push(channel.values[(start + offset) % this.sampleWindow]);
            }
            timings[name] = summarize(values);
        }
        return {
            enabled: this.enabled,
            gpuTimerSupported: this.gpuTimerSupported,
            sampleWindow: this.sampleWindow,
            droppedGpuQueries: this.droppedGpuQueries,
            timings
        };
    }

    clear() {
        this.channels.clear();
        this.droppedGpuQueries = 0;
    }
}

export class WebGLTimerQueries {
    constructor(renderer, metrics) {
        this.gl = renderer.getContext();
        this.metrics = metrics;
        this.extension = this.gl.getExtension('EXT_disjoint_timer_query_webgl2');
        this.pending = [];
        this.active = null;
        this.metrics.gpuTimerSupported = Boolean(this.extension);
    }

    begin(name) {
        if (!this.metrics.enabled || !this.extension || this.pending.length >= MAX_PENDING_GPU_QUERIES) {
            if (this.metrics.enabled && this.extension && this.pending.length >= MAX_PENDING_GPU_QUERIES) {
                this.metrics.droppedGpuQueries++;
            }
            return false;
        }
        if (this.active) throw new Error('GPU timer queries cannot be nested.');
        const query = this.gl.createQuery();
        if (!query) {
            this.metrics.droppedGpuQueries++;
            return false;
        }
        this.gl.beginQuery(this.extension.TIME_ELAPSED_EXT, query);
        this.active = { name, query };
        return true;
    }

    end() {
        if (!this.active) return;
        this.gl.endQuery(this.extension.TIME_ELAPSED_EXT);
        this.pending.push(this.active);
        this.active = null;
    }

    poll() {
        if (!this.extension || this.pending.length === 0) return;
        const disjoint = this.gl.getParameter(this.extension.GPU_DISJOINT_EXT);
        const remaining = [];
        for (const item of this.pending) {
            const available = this.gl.getQueryParameter(item.query, this.gl.QUERY_RESULT_AVAILABLE);
            if (!available && !disjoint) {
                remaining.push(item);
                continue;
            }
            if (available && !disjoint) {
                this.metrics.record(
                    `${item.name}GpuMs`,
                    this.gl.getQueryParameter(item.query, this.gl.QUERY_RESULT) / 1e6
                );
            } else {
                this.metrics.droppedGpuQueries++;
            }
            this.gl.deleteQuery(item.query);
        }
        this.pending = remaining;
    }

    dispose() {
        if (this.active) {
            this.gl.endQuery(this.extension.TIME_ELAPSED_EXT);
            this.gl.deleteQuery(this.active.query);
            this.active = null;
        }
        for (const item of this.pending) this.gl.deleteQuery(item.query);
        this.pending = [];
    }
}

import assert from 'node:assert/strict';
import test from 'node:test';
import { PerformanceMetrics } from '../src/simulation/performanceMetrics.js';

test('performance samples keep a bounded rolling percentile window', () => {
    const metrics = new PerformanceMetrics(3);
    metrics.enabled = true;
    for (const duration of [1, 2, 3, 4]) metrics.record('frame', duration);

    const timing = metrics.snapshot().timings.frame;
    assert.equal(timing.count, 3);
    assert.equal(timing.mean, 3);
    assert.equal(timing.p50, 3);
    assert.equal(timing.p95, 4);
    assert.equal(timing.max, 4);
});

test('disabled diagnostics do not collect samples', () => {
    const metrics = new PerformanceMetrics(4);
    metrics.record('frame', 10);
    assert.equal(metrics.snapshot().timings.frame, undefined);
});

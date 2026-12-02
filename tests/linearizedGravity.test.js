import assert from 'node:assert/strict';
import test from 'node:test';
import { LinearizedGravityGrid } from '../src/physics/linearizedGravity.js';

function createGrid({ size = 41, cellSizeUnits = 1, deltaMyr = 0.01, lightSpeed = 20, ...options } = {}) {
    return new LinearizedGravityGrid({
        size,
        cellSizeUnits,
        deltaMyr,
        lightSpeedUnitsPerMyr: lightSpeed,
        boundaryLayers: 0,
        ...options
    });
}

test('3D metric-wave solver rejects steps above its CFL limit', () => {
    assert.throws(() => createGrid({ deltaMyr: 1, lightSpeed: 1 }), /violates CFL stability/);
});

test('CIC stress-energy deposition conserves particle mass and momentum', () => {
    const grid = createGrid({ size: 9, lightSpeed: 10 });
    const moments = grid.depositParticles([
        { position: [0.25, -0.5, 0.75], velocity: [0.1, -0.2, 0.3], mass: 2 },
        { position: [-1.25, 1, 0], velocity: [-0.3, 0.2, 0.1], mass: 3 }
    ]);

    assert.ok(Math.abs(moments.mass - 5) < 1e-12);
    assert.ok(Math.abs(moments.momentum[0] + 0.7) < 1e-12);
    assert.ok(Math.abs(moments.momentum[1] - 0.2) < 1e-12);
    assert.ok(Math.abs(moments.momentum[2] - 0.9) < 1e-12);
    assert.throws(() => grid.depositParticles([
        { position: [0, 0, 0], velocity: [10, 0, 0], mass: 1 }
    ]), /speed >= c/);
});

test('GPU-only metric evaluations keep CPU field access explicitly unavailable', () => {
    const grid = createGrid({ size: 7, lightSpeed: 10 });
    const source = Array.from({ length: 10 }, () => new Float64Array(grid.cellCount));
    grid.recordStressEnergySnapshot(0, source, { staticPast: true });

    grid.recordRetardedMetricEvaluation(0);

    assert.equal(grid.retardedInitialized, true);
    assert.equal(grid.cpuMetricMirrorCurrent, false);
    assert.equal(grid.timeMyr, 0);
    assert.equal(grid.stepCount, 1);
    assert.throws(() => grid.metricAt([0, 0, 0]), /GPU metric textures/);
    assert.throws(() => grid.evaluateRetardedMetric(0), /GPU-only evaluation/);
    assert.throws(() => grid.recordRetardedMetricEvaluation(-0.1), /latest source snapshot/);

    grid.clearStressEnergyHistory();
    assert.equal(grid.cpuMetricMirrorCurrent, true);
});

test('linearized metric waves propagate at c within the finite-difference dispersion error', () => {
    const size = 65;
    const cellSizeUnits = 1;
    const deltaMyr = 0.5;
    const c = 1;
    const grid = createGrid({ size, cellSizeUnits, deltaMyr, lightSpeed: c });
    const wavelength = 16;
    const waveNumber = 2 * Math.PI / wavelength;
    const center = Math.floor(size / 2);
    const current = new Float64Array(grid.cellCount);
    const previous = new Float64Array(grid.cellCount);

    for (let z = 0; z < size; z++) {
        for (let y = 0; y < size; y++) {
            for (let x = 0; x < size; x++) {
                const index = x + size * (y + size * z);
                current[index] = Math.sin(waveNumber * x);
                previous[index] = Math.sin(waveNumber * (x + c * deltaMyr));
            }
        }
    }
    grid.setInitialComponent('00', current, previous);

    const steps = 20;
    for (let i = 0; i < steps; i++) grid.step();

    const expected = Math.sin(waveNumber * (center - c * deltaMyr * steps));
    const actual = grid.current[0][center + size * (center + size * center)];
    assert.ok(Math.abs(actual - expected) < 0.04, `wave phase error was ${Math.abs(actual - expected)}`);
});

test('retarded Green field has no response before the source light-travel time', () => {
    const grid = createGrid({ size: 15, deltaMyr: 0.1, lightSpeed: 1 });
    const emptySource = Array.from({ length: 10 }, () => new Float64Array(grid.cellCount));
    const sourceCell = 7 + grid.size * (7 + grid.size * 7);
    const changedSource = emptySource.map((component) => new Float64Array(component));
    changedSource[0][sourceCell] = 100;
    grid.recordStressEnergySnapshot(0, emptySource);
    grid.recordStressEnergySnapshot(0.1, changedSource);

    grid.evaluateRetardedMetric(3.9, { softeningUnits: 0.1 });
    const observerCell = 12 + grid.size * (7 + grid.size * 7);
    assert.equal(grid.current[0][observerCell], 0);
    const tidalBefore = grid.tidalTensorAt([5, 0, 0]);
    assert.ok(tidalBefore.every((row) => [...row].every((value) => Math.abs(value) < 1e-14)));

    grid.evaluateRetardedMetric(5.1, { softeningUnits: 0.1 });
    assert.ok(grid.current[0][observerCell] > 0);
    const tidalAfter = grid.tidalTensorAt([5, 0, 0]);
    assert.ok(tidalAfter.some((row) => [...row].some((value) => Math.abs(value) > 0)));
});

test('retarded static point-mass field reproduces the Newtonian weak-field metric', () => {
    const grid = createGrid({ size: 11, deltaMyr: 0.01, lightSpeed: 20 });
    const source = Array.from({ length: 10 }, () => new Float64Array(grid.cellCount));
    const centerCell = 5 + grid.size * (5 + grid.size * 5);
    const mass = 2;
    const softening = 0.5;
    source[0][centerCell] = mass * grid.lightSpeedUnitsPerMyr ** 2;
    grid.recordStressEnergySnapshot(0, source, { staticPast: true });
    grid.evaluateRetardedMetric(1, { softeningUnits: softening });

    const observer = [3, 0, 0];
    const metric = grid.metricAt(observer);
    const expected = 2 * mass / (grid.lightSpeedUnitsPerMyr ** 2 * Math.sqrt(9 + softening ** 2));
    assert.ok(Math.abs((metric[0][0] + 1 - expected) / expected) < 1e-12);
});

test('retarded metric drives a test particle along the Newtonian weak-field limit', () => {
    const grid = createGrid({ size: 17, deltaMyr: 0.005, lightSpeed: 20 });
    const source = Array.from({ length: 10 }, () => new Float64Array(grid.cellCount));
    const centerCell = 8 + grid.size * (8 + grid.size * 8);
    const mass = 1;
    const softening = 0.5;
    source[0][centerCell] = mass * grid.lightSpeedUnitsPerMyr ** 2;
    grid.recordStressEnergySnapshot(0, source, { staticPast: true });
    grid.evaluateRetardedMetric(1, { softeningUnits: softening });

    const radius = 6;
    const acceleration = grid.geodesicAcceleration([radius, 0, 0], [0, 0, 0]);
    const expected = -radius / ((radius * radius + softening ** 2) ** 1.5);
    assert.ok(Math.abs((acceleration[0] - expected) / expected) < 0.05);
    assert.ok(Math.abs(acceleration[1]) < 1e-10);
    assert.ok(Math.abs(acceleration[2]) < 1e-10);
});

test('static point-mass metric produces the Newtonian weak-field acceleration', () => {
    const grid = createGrid({ size: 41, deltaMyr: 0.005, lightSpeed: 20 });
    grid.initializeStaticPointMass({ position: [0, 0, 0], mass: 1, softening: 1 });
    const radius = 6;
    const acceleration = grid.geodesicAcceleration([radius, 0, 0], [0, 0, 0]);
    const expected = -radius / ((radius * radius + 1) ** 1.5);

    assert.ok(Math.abs((acceleration[0] - expected) / expected) < 0.05);
    assert.ok(Math.abs(acceleration[1]) < 1e-10);
    assert.ok(Math.abs(acceleration[2]) < 1e-10);
    assert.ok(grid.lorenzGaugeResidualAt([radius, 0, 0]).every((value) => Math.abs(value) < 1e-12));
});

test('static metric acceleration approaches the Newtonian limit as c increases', () => {
    const lowC = createGrid({ size: 41, deltaMyr: 0.005, lightSpeed: 20 });
    const highC = createGrid({ size: 41, deltaMyr: 0.00005, lightSpeed: 2000 });
    lowC.initializeStaticPointMass({ mass: 1, softening: 1 });
    highC.initializeStaticPointMass({ mass: 1, softening: 1 });

    const aLow = lowC.geodesicAcceleration([6, 0, 0], [0, 0, 0])[0];
    const aHigh = highC.geodesicAcceleration([6, 0, 0], [0, 0, 0])[0];
    assert.ok(Math.abs((aHigh - aLow) / aLow) < 0.02);
});

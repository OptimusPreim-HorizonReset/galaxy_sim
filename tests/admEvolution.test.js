import assert from 'node:assert/strict';
import test from 'node:test';
import { createSchwarzschildIsotropicInitialData } from '../src/physics/admInitialData.js';
import {
    evaluateAdmVacuumRhs,
    MAX_ADM_EVOLUTION_CFL,
    stepFixedGaugeAdmVacuum,
    stepOnePlusLogAdmVacuum
} from '../src/physics/admEvolution.js';

function createMinkowskiData(gridSize) {
    const metric = new Float64Array(gridSize ** 3 * 6);
    for (let cell = 0; cell < gridSize ** 3; cell++) {
        metric[cell * 6] = 1;
        metric[cell * 6 + 3] = 1;
        metric[cell * 6 + 5] = 1;
    }
    return {
        gridSize,
        cellSpacing: 0.1,
        metric,
        extrinsicCurvature: new Float64Array(metric.length),
        lapse: new Float64Array(gridSize ** 3).fill(1)
    };
}

test('fixed-lapse ADM right-hand side leaves Minkowski data stationary', () => {
    const rhs = evaluateAdmVacuumRhs(createMinkowskiData(9));

    assert.equal(rhs.maximumMetricDerivative, 0);
    assert.equal(rhs.maximumExtrinsicCurvatureDerivative, 0);
});

test('fixed-lapse ADM right-hand side preserves the static Schwarzschild exterior slice', () => {
    const initialData = createSchwarzschildIsotropicInitialData({
        gridSize: 9,
        cellSpacing: 0.01,
        mass: 1,
        patchCenter: [3, 0, 0]
    });
    const rhs = evaluateAdmVacuumRhs(initialData);

    assert.equal(rhs.maximumMetricDerivative, 0);
    assert.ok(rhs.maximumExtrinsicCurvatureDerivative < 1e-5);
});

test('fixed-gauge ADM evolution rejects a collapsed lapse', () => {
    const data = createMinkowskiData(5);
    data.lapse[62] = 0;
    assert.throws(() => evaluateAdmVacuumRhs(data), /must be positive/);
});

test('fixed-gauge RK4 keeps Minkowski data exactly stationary', () => {
    const data = createMinkowskiData(9);
    const next = stepFixedGaugeAdmVacuum(data, 0.1 * data.cellSpacing);

    assert.deepEqual(next.metric, data.metric);
    assert.deepEqual(next.extrinsicCurvature, data.extrinsicCurvature);
});

test('fixed-gauge RK4 holds the Schwarzschild exterior slice within its stencil residual', () => {
    const data = createSchwarzschildIsotropicInitialData({
        gridSize: 9,
        cellSpacing: 0.01,
        mass: 1,
        patchCenter: [3, 0, 0]
    });
    const next = stepFixedGaugeAdmVacuum(data, 0.1 * data.cellSpacing);
    let maximumMetricChange = 0;
    let maximumCurvatureChange = 0;
    for (let index = 0; index < data.metric.length; index++) {
        maximumMetricChange = Math.max(
            maximumMetricChange,
            Math.abs(next.metric[index] - data.metric[index])
        );
        maximumCurvatureChange = Math.max(
            maximumCurvatureChange,
            Math.abs(next.extrinsicCurvature[index] - data.extrinsicCurvature[index])
        );
    }

    assert.ok(maximumMetricChange < 1e-10);
    assert.ok(maximumCurvatureChange < 1e-8);
});

test('fixed-gauge ADM RK4 enforces its explicit light-speed CFL bound', () => {
    const data = createMinkowskiData(5);
    assert.throws(
        () => stepFixedGaugeAdmVacuum(data, (MAX_ADM_EVOLUTION_CFL + 0.01) * data.cellSpacing),
        /must not exceed CFL/
    );
});

test('one-plus-log lapse remains stationary in Minkowski spacetime', () => {
    const data = createMinkowskiData(9);
    const next = stepOnePlusLogAdmVacuum(data, 0.1 * data.cellSpacing);

    assert.deepEqual(next.lapse, data.lapse);
    assert.deepEqual(next.metric, data.metric);
    assert.deepEqual(next.extrinsicCurvature, data.extrinsicCurvature);
});

test('one-plus-log lapse collapses in response to positive mean curvature', () => {
    const data = createMinkowskiData(5);
    for (let cell = 0; cell < 5 ** 3; cell++) {
        data.extrinsicCurvature[cell * 6] = 0.1;
        data.extrinsicCurvature[cell * 6 + 3] = 0.1;
        data.extrinsicCurvature[cell * 6 + 5] = 0.1;
    }

    const next = stepOnePlusLogAdmVacuum(data, 0.05 * data.cellSpacing);
    const centerCell = 2 + 5 * (2 + 5 * 2);

    assert.ok(next.lapse[centerCell] < 1);
    assert.equal(next.lapse[0], 1);
});

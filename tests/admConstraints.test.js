import assert from 'node:assert/strict';
import test from 'node:test';
import {
    evaluateAdmConstraints,
    evaluateVacuumAdmConstraints
} from '../src/physics/admConstraints.js';
import { createSchwarzschildIsotropicInitialData } from '../src/physics/admInitialData.js';

function createDiagonalTensorGrid(size, diagonalValues) {
    const data = new Float64Array(size ** 3 * 6);
    for (let cell = 0; cell < size ** 3; cell++) {
        data[cell * 6] = diagonalValues[0];
        data[cell * 6 + 3] = diagonalValues[1];
        data[cell * 6 + 5] = diagonalValues[2];
    }
    return data;
}

function cellIndex(size, x, y, z) {
    return x + size * (y + size * z);
}

test('Minkowski initial data satisfies the vacuum Hamiltonian and momentum constraints', () => {
    const gridSize = 9;
    const result = evaluateVacuumAdmConstraints({
        gridSize,
        cellSpacing: 0.1,
        metric: createDiagonalTensorGrid(gridSize, [1, 1, 1]),
        extrinsicCurvature: new Float64Array(gridSize ** 3 * 6)
    });

    assert.equal(result.validCellCount, (gridSize - 4) ** 3);
    assert.equal(result.maximumHamiltonianAbs, 0);
    assert.equal(result.maximumMomentumNorm, 0);
});

test('conformally-flat nonlinear metric recovers its analytic scalar curvature', () => {
    const gridSize = 9;
    const cellSpacing = 0.05;
    const amplitude = 0.01;
    const metric = new Float64Array(gridSize ** 3 * 6);
    const extrinsicCurvature = new Float64Array(metric.length);
    for (let z = 0; z < gridSize; z++) {
        for (let y = 0; y < gridSize; y++) {
            for (let x = 0; x < gridSize; x++) {
                const coordinate = (x - (gridSize - 1) / 2) * cellSpacing;
                const psi = 1 + amplitude * Math.cos(coordinate);
                const conformalFactor = psi ** 4;
                const offset = cellIndex(gridSize, x, y, z) * 6;
                metric[offset] = conformalFactor;
                metric[offset + 3] = conformalFactor;
                metric[offset + 5] = conformalFactor;
            }
        }
    }

    const result = evaluateVacuumAdmConstraints({
        gridSize,
        cellSpacing,
        metric,
        extrinsicCurvature
    });
    const centerCell = cellIndex(gridSize, 4, 4, 4);
    const expectedScalarCurvature = 8 * amplitude / (1 + amplitude) ** 5;

    assert.ok(Math.abs(result.hamiltonian[centerCell] - expectedScalarCurvature) < 1e-3);
    assert.equal(result.momentum[centerCell * 3], 0);
    assert.ok(result.validMask[centerCell]);
});

test('extrinsic-curvature terms contribute the expected vacuum Hamiltonian residual', () => {
    const gridSize = 5;
    const extrinsicCurvature = createDiagonalTensorGrid(gridSize, [0.2, 0.2, 0.2]);
    const result = evaluateVacuumAdmConstraints({
        gridSize,
        cellSpacing: 1,
        metric: createDiagonalTensorGrid(gridSize, [1, 1, 1]),
        extrinsicCurvature
    });

    assert.ok(Math.abs(result.hamiltonian[cellIndex(gridSize, 2, 2, 2)] - 0.24) < 1e-12);
});

test('Schwarzschild isotropic exterior initial data satisfies the vacuum constraints', () => {
    const initialData = createSchwarzschildIsotropicInitialData({
        gridSize: 9,
        cellSpacing: 0.01,
        mass: 1,
        patchCenter: [3, 0, 0]
    });
    const constraints = evaluateVacuumAdmConstraints(initialData);

    assert.ok(initialData.lapse.every((value) => value > 0 && value < 1));
    assert.ok(constraints.maximumHamiltonianAbs < 2e-5);
    assert.equal(constraints.maximumMomentumNorm, 0);
});

test('matter sources enter the ADM Hamiltonian and momentum constraints', () => {
    const gridSize = 5;
    const metric = createDiagonalTensorGrid(gridSize, [1, 1, 1]);
    const extrinsicCurvature = new Float64Array(metric.length);
    const energyDensity = new Float64Array(gridSize ** 3).fill(0.1);
    const momentumDensity = new Float64Array(gridSize ** 3 * 3);
    const centerCell = cellIndex(gridSize, 2, 2, 2);
    momentumDensity[centerCell * 3] = 0.02;
    const result = evaluateAdmConstraints({
        gridSize,
        cellSpacing: 1,
        metric,
        extrinsicCurvature,
        energyDensity,
        momentumDensity
    });
    assert.ok(Math.abs(result.hamiltonian[centerCell] + 16 * Math.PI * 0.1) < 1e-12);
    assert.ok(Math.abs(result.momentum[centerCell * 3] + 8 * Math.PI * 0.02) < 1e-12);
    assert.equal(result.momentum[centerCell * 3 + 1], 0);
});

test('ADM constraint input validation rejects singular metrics and invalid grids', () => {
    const metric = createDiagonalTensorGrid(5, [1, 1, -1]);
    const extrinsicCurvature = new Float64Array(metric.length);

    assert.throws(() => evaluateVacuumAdmConstraints({
        gridSize: 5,
        cellSpacing: 1,
        metric,
        extrinsicCurvature
    }), /positive definite/);
    assert.throws(() => evaluateVacuumAdmConstraints({
        gridSize: 4,
        cellSpacing: 1,
        metric,
        extrinsicCurvature
    }), RangeError);
});

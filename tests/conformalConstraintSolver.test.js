import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluateAdmConstraints } from '../src/physics/admConstraints.js';
import { solveConformalHamiltonianConstraint } from '../src/physics/conformalConstraintSolver.js';

function linearIndex(size, x, y, z) {
    return x + size * (y + size * z);
}

test('zero-density conformal constraint returns flat initial data exactly', () => {
    const gridSize = 9;
    const result = solveConformalHamiltonianConstraint({
        gridSize,
        cellSpacing: 0.1,
        energyDensity: new Float64Array(gridSize ** 3)
    });

    assert.equal(result.iterations, 0);
    assert.equal(result.residualNorm, 0);
    assert.ok(result.psi.every((value) => value === 1));
});

test('nonlinear Hamiltonian constraint converges for a compact positive source', () => {
    const gridSize = 9;
    const cellSpacing = 0.1;
    const energyDensity = new Float64Array(gridSize ** 3);
    for (let z = 1; z < gridSize - 1; z++) {
        for (let y = 1; y < gridSize - 1; y++) {
            for (let x = 1; x < gridSize - 1; x++) {
                const radius = Math.hypot(x - 4, y - 4, z - 4) * cellSpacing;
                if (radius <= 0.2) energyDensity[linearIndex(gridSize, x, y, z)] = 1e-3;
            }
        }
    }

    const result = solveConformalHamiltonianConstraint({
        gridSize,
        cellSpacing,
        energyDensity
    });

    assert.ok(result.iterations > 0);
    assert.ok(result.residualNorm <= 1e-10);
    assert.ok(result.psi[linearIndex(gridSize, 4, 4, 4)] > 1);
    for (let index = 0; index < result.psi.length; index++) {
        const x = index % gridSize;
        const y = Math.floor(index / gridSize) % gridSize;
        const z = Math.floor(index / (gridSize * gridSize));
        if (x === 0 || y === 0 || z === 0
            || x === gridSize - 1 || y === gridSize - 1 || z === gridSize - 1) {
            assert.equal(result.psi[index], 1);
        }
    }
    const metric = new Float64Array(gridSize ** 3 * 6);
    for (let cell = 0; cell < gridSize ** 3; cell++) {
        const conformalFactor = result.psi[cell] ** 4;
        metric[cell * 6] = conformalFactor;
        metric[cell * 6 + 3] = conformalFactor;
        metric[cell * 6 + 5] = conformalFactor;
    }
    const admConstraint = evaluateAdmConstraints({
        gridSize,
        cellSpacing,
        metric,
        extrinsicCurvature: new Float64Array(metric.length),
        energyDensity
    });
    const centerCell = linearIndex(gridSize, 4, 4, 4);
    assert.ok(Math.abs(admConstraint.hamiltonian[centerCell]) < 1e-2);
});

test('conformal constraint rejects negative density and source on the fixed boundary', () => {
    const gridSize = 5;
    const density = new Float64Array(gridSize ** 3);
    density[0] = 1e-3;
    assert.throws(() => solveConformalHamiltonianConstraint({
        gridSize,
        cellSpacing: 1,
        energyDensity: density
    }), /vanish on the fixed outer boundary/);

    density.fill(0);
    density[linearIndex(gridSize, 2, 2, 2)] = -1;
    assert.throws(() => solveConformalHamiltonianConstraint({
        gridSize,
        cellSpacing: 1,
        energyDensity: density
    }), /non-negative/);
});

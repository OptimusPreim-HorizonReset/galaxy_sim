import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three';
import { planFormationBudget, splitGasPair, StarFormationSystem } from '../src/simulation/starFormation.js';

test('formation converts a mass-dependent source group and reuses the remaining slots', () => {
    const expectedStars = new Map([[3, 1], [4, 2], [5, 3]]);

    for (const [sourceCount, starCount] of expectedStars) {
        const budget = planFormationBudget(sourceCount, 0.6);
        const initialSlots = sourceCount + budget.returnedGasCount;
        const finalSlots = budget.starCount + budget.returnedGasCount * 2;

        assert.equal(budget.starCount, starCount);
        assert.equal(budget.returnedGasCount, sourceCount - starCount);
        assert.equal(finalSlots, initialSlots);
    }
});

test('gas-pair splitting preserves the pair center and total momentum', () => {
    const pair = splitGasPair(
        [1, 2, 3],
        [5, 6, 7],
        [1, 2, 3],
        [5, 6, 7],
        [1, 0, 0],
        2,
        4
    );

    for (let axis = 0; axis < 3; axis++) {
        assert.equal(
            pair.recipientPosition[axis] + pair.donorPosition[axis],
            [1, 2, 3][axis] + [5, 6, 7][axis]
        );
        assert.equal(
            pair.recipientVelocity[axis] + pair.donorVelocity[axis],
            [1, 2, 3][axis] + [5, 6, 7][axis]
        );
    }
});

test('groups below the minimum source size do not form stars', () => {
    assert.deepEqual(planFormationBudget(2, 0.6), { starCount: 0, returnedGasCount: 0 });
});

test('a five-gas event converts three slots and recycles two into diffuse gas splits', () => {
    const system = new StarFormationSystem();
    const particleCount = 64;
    system.positions = new Float32Array(particleCount * 4);
    system.velocities = new Float32Array(particleCount * 4);
    system.denseTimeMyr = new Float32Array(particleCount);
    system.previousDensity = new Float32Array(particleCount);
    system.hasDensity = new Uint8Array(particleCount);
    system.splitOnce = new Uint8Array(particleCount);

    for (let i = 0; i < 5; i++) {
        system.positions.set([i * 0.1, 0, 0, 1], i * 4);
        system.velocities.set([0, 0, 0, 5], i * 4);
        system.denseTimeMyr[i] = 100;
        system.previousDensity[i] = 5;
    }
    system.positions.set([1.5, 0, 0, 1], 5 * 4);
    system.positions.set([2.5, 0, 0, 1], 6 * 4);

    const changes = system.createEvents([0, 1, 2, 3, 4], particleCount, {
        stickyRadius: 1,
        starFormationDensityThreshold: 3,
        starFormationHoldMyr: 15,
        starFormationEfficiency: 0.6,
        gravity: 1,
        timeStep: 0.001
    });

    assert.equal(system.eventCount, 1);
    assert.equal(changes.size, 7);
    assert.ok(system.positions[3] > 0.1 && system.positions[3] < 0.5);
    assert.ok(system.positions[7] > 0.1 && system.positions[7] < 0.5);
    assert.ok(system.positions[11] > 0.1 && system.positions[11] < 0.5);
    assert.equal(system.positions[5 * 4 + 3], 1);
    assert.equal(system.positions[6 * 4 + 3], 1);
    assert.equal(system.splitOnce[5], 1);
    assert.equal(system.splitOnce[6], 1);
});

test('completed scans write the event back into the active particle textures', () => {
    const system = new StarFormationSystem();
    const particleCount = 64;
    const textureSize = 8;
    const positions = new Float32Array(particleCount * 4);
    const velocities = new Float32Array(particleCount * 4);
    const positionTarget = { texture: { type: THREE.FloatType, data: positions } };
    const velocityTarget = { texture: { type: THREE.FloatType, data: velocities } };
    const positionVariable = {};
    const velocityVariable = {};
    const computation = {
        particleCount,
        textureSize,
        positionVariable,
        velocityVariable,
        velocityUniforms: {
            uFusionSourceIds: { value: null },
            uFusionSourceCount: { value: 0 }
        },
        gpuCompute: {
            getCurrentRenderTarget(variable) {
                return variable === positionVariable ? positionTarget : velocityTarget;
            }
        }
    };

    for (let i = 0; i < 5; i++) {
        positions.set([i * 0.1, 0, 0, 1], i * 4);
        velocities.set([0, 0, 0, 5], i * 4);
    }
    positions.set([1.5, 0, 0, 1], 5 * 4);
    positions.set([2.5, 0, 0, 1], 6 * 4);

    const renderer = {
        readRenderTargetPixels(target, _x, _y, _width, _height, buffer) {
            buffer.set(target.texture.data);
        },
        copyTextureToTexture(position, source, destination) {
            const offset = (position.y * textureSize + position.x) * 4;
            destination.data.set(source.image.data, offset);
        }
    };
    const controller = {
        starFormationEnabled: true,
        gasFraction: 0.3,
        interactionRate: 0.5,
        starFormationDensityThreshold: 3,
        starFormationHoldMyr: 15,
        starFormationEfficiency: 0.6,
        stickyRadius: 1,
        gravity: 1,
        timeStep: 0.001
    };

    for (let i = 0; i < 30; i++) system.update(renderer, computation, controller, 0);
    for (let i = 0; i < 30; i++) system.update(renderer, computation, controller, 100);

    assert.equal(system.eventCount, 1);
    assert.ok(positions[3] > 0.1 && positions[3] < 0.5);
    assert.ok(positions[7] > 0.1 && positions[7] < 0.5);
    assert.ok(positions[11] > 0.1 && positions[11] < 0.5);
    assert.equal(positions[5 * 4 + 3], 1);
    assert.equal(positions[6 * 4 + 3], 1);
    assert.equal(computation.velocityUniforms.uFusionSourceCount.value, 3);
    const sourceIds = computation.velocityUniforms.uFusionSourceIds.value.image.data;
    assert.deepEqual([sourceIds[0], sourceIds[4], sourceIds[8]], [0, 1, 2]);
});

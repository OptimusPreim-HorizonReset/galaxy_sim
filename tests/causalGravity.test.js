import assert from 'node:assert/strict';
import test from 'node:test';
import { QUALITY, SIMULATION_TYPE } from '../src/config/constants.js';
import { createPreset } from '../src/config/presets.js';
import { myrPerSecToTimeStep } from '../src/config/units.js';
import { CausalGravitySimulation } from '../src/simulation/causalGravity.js';

function createController(type = SIMULATION_TYPE.GALAXY) {
    const controller = createPreset(type, QUALITY.NORMAL);
    controller.numberOfStars = 16;
    controller.timeStep = myrPerSecToTimeStep(
        type === SIMULATION_TYPE.GALAXY_COLLISION ? 0.3 : 0.1
    );
    controller.gravityModel = 'causal';
    controller.gasFraction = 0;
    controller.haloMassFactor = 0;
    controller.blackHoleForce = 1;
    return controller;
}

test('causal reference advances a low-count collisionless galaxy with finite state', () => {
    const simulation = new CausalGravitySimulation(createController());
    const didStep = simulation.step();

    assert.equal(didStep, true);
    assert.ok(simulation.simulatedMyr > 0);
    assert.ok(simulation.lastSubstepCount >= 1);
    for (const value of simulation.positionData) assert.ok(Number.isFinite(value));
    for (const value of simulation.velocities) assert.ok(Number.isFinite(value));
});

test('causal Einasto halo uses bounded mass-weighted particles from a density-recovering DF', () => {
    const controller = createController();
    controller.numberOfStars = 64;
    controller.haloMassFactor = 2;
    const simulation = new CausalGravitySimulation(controller);
    let haloCount = 0;
    let haloMass = 0;
    let maximumHaloRadius = 0;

    for (let particle = 0; particle < simulation.particleCount; particle++) {
        const positionOffset = particle * 4;
        const velocityOffset = particle * 3;
        if (simulation.positionData[positionOffset + 3] < 2.5) continue;
        haloCount++;
        haloMass += simulation.masses[particle];
        maximumHaloRadius = Math.max(
            maximumHaloRadius,
            Math.hypot(
                simulation.positionData[positionOffset],
                simulation.positionData[positionOffset + 1],
                simulation.positionData[positionOffset + 2]
            )
        );
        assert.ok(
            Math.hypot(
                simulation.velocities[velocityOffset],
                simulation.velocities[velocityOffset + 1],
                simulation.velocities[velocityOffset + 2]
            ) < simulation.lightSpeed
        );
    }

    assert.equal(haloCount, 16);
    assert.ok(Math.abs(haloMass - 2 * 47 * simulation.haloMassFraction) < 1e-8);
    assert.ok(maximumHaloRadius <= simulation.haloOuterRadius);
    assert.ok(simulation.haloDistributionDiagnostics[0].maximumDensityRelativeError <= 0.08);
    assert.ok(simulation.haloDistributionDiagnostics[0].minimumDistribution >= 0);
    assert.equal(simulation.step(), true);
    for (const value of simulation.positionData) assert.ok(Number.isFinite(value));
});

test('causal gas is opt-in and requires its GPU SPH backend', () => {
    const controller = createController();
    controller.causalGasEnabled = true;
    controller.gasFraction = 1;
    const simulation = new CausalGravitySimulation(controller);
    let gasCount = 0;
    let thermallySeededCount = 0;
    for (let particle = 0; particle < simulation.particleCount; particle++) {
        const flag = simulation.positionData[particle * 4 + 3];
        if (flag > 0.5 && flag < 1.5) {
            gasCount++;
            if (flag > 1) thermallySeededCount++;
        }
    }

    assert.equal(gasCount, 15);
    assert.ok(thermallySeededCount > 0);
    assert.throws(() => simulation.step(), /requires the GPU particle backend/);
});

test('causal particle textures pad non-square active counts and mask their unused slots', () => {
    const controller = createController();
    controller.numberOfStars = 17;
    const simulation = new CausalGravitySimulation(controller);

    assert.equal(simulation.particleCount, 17);
    assert.equal(simulation.textureSize, 5);
    assert.equal(simulation.positionData.length, 25 * 4);
    assert.equal(simulation.particleMetadataData[16 * 4 + 3], 1);
    assert.equal(simulation.particleMetadataData[17 * 4 + 3], 0);
});

test('causal reference seeds and advances two collisionless galaxies', () => {
    const controller = createController(SIMULATION_TYPE.GALAXY_COLLISION);
    const simulation = new CausalGravitySimulation(controller);
    const blackHoles = [];
    for (let particle = 0; particle < simulation.particleCount; particle++) {
        const offset = particle * 4;
        if (simulation.positionData[offset + 3] === 2) {
            blackHoles.push([
                simulation.positionData[offset],
                simulation.positionData[offset + 1],
                simulation.positionData[offset + 2]
            ]);
        }
    }

    assert.equal(blackHoles.length, 2);
    const separation = Math.hypot(
        blackHoles[0][0] - blackHoles[1][0],
        blackHoles[0][1] - blackHoles[1][1],
        blackHoles[0][2] - blackHoles[1][2]
    );
    assert.ok(separation > controller.radius * 3);
    assert.equal(simulation.step(), true);
    for (const value of simulation.positionData) assert.ok(Number.isFinite(value));
    for (const value of simulation.velocities) assert.ok(Number.isFinite(value));
});

test('causal reference rejects unsupported modes and oversized particle sets', () => {
    const controller = createController();
    controller.typeOfSimulation = SIMULATION_TYPE.UNIVERSE;
    assert.throws(() => new CausalGravitySimulation(controller), /galaxy and collision modes only/);

    const oversized = createController();
    oversized.numberOfStars = 1024;
    assert.throws(() => new CausalGravitySimulation(oversized), /requires 4-512 particles/);
});

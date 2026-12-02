import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three';
import {
    getElementByAtomicNumber,
    getElementSpawnProfile,
    MAX_DIRECT_GAS_ATOMIC_NUMBER
} from '../src/config/elementalSpecies.js';
import {
    createParticleMetadataData,
    createParticleStateData
} from '../src/simulation/particleMetadata.js';
import {
    planFormationBudget,
    splitGasPair,
    sphSphereIntersectionOverUnion,
    StarFormationSystem
} from '../src/simulation/starFormation.js';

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

test('causal star formation thresholds use SPH density instead of the velocity energy-rate channel', () => {
    const system = new StarFormationSystem();
    system.ensureBuffers(1);
    system.positions.set([0, 0, 0, 1.1]);
    system.velocities.set([0, 0, 0, -0.5]);
    system.gasDensity[0] = 5;
    system.useExternalGasDensity = true;
    system.hasDensity[0] = 1;
    system.previousDensity[0] = 5;

    const candidates = system.updateDensityHistory(1, {
        starFormationDensityThreshold: 4,
        starFormationHoldMyr: 1
    }, 2);

    assert.deepEqual(candidates, [0]);
    assert.equal(system.previousDensity[0], 5);
    system.dispose();
});

test('elemental gas event selects a type, grows storage and creates its full constellation', () => {
    const system = new StarFormationSystem();
    const initialCapacity = 16;
    system.ensureBuffers(initialCapacity);
    for (let particle = 0; particle < 5; particle++) {
        system.positions.set([particle * 0.05, 0, 0, 1], particle * 4);
        system.velocities.set([0.1, 0, 0, 0], particle * 4);
        system.denseTimeMyr[particle] = 20;
        system.previousDensity[particle] = 5;
        system.hasDensity[particle] = 1;
    }

    const metadata = createParticleMetadataData(system.positions, 1);
    const state = createParticleStateData(system.positions);
    const computation = {
        particleCount: initialCapacity,
        capacity: initialCapacity,
        particleMetadataData: metadata,
        particleStateData: state,
        setParticleCount(count) {
            this.particleCount = count;
        },
        growParticleStorage(_renderer, count, positions, velocities, nextMetadata, nextState) {
            const side = Math.ceil(Math.sqrt(Math.max(count, this.capacity * 1.5)));
            this.capacity = side * side;
            this.particleCount = count;
            this.textureSize = side;
            this.particleMetadataData = new Float32Array(this.capacity * 4);
            this.particleStateData = new Float32Array(this.capacity * 4);
            this.particleMetadataData.set(nextMetadata);
            this.particleStateData.set(nextState);
            assert.equal(positions.length, count * 4);
            assert.equal(velocities.length, count * 4);
            assert.equal(nextState.length, count * 4);
        }
    };
    const controller = {
        elementalStarSpawningEnabled: true,
        elementSpawnSeed: 1,
        starFormationHoldMyr: 15,
        stickyRadius: 1,
        softening: 0.01,
        gravity: 1,
        timeStep: 0.001
    };

    const changes = system.createEvents([0], initialCapacity, controller, 100, {}, computation);
    const helium = getElementByAtomicNumber(2);
    const expectedProfile = getElementSpawnProfile(2, system.lastElementSpawn.heliumAnchorCount);

    assert.equal(system.eventCount, 1);
    assert.ok(system.lastElementSpawn.atomicNumber <= 26);
    assert.equal(system.lastElementSpawn.atomicNumber, helium.atomicNumber);
    assert.equal(changes.size, expectedProfile.count);
    assert.equal(
        computation.particleCount,
        initialCapacity + expectedProfile.count - 5
    );
    assert.ok(computation.capacity >= computation.particleCount);
    assert.ok(Math.abs(system.positions[3] - 0.49) < 1e-6);
    assert.equal(computation.particleMetadataData[0], helium.atomicNumber);
    assert.equal(computation.particleMetadataData[1], helium.relativeMass);
    assert.ok(Array.from(changes).every((index) =>
        Math.abs(system.positions[index * 4 + 3] - 0.49) < 1e-6));
    assert.ok(Array.from(changes).every((index) =>
        Math.abs(system.velocities[index * 4] - 0.1) < 1e-6
        && Math.abs(system.velocities[index * 4 + 1]) < 1e-6
        && Math.abs(system.velocities[index * 4 + 2]) < 1e-6));
});

test('elemental event follows the gas color transition as the glow threshold changes', () => {
    const formFromPreferredCondensation = (gasDensityScale, groups) => {
        const system = new StarFormationSystem();
        system.ensureBuffers(16);
        system.positions.set([0, 0, 0, 2], 0);
        const candidates = [];
        for (const group of groups) {
            for (let particle = group.first; particle < group.first + 5; particle++) {
                system.positions.set([
                    group.centerX + (particle - group.first) * 0.05,
                    0,
                    0,
                    1
                ], particle * 4);
                system.denseTimeMyr[particle] = 20;
                system.previousDensity[particle] = group.density;
                candidates.push(particle);
            }
        }

        let selectedSources = [];
        system.createElementEvent = (sourceIds) => {
            selectedSources = [...sourceIds];
            return { indices: [] };
        };
        system.createEvents(
            candidates,
            16,
            {
                elementalStarSpawningEnabled: true,
                elementSpawnSeed: 1,
                gasDensityScale,
                starFormationHoldMyr: 15,
                stickyRadius: 1,
                softening: 0.01
            },
            100,
            {},
            { particleCount: 16 }
        );
        const centerX = selectedSources.reduce(
            (sum, particle) => sum + system.positions[particle * 4], 0
        ) / selectedSources.length;
        system.dispose();
        return centerX;
    };
    const groups = [
        { first: 1, centerX: 2, density: 30 },
        { first: 6, centerX: 20, density: 12 },
        { first: 11, centerX: 40, density: 5 }
    ];

    assert.ok(formFromPreferredCondensation(10, groups) > 39);
    assert.ok(formFromPreferredCondensation(20, groups) > 19
        && formFromPreferredCondensation(20, groups) < 21);
    assert.ok(formFromPreferredCondensation(40, groups) > 1
        && formFromPreferredCondensation(40, groups) < 3);

    const comparableCondensations = [
        { first: 1, centerX: 2, density: 12 },
        { first: 6, centerX: 20, density: 16 }
    ];
    assert.ok(formFromPreferredCondensation(20, comparableCondensations) < 3);
    assert.ok(formFromPreferredCondensation(22, comparableCondensations) > 19);
});

test('heavy elements form sporadically from bound element particles with inherited flow and conserved mass', () => {
    const system = new StarFormationSystem();
    system.ensureBuffers(4);
    system.positions.set([
        -0.01, 0, 0, 0.49,
        0.01, 0, 0, 0.49,
        0, 0, 0, 0,
        0, 0, 0, 0
    ]);
    system.velocities.set([
        0.18, 0, 0, 0,
        0.22, 0, 0, 0,
        0, 0, 0, 0,
        0, 0, 0, 0
    ]);
    const metadata = createParticleMetadataData(system.positions, 1);
    const state = createParticleStateData(system.positions);
    for (const particle of [0, 1]) {
        metadata[particle * 4] = MAX_DIRECT_GAS_ATOMIC_NUMBER;
        metadata[particle * 4 + 1] = 10;
    }
    const computation = {
        particleCount: 2,
        capacity: 4,
        particleMetadataData: metadata,
        particleStateData: state,
        setParticleCount(count) {
            this.particleCount = count;
        },
        growParticleStorage(_renderer, count, positions, velocities, nextMetadata, nextState) {
            const side = Math.ceil(Math.sqrt(Math.max(count, this.capacity * 1.5)));
            this.capacity = side * side;
            this.particleCount = count;
            this.particleMetadataData = new Float32Array(this.capacity * 4);
            this.particleStateData = new Float32Array(this.capacity * 4);
            this.particleMetadataData.set(nextMetadata);
            this.particleStateData.set(nextState);
            assert.equal(positions.length, count * 4);
            assert.equal(velocities.length, count * 4);
        }
    };
    const controller = {
        elementalFusionEnabled: true,
        elementSpawnSeed: 11,
        elementFusionRatePerMyr: 100,
        elementFusionMinimumAgeMyr: 0,
        elementFusionRadius: 1,
        gravity: 1,
        softening: 0.01,
        stickyRadius: 1
    };

    const changes = system.createFusionEvents(2, 1, 1, controller, {}, computation);
    const fusedParticles = [...changes];
    const fusedCount = system.lastFusionEvent.particleCount;
    const fusedMass = fusedParticles.reduce(
        (sum, particle) => sum + computation.particleMetadataData[particle * 4 + 1],
        0
    );
    const momentum = fusedParticles.reduce(
        (sum, particle) => sum + computation.particleMetadataData[particle * 4 + 1]
            * system.velocities[particle * 4],
        0
    );
    const maximumRelativeSpeed = Math.max(...fusedParticles.map((particle) =>
        Math.hypot(
            system.velocities[particle * 4] - 0.2,
            system.velocities[particle * 4 + 1],
            system.velocities[particle * 4 + 2]
        )));
    let maximumPairwiseRelativeSpeed = 0;
    for (let first = 0; first < fusedParticles.length; first++) {
        for (let second = first + 1; second < fusedParticles.length; second++) {
            const firstOffset = fusedParticles[first] * 4;
            const secondOffset = fusedParticles[second] * 4;
            maximumPairwiseRelativeSpeed = Math.max(
                maximumPairwiseRelativeSpeed,
                Math.hypot(
                    system.velocities[firstOffset] - system.velocities[secondOffset],
                    system.velocities[firstOffset + 1] - system.velocities[secondOffset + 1],
                    system.velocities[firstOffset + 2] - system.velocities[secondOffset + 2]
                )
            );
        }
    }

    assert.equal(system.fusionEventCount, 1);
    assert.equal(system.lastFusionEvent.atomicNumber, 52);
    assert.ok(fusedCount >= 3 && fusedCount <= 5);
    assert.ok(fusedParticles.every((particle) => computation.particleMetadataData[particle * 4] === 52));
    assert.ok(fusedParticles.every((particle) => computation.particleMetadataData[particle * 4 + 1] < 10));
    assert.ok(Math.abs(fusedMass - 20) < 1e-5);
    assert.ok(Math.abs(momentum - 4) < 1e-5);
    assert.ok(maximumRelativeSpeed <= system.lastFusionEvent.localEscapeSpeed * 0.1 + 1e-8);
    assert.ok(maximumPairwiseRelativeSpeed <= system.lastFusionEvent.localEscapeSpeed * 0.1 + 1e-8);
    assert.ok(maximumPairwiseRelativeSpeed <= system.lastFusionEvent.clusterRadius * 0.3 + 1e-8);
    assert.ok(
        system.lastFusionEvent.maximumInternalStepDisplacement
            <= system.lastFusionEvent.clusterRadius * 0.01 + 1e-8
    );
    assert.ok(maximumPairwiseRelativeSpeed <= system.lastFusionEvent.escapeSpeed * 0.8 + 1e-8);
    assert.ok(system.lastFusionEvent.clusterRadius < 0.02);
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

test('SPH sphere overlap uses exact intersection-over-union geometry', () => {
    assert.equal(sphSphereIntersectionOverUnion(1, 1, 0), 1);
    assert.equal(sphSphereIntersectionOverUnion(1, 1, 2), 0);
    assert.ok(sphSphereIntersectionOverUnion(1, 1, 0.4) >= 0.5);
    assert.ok(sphSphereIntersectionOverUnion(1, 1, 0.5) >= 0.4);
    assert.ok(sphSphereIntersectionOverUnion(1, 0.5, 0.25) < 0.2);
});

test('bound gas merger scans adapt to particle count and reset when disabled', () => {
    const system = new StarFormationSystem();

    assert.equal(system.shouldScanGasMergers(true, 15000), false);
    assert.equal(system.shouldScanGasMergers(true, 15000), true);
    assert.equal(system.shouldScanGasMergers(true, 100000), false);
    assert.equal(system.shouldScanGasMergers(true, 100000), false);
    assert.equal(system.shouldScanGasMergers(true, 100000), false);
    assert.equal(system.shouldScanGasMergers(true, 100000), true);
    assert.equal(system.shouldScanGasMergers(false), false);
    assert.equal(system.shouldScanGasMergers(true, 15000), false);
    assert.equal(system.shouldScanGasMergers(true, 15000), true);
});

test('diffuse gas merger waits 250 Myr and conserves mass, momentum, and total energy', () => {
    const system = new StarFormationSystem();
    system.ensureBuffers(4);
    system.positions.set([0, 0, 0, 1, 0.4, 0, 0, 1], 0);
    system.velocities.set([0.2, 0, 0, 0.2, -0.1, 0, 0, 0.2], 0);
    const metadata = createParticleMetadataData(system.positions, 1);
    const state = createParticleStateData(system.positions);
    const computation = { particleMetadataData: metadata, particleStateData: state };
    const controller = {
        gasMergeSmoothingLength: 1,
        gasMergeIoUThreshold: 0.5,
        gasMergeHysteresisFraction: 0.2,
        gasMergePersistenceMyr: 250,
        gasSoundSpeed: 1,
        gravity: 1,
        softening: 0.1,
        starFormationDensityThreshold: 1,
        smbhFormationDensityMultiplier: 2,
        smbhFormationHoldMyr: 30
    };

    assert.equal(system.mergeGasParticles(4, controller, 0, computation).size, 0);
    system.positions[4] = 0.5;
    assert.equal(system.mergeGasParticles(4, controller, 100, computation).size, 0);
    assert.equal(system.gasPairPersistence.size, 1);
    assert.deepEqual([...system.mergeGasParticles(4, controller, 250, computation)], [0, 1]);

    const totalKineticBefore = 0.5 * (0.2 ** 2 + 0.1 ** 2);
    const distance = 0.5;
    const bindingBefore = -1 / Math.sqrt(distance ** 2 + 0.1 ** 2);
    const centerKineticAfter = 0.5 * 2 * 0.05 ** 2;
    const totalEnergyAfter = centerKineticAfter + state[1] + state[2];
    assert.equal(metadata[1], 2);
    assert.equal(system.positions[3], 1);
    assert.equal(system.positions[7], 0);
    assert.equal(metadata[7], 0);
    assert.ok(Math.abs(2 * system.velocities[0] - 0.1) < 1e-6);
    assert.ok(Math.abs(totalEnergyAfter - (totalKineticBefore + bindingBefore)) < 1e-6);
});

test('dense bound gas promotes into a variable-mass black hole', () => {
    const system = new StarFormationSystem();
    system.ensureBuffers(2);
    system.positions.set([0, 0, 0, 1, 0.1, 0, 0, 1]);
    system.velocities.set([0, 0, 0, 5, 0, 0, 0, 5]);
    system.denseTimeMyr.fill(40);
    const metadata = createParticleMetadataData(system.positions, 1);
    const state = createParticleStateData(system.positions);
    const changes = system.mergeGasParticles(2, {
        gasMergeSmoothingLength: 1,
        gasMergeIoUThreshold: 0.5,
        gasMergeHysteresisFraction: 0.2,
        gasMergePersistenceMyr: 250,
        gasSoundSpeed: 1,
        gravity: 1,
        softening: 0.1,
        starFormationDensityThreshold: 1,
        smbhFormationDensityMultiplier: 2,
        smbhFormationHoldMyr: 30
    }, 40, { particleMetadataData: metadata, particleStateData: state });

    assert.deepEqual([...changes], [0, 1]);
    assert.equal(system.positions[3], 2);
    assert.equal(metadata[1], 2);
    assert.equal(state[0], 1);
    assert.equal(metadata[7], 0);
});

test('particle buffer growth preserves density, dwell, and split history', () => {
    const system = new StarFormationSystem();
    system.ensureBuffers(2);
    system.positions[0] = 3;
    system.velocities[1] = 4;
    system.hasDensity[0] = 1;
    system.previousDensity[0] = 5;
    system.denseTimeMyr[0] = 250;
    system.splitOnce[1] = 1;
    system.lastScanMyr = 100;
    system.ensureBuffers(4);

    assert.equal(system.positions[0], 3);
    assert.equal(system.velocities[1], 4);
    assert.equal(system.hasDensity[0], 1);
    assert.equal(system.previousDensity[0], 5);
    assert.equal(system.denseTimeMyr[0], 250);
    assert.equal(system.splitOnce[1], 1);
    assert.equal(system.lastScanMyr, 100);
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

test('completed gas-merger scans write conserved state and inactive masks to active textures', () => {
    const system = new StarFormationSystem();
    const particleCount = 4;
    const textureSize = 2;
    const positions = new Float32Array([
        0, 0, 0, 1,
        0.4, 0, 0, 1,
        4, 0, 0, 0,
        5, 0, 0, 0
    ]);
    const velocities = new Float32Array([
        0.2, 0, 0, 0.2,
        -0.1, 0, 0, 0.2,
        0, 0, 0, 0,
        0, 0, 0, 0
    ]);
    const metadata = createParticleMetadataData(positions, 1);
    const state = createParticleStateData(positions);
    const positionTarget = { texture: { type: THREE.FloatType, data: positions } };
    const velocityTarget = { texture: { type: THREE.FloatType, data: velocities } };
    const positionVariable = {};
    const velocityVariable = {};
    const computation = {
        particleCount,
        capacity: particleCount,
        textureSize,
        positionVariable,
        velocityVariable,
        particleMetadataData: metadata,
        particleStateData: state,
        particleMetadataTexture: { needsUpdate: false },
        particleStateTexture: { needsUpdate: false },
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
        starFormationEnabled: false,
        gasMergersEnabled: true,
        gasFraction: 1,
        starFormationDensityThreshold: 1,
        starFormationHoldMyr: 15,
        gasMergeSmoothingLength: 1,
        gasMergeIoUThreshold: 0.5,
        gasMergeHysteresisFraction: 0.2,
        gasMergePersistenceMyr: 250,
        gasSoundSpeed: 1,
        smbhFormationDensityMultiplier: 2,
        smbhFormationHoldMyr: 30,
        gravity: 1,
        softening: 0.1,
        stickyRadius: 1,
        fusionFeedbackDurationMyr: 30
    };

    for (let scan = 0; scan < 30; scan++) system.update(renderer, computation, controller, 0);
    for (let scan = 0; scan < 30; scan++) system.update(renderer, computation, controller, 100);
    for (let scan = 0; scan < 30; scan++) system.update(renderer, computation, controller, 350);
    for (let scan = 0; scan < 30; scan++) system.update(renderer, computation, controller, 600);
    for (let scan = 0; scan < 30; scan++) system.update(renderer, computation, controller, 850);

    assert.equal(system.eventCount, 0);
    assert.equal(metadata[1], 2);
    assert.equal(metadata[7], 0);
    assert.equal(positions[3], 1);
    assert.equal(positions[7], 0);
    assert.ok(Math.abs(velocities[0] * metadata[1] - 0.1) < 1e-6);
    assert.equal(computation.particleMetadataTexture.needsUpdate, true);
    assert.equal(computation.particleStateTexture.needsUpdate, true);
});

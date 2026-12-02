import * as THREE from 'three';
import { QUALITY, SIMULATION_TYPE } from '../../src/config/constants.js';
import { createPreset } from '../../src/config/presets.js';
import { myrPerSecToTimeStep } from '../../src/config/units.js';
import { getElementSpawnProfile } from '../../src/config/elementalSpecies.js';
import { CausalGravitySimulation } from '../../src/simulation/causalGravity.js';
import { createCausalComputation } from '../../src/simulation/causalGravityApp.js';
import { HaloAnchorSummary } from '../../src/simulation/haloAnchorSummary.js';
import { createComputation, stepSemiImplicit, syncDynamicUniforms } from '../../src/simulation/gpuComputation.js';
import { RetardedMetricFieldGPU } from '../../src/simulation/causalMetricGpu.js';
import { CausalParticleGPU } from '../../src/simulation/causalParticleGpu.js';
import { FullScreenQuad } from 'three/examples/jsm/postprocessing/Pass.js';
import { ToneMapAndGasShader } from '../../src/rendering/toneMapGasShader.js';
import { resizeParticleGeometry } from '../../src/simulation/particles.js';
import { WebGL2PixelReadback } from '../../src/simulation/webgl2PixelReadback.js';
import { StarFormationSystem } from '../../src/simulation/starFormation.js';

function assert(condition, message) {
    if (!condition) throw new Error(message);
}

function readTexture(renderer, target, x, y, width, height) {
    const pixels = new Float32Array(width * height * 4);
    renderer.readRenderTargetPixels(target, x, y, width, height, pixels);
    return pixels;
}

function comparePixels(source, copied) {
    let maximumError = 0;
    for (let i = 0; i < source.length; i++) {
        maximumError = Math.max(maximumError, Math.abs(source[i] - copied[i]));
    }
    return maximumError;
}

function compareMetricFields(renderer, metricBackend, cpuFields, gridSize) {
    let maximumAbsoluteError = 0;
    let maximumReferenceValue = 0;
    for (let group = 0; group < 3; group++) {
        const target = metricBackend.gpuCompute.getCurrentRenderTarget(metricBackend.variables[group]);
        const pixels = readTexture(renderer, target, 0, 0, gridSize, gridSize * gridSize);
        for (let channel = 0; channel < 4; channel++) {
            const component = group * 4 + channel;
            if (component >= cpuFields.length) continue;
            for (let cell = 0; cell < cpuFields[component].length; cell++) {
                const reference = cpuFields[component][cell];
                maximumReferenceValue = Math.max(maximumReferenceValue, Math.abs(reference));
                maximumAbsoluteError = Math.max(
                    maximumAbsoluteError,
                    Math.abs(pixels[cell * 4 + channel] - reference)
                );
            }
        }
    }
    return {
        maximumAbsoluteError,
        maximumRelativeToFieldMaximum: maximumAbsoluteError / Math.max(maximumReferenceValue, 1e-12)
    };
}

function compareParticlePositions(renderer, particleBackend, cpuReference, textureSize, cellSizeUnits) {
    const gpuPixels = readTexture(
        renderer,
        particleBackend.gpuCompute.getCurrentRenderTarget(particleBackend.positionVariable),
        0,
        0,
        textureSize,
        textureSize
    );
    let maximumErrorInCells = 0;
    for (let particle = 0; particle < cpuReference.particleCount; particle++) {
        for (let axis = 0; axis < 3; axis++) {
            const offset = particle * 4 + axis;
            maximumErrorInCells = Math.max(
                maximumErrorInCells,
                Math.abs(gpuPixels[offset] - cpuReference.positionData[offset]) / cellSizeUnits
            );
        }
    }
    return maximumErrorInCells;
}

function percentile(samples, fraction) {
    if (samples.length === 0) return null;
    const sorted = [...samples].sort((a, b) => a - b);
    return sorted[Math.ceil(fraction * sorted.length) - 1];
}

function createGpuTimer(gl) {
    const extension = gl.getExtension('EXT_disjoint_timer_query_webgl2');
    if (!extension) return null;

    return async (measure) => {
        const query = gl.createQuery();
        const cpuStart = performance.now();
        gl.beginQuery(extension.TIME_ELAPSED_EXT, query);
        measure();
        const cpuMilliseconds = performance.now() - cpuStart;
        gl.endQuery(extension.TIME_ELAPSED_EXT);
        while (!gl.getQueryParameter(query, gl.QUERY_RESULT_AVAILABLE)) {
            await new Promise((resolve) => setTimeout(resolve, 10));
        }
        const disjoint = gl.getParameter(extension.GPU_DISJOINT_EXT);
        const gpuMilliseconds = disjoint
            ? null
            : gl.getQueryParameter(query, gl.QUERY_RESULT) / 1e6;
        gl.deleteQuery(query);
        return { cpuMilliseconds, gpuMilliseconds };
    };
}

async function profileNewtonianPreset(renderer, gpuTimer, type) {
    const controller = createPreset(type, QUALITY.NORMAL);
    controller.gasFraction = 0;
    controller.haloMassFactor = 0;
    const computation = createComputation(renderer, controller, QUALITY.NORMAL);
    try {
        syncDynamicUniforms(computation, controller);
        for (let warmup = 0; warmup < 2; warmup++) {
            assert(stepSemiImplicit(computation), 'Newtonian warm-up step did not complete in one tile.');
        }

        const cpuSubmitMs = [];
        const gpuStepMs = [];
        for (let step = 0; step < 6; step++) {
            const measure = () => {
                assert(stepSemiImplicit(computation), 'Newtonian benchmark step did not complete in one tile.');
            };
            const timing = gpuTimer
                ? await gpuTimer(measure)
                : (() => {
                    const start = performance.now();
                    measure();
                    return { cpuMilliseconds: performance.now() - start, gpuMilliseconds: null };
                })();
            cpuSubmitMs.push(timing.cpuMilliseconds);
            if (timing.gpuMilliseconds !== null) gpuStepMs.push(timing.gpuMilliseconds);
        }

        const activeTextureSide = Math.ceil(Math.sqrt(computation.particleCount));
        const sourceSide = Math.ceil(activeTextureSide * controller.interactionRate);
        return {
            type,
            particleCount: computation.particleCount,
            interactionRate: controller.interactionRate,
            estimatedPairInteractionsPerStep: computation.particleCount * sourceSide * sourceSide,
            meanCpuSubmitMs: cpuSubmitMs.reduce((sum, value) => sum + value, 0) / cpuSubmitMs.length,
            p95CpuSubmitMs: percentile(cpuSubmitMs, 0.95),
            meanGpuStepMs: gpuStepMs.length > 0
                ? gpuStepMs.reduce((sum, value) => sum + value, 0) / gpuStepMs.length
                : null,
            p95GpuStepMs: percentile(gpuStepMs, 0.95)
        };
    } finally {
        computation.dispose();
    }
}

async function profileFullSimulation(renderer, gpuTimer) {
    const controller = createPreset(SIMULATION_TYPE.GALAXY, QUALITY.NORMAL);
    controller.numberOfStars = 256;
    controller.timeStep = myrPerSecToTimeStep(0.1);
    controller.gravityModel = 'causal';
    controller.gasFraction = 0;
    controller.haloMassFactor = 2;
    controller.blackHoleForce = 1;

    const simulation = new CausalGravitySimulation(controller);
    const particleBackend = new CausalParticleGPU(renderer, simulation);
    const metricBackend = new RetardedMetricFieldGPU(renderer, simulation.grid);
    simulation.setParticleBackend(particleBackend);
    simulation.setMetricBackend(metricBackend);
    try {
        simulation.resetSourceHistoryFromParticleBackend();
        metricBackend.evaluate(0, simulation.grid);
        metricBackend.evaluate(0, simulation.grid);
        simulation.step();

        const cpuMilliseconds = [];
        const gpuMilliseconds = [];
        for (let step = 0; step < 16; step++) {
            const measure = () => simulation.step();
            const timing = gpuTimer
                ? await gpuTimer(measure)
                : (() => {
                    const start = performance.now();
                    measure();
                    return { cpuMilliseconds: performance.now() - start, gpuMilliseconds: null };
                })();
            cpuMilliseconds.push(timing.cpuMilliseconds);
            if (timing.gpuMilliseconds !== null) gpuMilliseconds.push(timing.gpuMilliseconds);
        }

        return {
            measuredFullSteps: cpuMilliseconds.length,
            historyCapacity: metricBackend.historyCapacity,
            haloParticleCount: simulation.darkMatterParticleCount,
            representedEinastoMassFraction: simulation.haloMassFraction,
            haloDensityRecoveryError: Math.max(...simulation.haloDistributionDiagnostics
                .map((diagnostic) => diagnostic.maximumDensityRelativeError)),
            meanCpuStepMs: cpuMilliseconds.reduce((sum, value) => sum + value, 0) / cpuMilliseconds.length,
            p95CpuStepMs: percentile(cpuMilliseconds, 0.95),
            meanGpuStepMs: gpuMilliseconds.length > 0
                ? gpuMilliseconds.reduce((sum, value) => sum + value, 0) / gpuMilliseconds.length
                : null,
            p95GpuStepMs: percentile(gpuMilliseconds, 0.95),
            historyStorageIncludingInitialMiB:
                (3 * 3 * simulation.grid.cellCount * 4 * 4 * metricBackend.historyCapacity) / (1024 * 1024)
        };
    } finally {
        simulation.dispose();
    }
}

async function testGpuCollisionMode(renderer, gpuTimer) {
    const controller = createPreset(SIMULATION_TYPE.GALAXY_COLLISION, QUALITY.NORMAL);
    controller.numberOfStars = 256;
    controller.timeStep = myrPerSecToTimeStep(0.3);
    controller.gravityModel = 'causal';
    controller.gasFraction = 0;
    controller.haloMassFactor = 3;
    controller.blackHoleForce = 1;

    const computation = createCausalComputation(renderer, controller);
    try {
        const simulation = computation.causalSimulation;
        const haloDensityRecoveryError = Math.max(...simulation.haloDistributionDiagnostics
            .map((diagnostic) => diagnostic.maximumDensityRelativeError));
        assert(
            haloDensityRecoveryError <= 0.08,
            `Collision halo density recovery exceeded tolerance: ${haloDensityRecoveryError}`
        );
        assert(
            simulation.haloDistributionDiagnostics.every((diagnostic) => diagnostic.minimumDistribution >= 0),
            'Collision halo Eddington distribution is not non-negative.'
        );
        const blackHoleCount = simulation.positionData.reduce((count, value, index) =>
            index % 4 === 3 && value === 2 ? count + 1 : count, 0);
        assert(blackHoleCount === 2, `Expected two moving central particles, found ${blackHoleCount}.`);
        let haloCount = 0;
        let haloMass = 0;
        for (let particle = 0; particle < simulation.particleCount; particle++) {
            const offset = particle * 4;
            if (simulation.positionData[offset + 3] < 2.5) continue;
            haloCount++;
            haloMass += simulation.masses[particle];
        }
        assert(haloCount === 64, `Expected 64 dynamic halo particles, found ${haloCount}.`);

        const cpuReference = new CausalGravitySimulation(controller);
        cpuReference.positionData.set(simulation.positionData);
        cpuReference.velocities.set(simulation.velocities);
        cpuReference.masses.set(simulation.masses);
        cpuReference.grid.clearStressEnergyHistory();
        cpuReference._recordSource(0, true);
        cpuReference.grid.evaluateRetardedMetric(0, {
            softeningUnits: cpuReference.grid.softeningUnits
        });
        const initialMetricComparison = compareMetricFields(
            renderer,
            simulation.metricBackend,
            cpuReference.grid.current,
            simulation.grid.size
        );
        assert(
            initialMetricComparison.maximumRelativeToFieldMaximum <= 0.03,
            `Collision halo GPU/CPU metric mismatch: ${initialMetricComparison.maximumRelativeToFieldMaximum}`
        );
        assert(computation.step(), 'Causal collision warmup step did not advance.');
        const cpuStepTimes = [];
        const gpuStepTimes = [];
        for (let step = 0; step < 16; step++) {
            const measure = () => {
                assert(computation.step(), `Causal collision step ${step + 1} did not advance.`);
            };
            const timing = gpuTimer
                ? await gpuTimer(measure)
                : (() => {
                    const start = performance.now();
                    measure();
                    return { cpuMilliseconds: performance.now() - start, gpuMilliseconds: null };
                })();
            cpuStepTimes.push(timing.cpuMilliseconds);
            if (timing.gpuMilliseconds !== null) gpuStepTimes.push(timing.gpuMilliseconds);
        }
        assert(simulation.grid.sourceHistory.length === 0, 'Collision mode created a CPU source history.');
        assert(!simulation.cpuParticleStateCurrent, 'Collision particle state did not remain on the GPU.');
        return {
            particleCount: simulation.particleCount,
            blackHoleCount,
            haloParticleCount: haloCount,
            haloMass,
            representedEinastoMassFraction: simulation.haloMassFraction,
            haloDensityRecoveryError,
            initialHaloMetricRelativeError: initialMetricComparison.maximumRelativeToFieldMaximum,
            gridSize: simulation.grid.size,
            historyCapacity: simulation.metricBackend.historyCapacity,
            recordedFrames: simulation.metricBackend.historyRecords.length,
            meanGpuStepMs: gpuStepTimes.length > 0
                ? gpuStepTimes.reduce((sum, value) => sum + value, 0) / gpuStepTimes.length
                : null,
            p95GpuStepMs: percentile(gpuStepTimes, 0.95),
            meanCpuStepMs: cpuStepTimes.reduce((sum, value) => sum + value, 0) / cpuStepTimes.length
        };
    } finally {
        computation.dispose();
    }
}

function readGasConservedState(renderer, simulation, particleBackend) {
    const positionPixels = readTexture(
        renderer,
        particleBackend.gpuCompute.getCurrentRenderTarget(particleBackend.positionVariable),
        0,
        0,
        simulation.textureSize,
        simulation.textureSize
    );
    const velocityPixels = readTexture(
        renderer,
        particleBackend.gpuCompute.getCurrentRenderTarget(particleBackend.velocityVariable),
        0,
        0,
        simulation.textureSize,
        simulation.textureSize
    );
    let gasMass = 0;
    let thermalEnergy = 0;
    let kineticEnergy = 0;
    let totalEnergy = 0;
    const momentum = [0, 0, 0];
    for (let particle = 0; particle < simulation.particleCount; particle++) {
        const offset = particle * 4;
        const energy = positionPixels[offset + 3];
        if (energy <= 0.5 || energy >= 1.5) continue;
        const specificEnergy = Math.max(0, (energy - 1) * simulation.gasEnergyScale);
        const vx = velocityPixels[offset];
        const vy = velocityPixels[offset + 1];
        const vz = velocityPixels[offset + 2];
        gasMass += 1;
        thermalEnergy += specificEnergy;
        kineticEnergy += 0.5 * (vx * vx + vy * vy + vz * vz);
        momentum[0] += vx;
        momentum[1] += vy;
        momentum[2] += vz;
    }
    totalEnergy = thermalEnergy + kineticEnergy;
    return { gasMass, thermalEnergy, kineticEnergy, totalEnergy, momentum };
}

function testConservativeGasHydrodynamics(renderer) {
    const controller = createPreset(SIMULATION_TYPE.GALAXY, QUALITY.NORMAL);
    controller.numberOfStars = 16;
    controller.timeStep = myrPerSecToTimeStep(0.15);
    controller.gravityModel = 'causal';
    controller.causalGasEnabled = true;
    controller.gasFraction = 1;
    controller.haloMassFactor = 0;
    controller.blackHoleForce = 1;

    const simulation = new CausalGravitySimulation(controller);
    controller.gravity = 0;
    simulation.grid.gravitationalConstant = 0;
    for (let particle = 1; particle < simulation.particleCount; particle++) {
        const offset = particle * 4;
        const velocityOffset = particle * 3;
        const index = particle - 1;
        const column = index % 5;
        const row = Math.floor(index / 5);
        const x = (column - 2) * 0.3;
        const y = (row - 1) * 0.3;
        const z = (index % 2 === 0 ? 1 : -1) * 0.2;
        simulation.positionData[offset] = x;
        simulation.positionData[offset + 1] = y;
        simulation.positionData[offset + 2] = z;
        simulation.positionData[offset + 3] = 1 + 0.01;
        simulation.velocities[velocityOffset] = -0.2 * x;
        simulation.velocities[velocityOffset + 1] = -0.2 * y;
        simulation.velocities[velocityOffset + 2] = -0.2 * z;
    }

    const particleBackend = new CausalParticleGPU(renderer, simulation);
    const metricBackend = new RetardedMetricFieldGPU(renderer, simulation.grid, { historyCapacity: 64 });
    simulation.setParticleBackend(particleBackend);
    simulation.setMetricBackend(metricBackend);
    try {
        simulation.resetSourceHistoryFromParticleBackend();
        metricBackend.evaluate(0, simulation.grid);
        metricBackend.evaluate(0, simulation.grid);
        const initial = readGasConservedState(renderer, simulation, particleBackend);
        assert(initial.gasMass === 15, `Expected 15 gas particles, found ${initial.gasMass}.`);
        const stressGroup1 = readTexture(
            renderer,
            particleBackend.sourceGpu.getCurrentRenderTarget(particleBackend.sourceVariables[1]),
            0,
            0,
            simulation.grid.size,
            simulation.grid.size * simulation.grid.size
        );
        const stressGroup2 = readTexture(
            renderer,
            particleBackend.sourceGpu.getCurrentRenderTarget(particleBackend.sourceVariables[2]),
            0,
            0,
            simulation.grid.size,
            simulation.grid.size * simulation.grid.size
        );
        let depositedStressTrace = 0;
        for (let cell = 0; cell < simulation.grid.cellCount; cell++) {
            depositedStressTrace += (
                stressGroup1[cell * 4]
                + stressGroup1[cell * 4 + 3]
                + stressGroup2[cell * 4 + 1]
            ) * simulation.grid.cellSizeUnits ** 3;
        }
        let expectedStressTrace = 0;
        for (let particle = 0; particle < simulation.particleCount; particle++) {
            const positionOffset = particle * 4;
            if (simulation.positionData[positionOffset + 3] <= 0.5
                || simulation.positionData[positionOffset + 3] >= 1.5) continue;
            const velocityOffset = particle * 3;
            const specificEnergy = (
                simulation.positionData[positionOffset + 3] - 1
            ) * simulation.gasEnergyScale;
            const speedSquared = simulation.velocities[velocityOffset] ** 2
                + simulation.velocities[velocityOffset + 1] ** 2
                + simulation.velocities[velocityOffset + 2] ** 2;
            expectedStressTrace += speedSquared
                + 3 * (simulation.gasAdiabaticIndex - 1) * specificEnergy;
        }
        const stressTraceRelativeError = Math.abs(depositedStressTrace - expectedStressTrace)
            / Math.max(expectedStressTrace, 1e-12);
        assert(
            stressTraceRelativeError <= 1e-3,
            `Gas pressure stress-energy trace mismatch: ${stressTraceRelativeError}.`
        );
        for (let step = 0; step < 32; step++) {
            assert(simulation.step(), `Gas SPH step ${step + 1} did not advance.`);
        }
        const final = readGasConservedState(renderer, simulation, particleBackend);
        const relativeEnergyError = Math.abs(final.totalEnergy - initial.totalEnergy) / initial.totalEnergy;
        const thermalHeating = final.thermalEnergy - initial.thermalEnergy;
        const momentumError = Math.hypot(
            final.momentum[0] - initial.momentum[0],
            final.momentum[1] - initial.momentum[1],
            final.momentum[2] - initial.momentum[2]
        );
        assert(relativeEnergyError <= 0.02, `Adiabatic SPH energy drift exceeded tolerance: ${relativeEnergyError}.`);
        assert(momentumError <= 1e-3, `Adiabatic SPH momentum drift exceeded tolerance: ${momentumError}.`);
        assert(thermalHeating > 0, 'Artificial viscosity did not convert compressive kinetic energy to heat.');
        return {
            gasParticleCount: final.gasMass,
            steps: 32,
            relativeEnergyError,
            thermalHeating,
            momentumError,
            stressTraceRelativeError,
            massAuditDeposits: particleBackend.auditStepCount
        };
    } finally {
        simulation.dispose();
    }
}

async function testCausalStarFormationDensityReadback(renderer) {
    const controller = createPreset(SIMULATION_TYPE.GALAXY, QUALITY.NORMAL);
    controller.numberOfStars = 16;
    controller.timeStep = myrPerSecToTimeStep(0.1);
    controller.gravityModel = 'causal';
    controller.causalGasEnabled = true;
    controller.gasFraction = 1;
    controller.haloMassFactor = 0;
    controller.blackHoleForce = 1;
    const computation = createCausalComputation(renderer, controller);
    const starFormation = new StarFormationSystem();
    try {
        const simulation = computation.causalSimulation;
        let gasParticle = -1;
        for (let particle = 0; particle < simulation.particleCount; particle++) {
            const role = simulation.positionData[particle * 4 + 3];
            if (role > 0.5 && role < 1.5) {
                gasParticle = particle;
                break;
            }
        }
        assert(gasParticle >= 0, 'Causal fixture did not seed a gas particle.');
        const expectedDensity = readTexture(
            renderer,
            computation.gasDensityTarget,
            0,
            0,
            computation.textureSize,
            computation.textureSize
        )[gasParticle * 4];
        const velocityPixels = readTexture(
            renderer,
            computation.gpuCompute.getCurrentRenderTarget(computation.velocityVariable),
            0,
            0,
            computation.textureSize,
            computation.textureSize
        );
        assert(expectedDensity > 0, 'Causal SPH density fixture was empty.');
        starFormation.ensureBuffers(computation.capacity);
        const scanController = {
            ...controller,
            starFormationEnabled: true,
            gasMergersEnabled: false,
            elementalFusionEnabled: false,
            starFormationDensityThreshold: 1e6,
            starFormationHoldMyr: 15
        };
        for (let scanStep = 0; scanStep < 30; scanStep++) {
            starFormation.update(renderer, computation, scanController, 0);
        }
        assert(starFormation.hasPendingReadback, 'Causal star-formation scan did not start its PBO reads.');
        for (let poll = 0; poll < 120 && starFormation.hasPendingReadback; poll++) {
            await new Promise((resolve) => setTimeout(resolve, 5));
            starFormation.update(renderer, computation, scanController, 0);
        }
        assert(!starFormation.hasPendingReadback, 'Causal star-formation density readback did not complete.');
        const observedDensity = starFormation.previousDensity[gasParticle];
        assert(
            Math.abs(observedDensity - expectedDensity) <= Math.max(1e-6, expectedDensity * 1e-5),
            `Causal star formation read density ${observedDensity}, expected SPH density ${expectedDensity}.`
        );
        assert(
            Math.abs(observedDensity - velocityPixels[gasParticle * 4 + 3])
                > Math.max(1e-6, expectedDensity * 0.1),
            'Causal density scan appears to use the velocity energy-rate channel.'
        );
        return {
            gasParticle,
            sphDensity: observedDensity,
            velocityEnergyRate: velocityPixels[gasParticle * 4 + 3]
        };
    } finally {
        starFormation.dispose();
        computation.dispose();
    }
}

async function testGasMergerWorker() {
    if (typeof Worker !== 'function') {
        return { available: false };
    }

    const worker = new Worker(
        new URL('../../src/simulation/gasMergerWorker.js', import.meta.url),
        { type: 'module' }
    );
    let requestId = 0;
    const request = (input) => new Promise((resolve, reject) => {
        const id = ++requestId;
        const timeout = setTimeout(() => reject(new Error('Gas-merger worker timed out.')), 10000);
        worker.onmessage = (event) => {
            if (event.data.id !== id) return;
            clearTimeout(timeout);
            if (event.data.error) {
                reject(new Error(event.data.error.message));
                return;
            }
            resolve(event.data);
        };
        worker.onerror = (event) => {
            clearTimeout(timeout);
            reject(new Error(event.message || 'Gas-merger worker failed.'));
        };
        const state = new Float32Array(16);
        const gasDensity = new Float32Array(4).fill(0.2);
        const denseTimeMyr = new Float32Array(4);
        const pairPersistence = input.pairPersistence
            ?? new Float64Array(0);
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
        const metadata = new Float32Array([
            0, 1, 0, 1,
            0, 1, 0, 1,
            0, 1, 0, 1,
            0, 1, 0, 1
        ]);
        worker.postMessage({
            id,
            particleCount: 4,
            positions,
            velocities,
            metadata,
            state,
            denseTimeMyr,
            gasDensity,
            pairPersistence,
            controller: {
                gasMergeSmoothingLength: 1,
                gasMergeIoUThreshold: 0.5,
                gasMergeHysteresisFraction: 0.2,
                gasMergePersistenceMyr: 250,
                gasSoundSpeed: 1,
                gasPressure: 1,
                gravity: 1,
                softening: 0.1,
                starFormationDensityThreshold: 1,
                smbhFormationDensityMultiplier: 2,
                smbhFormationHoldMyr: 30
            },
            simulatedMyr: input.simulatedMyr,
            candidateLimit: 512
        }, [
            positions.buffer,
            velocities.buffer,
            metadata.buffer,
            state.buffer,
            denseTimeMyr.buffer,
            gasDensity.buffer,
            pairPersistence.buffer
        ]);
    });

    try {
        const firstScan = await request({ simulatedMyr: 100 });
        const initialPairTimerCount = firstScan.pairPersistence.length / 4;
        assert(
            initialPairTimerCount === 1,
            `Worker did not retain the bound pair timer: ${initialPairTimerCount}.`
        );
        assert(firstScan.candidates.length === 0, 'Worker matured the pair before its persistence time.');
        const secondScan = await request({
            simulatedMyr: 350,
            pairPersistence: firstScan.pairPersistence
        });
        assert(secondScan.candidates.length === 1, 'Worker failed to mature the persistent pair.');
        assert(secondScan.candidates[0].first === 0, 'Worker returned the wrong first merger endpoint.');
        assert(secondScan.candidates[0].second === 1, 'Worker returned the wrong second merger endpoint.');
        return {
            available: true,
            pairTimers: initialPairTimerCount,
            matureCandidates: secondScan.candidates.length,
            workerScanMs: secondScan.scanMs
        };
    } finally {
        worker.terminate();
    }
}

async function testParticleTextureGrowth(renderer) {
    const controller = createPreset(SIMULATION_TYPE.GALAXY, QUALITY.NORMAL);
    controller.numberOfStars = 16;
    controller.timeStep = myrPerSecToTimeStep(0.1);
    controller.gasFraction = 0;
    const computation = createComputation(renderer, controller, QUALITY.NORMAL);
    const starFormation = new StarFormationSystem();
    const geometry = new THREE.BufferGeometry();
    resizeParticleGeometry(geometry, computation.particleCount, computation.textureSize);
    computation.onCapacityChange = (nextComputation) => {
        resizeParticleGeometry(
            geometry,
            nextComputation.particleCount,
            nextComputation.textureSize
        );
    };
    let positionTexture;
    let velocityTexture;
    let asyncReadback;
    try {
        syncDynamicUniforms(computation, controller);
        const oldPositions = readTexture(
            renderer,
            computation.gpuCompute.getCurrentRenderTarget(computation.positionVariable),
            0,
            0,
            computation.textureSize,
            computation.textureSize
        );
        const oldVelocities = readTexture(
            renderer,
            computation.gpuCompute.getCurrentRenderTarget(computation.velocityVariable),
            0,
            0,
            computation.textureSize,
            computation.textureSize
        );
        for (let particle = 0; particle < 5; particle++) {
            const offset = particle * 4;
            oldPositions.set([particle * 0.05, 0, 0, 1], offset);
            oldVelocities.set([0.1, 0, 0, 5], offset);
            computation.particleMetadataData[offset] = 1;
            computation.particleMetadataData[offset + 1] = 1;
            computation.particleMetadataData[offset + 2] = 0;
            computation.particleMetadataData[offset + 3] = 1;
        }
        for (let particle = 5; particle < 16; particle++) {
            const offset = particle * 4;
            oldPositions[offset + 3] = 0;
            computation.particleMetadataData[offset] = 0;
            computation.particleMetadataData[offset + 1] = 1;
        }
        positionTexture = new THREE.DataTexture(
            oldPositions, 4, 4, THREE.RGBAFormat, THREE.FloatType
        );
        velocityTexture = new THREE.DataTexture(
            oldVelocities, 4, 4, THREE.RGBAFormat, THREE.FloatType
        );
        positionTexture.needsUpdate = true;
        velocityTexture.needsUpdate = true;
        for (const target of computation.positionVariable.renderTargets) {
            renderer.copyTextureToTexture(new THREE.Vector2(0, 0), positionTexture, target.texture);
        }
        for (const target of computation.velocityVariable.renderTargets) {
            renderer.copyTextureToTexture(new THREE.Vector2(0, 0), velocityTexture, target.texture);
        }
        computation.particleMetadataTexture.needsUpdate = true;
        starFormation.bindComputation(computation);
        const controllerForEvents = {
            ...controller,
            elementalStarSpawningEnabled: true,
            elementSpawnSeed: 1,
            starFormationEnabled: true,
            gasMergersEnabled: false,
            gasFraction: 1,
            starFormationDensityThreshold: 3,
            starFormationHoldMyr: 15,
            stickyRadius: 1,
            softening: 0.01
        };
        for (let scan = 0; scan < 90 && starFormation.lastScanMyr === null; scan++) {
            starFormation.update(renderer, computation, controllerForEvents, 0);
            await new Promise((resolve) => requestAnimationFrame(resolve));
        }
        for (let scan = 0; scan < 120 && starFormation.eventCount === 0; scan++) {
            starFormation.update(renderer, computation, controllerForEvents, 20);
            await new Promise((resolve) => requestAnimationFrame(resolve));
        }
        const requestedCount = computation.particleCount;
        const profile = getElementSpawnProfile(2, starFormation.lastElementSpawn.heliumAnchorCount);
        assert(starFormation.lastElementSpawn.atomicNumber === 2, 'Seeded element draw was not helium.');
        assert(starFormation.eventCount === 1, 'Persistent gas scan did not create exactly one event.');
        assert(computation.particleMetadataData[16 * 4 + 3] === 1, 'GPU event upload missed an appended particle.');
        assert(requestedCount > 16, 'Element spawn did not grow the particle count.');
        assert(computation.textureSize * computation.textureSize === computation.capacity);
        assert(geometry.drawRange.count === requestedCount, 'Particle draw range did not grow.');
        assert(geometry.getAttribute('uv').count === requestedCount, 'Particle UV buffer did not grow.');
        assert(computation.particleMetadataData[0] === 2, 'Reused gas slot lost its element ID.');
        assert(
            computation.particleMetadataData[16 * 4] === 2,
            'Newly appended element particle lost its element ID.'
        );
        assert(
            computation.particleMetadataData[computation.particleCount * 4 + 3] === 0,
            'Padded texture slot must remain inactive.'
        );

        const expandedPositions = readTexture(
            renderer,
            computation.gpuCompute.getCurrentRenderTarget(computation.positionVariable),
            0,
            0,
            computation.textureSize,
            computation.textureSize
        );
        for (let particle = 5; particle < 16; particle++) {
            for (let channel = 0; channel < 3; channel++) {
                const offset = particle * 4 + channel;
                assert(
                    Math.abs(expandedPositions[offset] - oldPositions[offset]) < 1e-6,
                    `Particle resize changed retained position channel ${offset}.`
                );
            }
        }
        const finalPositionTarget = computation.gpuCompute
            .getCurrentRenderTarget(computation.positionVariable);
        const synchronousSnapshot = readTexture(
            renderer,
            finalPositionTarget,
            0,
            0,
            computation.textureSize,
            computation.textureSize
        );
        asyncReadback = new WebGL2PixelReadback(renderer);
        asyncReadback.start(
            finalPositionTarget,
            computation.textureSize,
            computation.textureSize,
            finalPositionTarget.texture.type
        );
        let asynchronousSnapshot = null;
        for (let attempt = 0; attempt < 60 && !asynchronousSnapshot; attempt++) {
            await new Promise((resolve) => requestAnimationFrame(resolve));
            asynchronousSnapshot = asyncReadback.poll();
        }
        assert(asynchronousSnapshot, 'GPU readback fence did not complete asynchronously.');
        assert(
            comparePixels(synchronousSnapshot, asynchronousSnapshot) === 0,
            'Asynchronous readback differs from the synchronous framebuffer contents.'
        );
        syncDynamicUniforms(computation, controller);
        let completed = false;
        for (let step = 0; step < 8 && !completed; step++) {
            completed = stepSemiImplicit(computation);
        }
        assert(completed === true, 'Expanded particle pipeline did not complete a physics step.');
        return {
            previousParticleCount: 16,
            particleCount: computation.particleCount,
            capacity: computation.capacity,
            textureSize: computation.textureSize,
            newElementZ: computation.particleMetadataData[16 * 4],
            clusterCount: profile.count,
            asyncReadbackParity: true
        };
    } finally {
        asyncReadback?.dispose();
        positionTexture?.dispose();
        velocityTexture?.dispose();
        starFormation.dispose();
        geometry.dispose();
        computation.dispose();
    }
}

function testElementPairForce(renderer) {
    const calculateAcceleration = (speciesA, speciesB) => {
        const controller = createPreset(SIMULATION_TYPE.GALAXY, QUALITY.NORMAL);
        controller.numberOfStars = 4;
        controller.gasFraction = 0;
        controller.haloMassFactor = 0;
        controller.gravity = 1;
        controller.timeStep = 0.1;
        controller.interactionRate = 1;
        controller.softening = 0.01;
        controller.elementalPairForceEnabled = true;
        const computation = createComputation(renderer, controller, QUALITY.NORMAL);
        try {
            const positions = new Float32Array(16);
            positions.set([-0.5, 0, 0, 0, 0.5, 0, 0, 0]);
            const velocities = new Float32Array(16);
            const positionTexture = new THREE.DataTexture(
                positions, 2, 2, THREE.RGBAFormat, THREE.FloatType
            );
            const velocityTexture = new THREE.DataTexture(
                velocities, 2, 2, THREE.RGBAFormat, THREE.FloatType
            );
            positionTexture.needsUpdate = true;
            velocityTexture.needsUpdate = true;
            const metadata = computation.particleMetadataData;
            metadata.fill(0);
            metadata[0] = speciesA;
            metadata[1] = 1;
            metadata[3] = 1;
            metadata[4] = speciesB;
            metadata[5] = 1;
            metadata[7] = 1;
            computation.particleMetadataTexture.needsUpdate = true;
            for (const variable of [computation.positionVariable, computation.velocityVariable]) {
                for (const target of variable.renderTargets) {
                    renderer.copyTextureToTexture(
                        new THREE.Vector2(0, 0),
                        variable === computation.positionVariable ? positionTexture : velocityTexture,
                        target.texture
                    );
                }
            }
            syncDynamicUniforms(computation, controller);
            assert(stepSemiImplicit(computation) === true, 'Pair-force fixture step did not complete.');
            const outputVelocities = readTexture(
                renderer,
                computation.gpuCompute.getCurrentRenderTarget(computation.velocityVariable),
                0,
                0,
                computation.textureSize,
                computation.textureSize
            );
            assert(
                Math.abs(outputVelocities[0] + outputVelocities[4]) < 1e-6,
                'Pair acceleration did not preserve equal-and-opposite symmetry.'
            );
            return Math.abs(outputVelocities[0]);
        } finally {
            computation.dispose();
        }
    };

    const sameElementAcceleration = calculateAcceleration(2, 2);
    const differentElementAcceleration = calculateAcceleration(2, 8);
    const ratio = sameElementAcceleration / differentElementAcceleration;
    assert(Math.abs(ratio - 1.5) < 1e-4, `Same-element acceleration ratio was ${ratio}, not 1.5.`);
    return { sameElementAcceleration, differentElementAcceleration, ratio };
}

async function testWebGpuPairBenchmark(elementPairForce) {
    if (!navigator.gpu) {
        return { available: false, reason: 'WebGPU API is unavailable.' };
    }

    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
        return { available: false, reason: 'No WebGPU adapter is available.' };
    }

    const device = await adapter.requestDevice();
    const shader = device.createShaderModule({
        code: `
            struct Params {
                countAndFlags: vec4<u32>,
                gravityTimeSofteningBlackHole: vec4<f32>,
                pairForcePadding: vec4<f32>,
            }

            @group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
            @group(0) @binding(1) var<storage, read> velocities: array<vec4<f32>>;
            @group(0) @binding(2) var<storage, read> metadata: array<vec4<f32>>;
            @group(0) @binding(3) var<storage, read> particleState: array<vec4<f32>>;
            @group(0) @binding(4) var<storage, read_write> outputVelocities: array<vec4<f32>>;
            @group(0) @binding(5) var<uniform> params: Params;

            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
                let targetIndex = globalId.x;
                if (targetIndex >= params.countAndFlags.x) {
                    return;
                }

                let targetMetadata = metadata[targetIndex];
                var acceleration = vec3<f32>(0.0);
                for (var source = 0u; source < params.countAndFlags.x; source += 1u) {
                    let sourceMetadata = metadata[source];
                    if (source == targetIndex || sourceMetadata.w < 0.5) {
                        continue;
                    }

                    let sourcePosition = positions[source];
                    let dPos = sourcePosition.xyz - positions[targetIndex].xyz;
                    let softening = params.gravityTimeSofteningBlackHole.z;
                    let softenedSq = dot(dPos, dPos) + softening * softening + 0.0001;
                    let invDist = inverseSqrt(softenedSq);
                    var sourceMass = sourceMetadata.y;
                    if (sourcePosition.w > 1.5 && particleState[source].x < 0.5) {
                        sourceMass = params.gravityTimeSofteningBlackHole.w;
                    }
                    let sameElement = params.countAndFlags.y != 0u
                        && targetMetadata.x > 0.5
                        && abs(targetMetadata.x - sourceMetadata.x) < 0.25;
                    let sameElementBoost = select(1.0, 1.5, sameElement);
                    var pairAcceleration = params.gravityTimeSofteningBlackHole.x
                        * sourceMass * sameElementBoost
                        * invDist * invDist * invDist * dPos;
                    let forceCap = params.pairForcePadding.x;
                    let pairMagnitude = length(pairAcceleration);
                    if (forceCap > 0.0 && pairMagnitude > forceCap) {
                        pairAcceleration *= forceCap / pairMagnitude;
                    }
                    acceleration += pairAcceleration;
                }

                outputVelocities[targetIndex] = vec4<f32>(
                    velocities[targetIndex].xyz
                        + params.gravityTimeSofteningBlackHole.y * acceleration,
                    velocities[targetIndex].w
                );
            }
        `
    });
    const pipeline = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: shader, entryPoint: 'main' }
    });
    const buffers = [];

    const run = async ({ positions, velocities, metadata, particleState }, count, elementPairs) => {
        const inputBuffer = (data) => {
            const buffer = device.createBuffer({
                size: data.byteLength,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
            });
            buffers.push(buffer);
            device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
            return buffer;
        };
        const outputBytes = count * 4 * Float32Array.BYTES_PER_ELEMENT;
        const outputBuffer = device.createBuffer({
            size: outputBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
        });
        const readbackBuffer = device.createBuffer({
            size: outputBytes,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
        });
        const parameterData = new ArrayBuffer(48);
        const integerParameters = new Uint32Array(parameterData);
        const floatParameters = new Float32Array(parameterData);
        integerParameters[0] = count;
        integerParameters[1] = elementPairs ? 1 : 0;
        floatParameters[4] = 1;
        floatParameters[5] = 0.1;
        floatParameters[6] = 0.01;
        floatParameters[7] = 100;
        const parameterBuffer = device.createBuffer({
            size: parameterData.byteLength,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
        });
        buffers.push(outputBuffer, readbackBuffer, parameterBuffer);
        device.queue.writeBuffer(parameterBuffer, 0, parameterData);

        const bindGroup = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: inputBuffer(positions) } },
                { binding: 1, resource: { buffer: inputBuffer(velocities) } },
                { binding: 2, resource: { buffer: inputBuffer(metadata) } },
                { binding: 3, resource: { buffer: inputBuffer(particleState) } },
                { binding: 4, resource: { buffer: outputBuffer } },
                { binding: 5, resource: { buffer: parameterBuffer } }
            ]
        });
        const encoder = device.createCommandEncoder();
        const computePass = encoder.beginComputePass();
        computePass.setPipeline(pipeline);
        computePass.setBindGroup(0, bindGroup);
        computePass.dispatchWorkgroups(Math.ceil(count / 64));
        computePass.end();
        encoder.copyBufferToBuffer(outputBuffer, 0, readbackBuffer, 0, outputBytes);

        const submitStart = performance.now();
        device.queue.submit([encoder.finish()]);
        const submitMs = performance.now() - submitStart;
        const completionStart = performance.now();
        await readbackBuffer.mapAsync(GPUMapMode.READ);
        const completionMs = performance.now() - completionStart;
        const result = new Float32Array(readbackBuffer.getMappedRange()).slice();
        readbackBuffer.unmap();
        return { result, submitMs, completionMs };
    };

    try {
        const createPairFixture = (secondSpecies) => {
            const positions = new Float32Array(16);
            positions.set([-0.5, 0, 0, 0, 0.5, 0, 0, 0]);
            const metadata = new Float32Array(16);
            metadata.set([2, 1, 0, 1, secondSpecies, 1, 0, 1]);
            return {
                positions,
                velocities: new Float32Array(16),
                metadata,
                particleState: new Float32Array(16)
            };
        };
        const sameElement = await run(createPairFixture(2), 4, true);
        const differentElement = await run(createPairFixture(8), 4, true);
        const sameElementError = Math.abs(
            sameElement.result[0] - elementPairForce.sameElementAcceleration
        );
        const differentElementError = Math.abs(
            differentElement.result[0] - elementPairForce.differentElementAcceleration
        );
        const parityTolerance = 1e-5;
        assert(
            sameElementError <= parityTolerance,
            `WebGPU same-element pair differed from WebGL by ${sameElementError}; `
                + `WebGPU=${sameElement.result[0]}, WebGL=${elementPairForce.sameElementAcceleration}.`
        );
        assert(
            differentElementError <= parityTolerance,
            `WebGPU different-element pair differed from WebGL by ${differentElementError}.`
        );

        const particleCount = 1024;
        const positions = new Float32Array(particleCount * 4);
        const velocities = new Float32Array(particleCount * 4);
        const metadata = new Float32Array(particleCount * 4);
        const particleState = new Float32Array(particleCount * 4);
        for (let particle = 0; particle < particleCount; particle++) {
            const offset = particle * 4;
            positions[offset] = Math.sin(particle * 12.9898) * 100;
            positions[offset + 1] = Math.sin(particle * 78.233) * 100;
            positions[offset + 2] = Math.cos(particle * 37.719) * 100;
            metadata[offset + 1] = 0.5 + (particle % 11) * 0.1;
            metadata[offset + 3] = 1;
        }
        await run({ positions, velocities, metadata, particleState }, particleCount, false);
        const benchmarkTimes = [];
        const submitTimes = [];
        for (let sample = 0; sample < 3; sample++) {
            const benchmark = await run(
                { positions, velocities, metadata, particleState }, particleCount, false
            );
            benchmarkTimes.push(benchmark.completionMs);
            submitTimes.push(benchmark.submitMs);
        }
        return {
            available: true,
            parity: {
                sameElementAbsoluteError: sameElementError,
                differentElementAbsoluteError: differentElementError,
                tolerance: parityTolerance
            },
            benchmark: {
                particleCount,
                pairInteractions: particleCount * (particleCount - 1),
                measuredSamples: benchmarkTimes.length,
                p50CompletionMs: percentile(benchmarkTimes, 0.5),
                p50SubmitMs: percentile(submitTimes, 0.5)
            }
        };
    } finally {
        for (const buffer of buffers) buffer.destroy();
        device.destroy();
    }
}

function testVariableBlackHoleForce(renderer) {
    const controller = createPreset(SIMULATION_TYPE.GALAXY, QUALITY.NORMAL);
    controller.numberOfStars = 4;
    controller.gasFraction = 0;
    controller.haloMassFactor = 0;
    controller.gravity = 1;
    controller.timeStep = 0.1;
    controller.interactionRate = 1;
    controller.softening = 0.01;
    controller.blackHoleForce = 100;
    const computation = createComputation(renderer, controller, QUALITY.NORMAL);
    let positionTexture;
    let velocityTexture;
    try {
        const positions = new Float32Array(16);
        positions.set([-0.5, 0, 0, 0, 0.5, 0, 0, 2]);
        const velocities = new Float32Array(16);
        positionTexture = new THREE.DataTexture(
            positions, 2, 2, THREE.RGBAFormat, THREE.FloatType
        );
        velocityTexture = new THREE.DataTexture(
            velocities, 2, 2, THREE.RGBAFormat, THREE.FloatType
        );
        positionTexture.needsUpdate = true;
        velocityTexture.needsUpdate = true;
        computation.particleMetadataData.fill(0);
        computation.particleMetadataData.set([0, 1, 0, 1, 0, 2, 0, 1], 0);
        computation.particleStateData[4] = 1;
        computation.particleMetadataTexture.needsUpdate = true;
        computation.particleStateTexture.needsUpdate = true;
        for (const target of computation.positionVariable.renderTargets) {
            renderer.copyTextureToTexture(new THREE.Vector2(0, 0), positionTexture, target.texture);
        }
        for (const target of computation.velocityVariable.renderTargets) {
            renderer.copyTextureToTexture(new THREE.Vector2(0, 0), velocityTexture, target.texture);
        }
        syncDynamicUniforms(computation, controller);
        assert(stepSemiImplicit(computation), 'Variable-mass black-hole fixture did not step.');
        const output = readTexture(
            renderer,
            computation.gpuCompute.getCurrentRenderTarget(computation.velocityVariable),
            0,
            0,
            2,
            2
        );
        const acceleration = output[0] / controller.timeStep;
        assert(
            Math.abs(acceleration - 2 / (1.0002 ** 1.5)) < 0.002,
            `Variable-mass black hole used the wrong source mass: ${acceleration}.`
        );
        return { acceleration, expectedAcceleration: 2 / (1.0002 ** 1.5) };
    } finally {
        positionTexture?.dispose();
        velocityTexture?.dispose();
        computation.dispose();
    }
}

function testElementFusionGpu(renderer) {
    const controller = createPreset(SIMULATION_TYPE.GALAXY, QUALITY.NORMAL);
    controller.numberOfStars = 4;
    controller.gasFraction = 0;
    controller.haloMassFactor = 0;
    controller.gravity = 1;
    controller.timeStep = 0.004;
    controller.interactionRate = 1;
    controller.softening = 2.74;
    const computation = createComputation(renderer, controller, QUALITY.NORMAL);
    const starFormation = new StarFormationSystem();
    let positionTexture;
    let velocityTexture;
    try {
        starFormation.ensureBuffers(computation.capacity);
        const positions = new Float32Array(16);
        positions.set([-0.01, 0, 0, 0.49, 0.01, 0, 0, 0.49]);
        const velocities = new Float32Array(16);
        velocities.set([0.2, 0, 0, 0, 0.2, 0, 0, 0]);
        starFormation.positions.set(positions);
        starFormation.velocities.set(velocities);
        computation.particleMetadataData.fill(0);
        computation.particleMetadataData.set([26, 10, 0, 1, 26, 10, 0, 1], 0);
        computation.particleMetadataData.set([0, 1, 0, 1, 0, 1, 0, 1], 8);
        positionTexture = new THREE.DataTexture(
            positions, 2, 2, THREE.RGBAFormat, THREE.FloatType
        );
        velocityTexture = new THREE.DataTexture(
            velocities, 2, 2, THREE.RGBAFormat, THREE.FloatType
        );
        positionTexture.needsUpdate = true;
        velocityTexture.needsUpdate = true;
        for (const target of computation.positionVariable.renderTargets) {
            renderer.copyTextureToTexture(new THREE.Vector2(0, 0), positionTexture, target.texture);
        }
        for (const target of computation.velocityVariable.renderTargets) {
            renderer.copyTextureToTexture(new THREE.Vector2(0, 0), velocityTexture, target.texture);
        }
        computation.particleMetadataTexture.needsUpdate = true;
        const fusionController = {
            ...controller,
            elementalFusionEnabled: true,
            elementSpawnSeed: 11,
            elementFusionRatePerMyr: 100,
            elementFusionMinimumAgeMyr: 0,
            elementFusionRadius: 1,
            stickyRadius: 1
        };
        const changes = starFormation.createFusionEvents(
            computation.particleCount,
            1,
            1,
            fusionController,
            renderer,
            computation
        );
        const indices = [...changes];
        const totalMass = indices.reduce(
            (sum, particle) => sum + computation.particleMetadataData[particle * 4 + 1],
            0
        );
        assert(starFormation.fusionEventCount === 1, 'Bound element pair did not fuse.');
        assert(starFormation.lastFusionEvent.atomicNumber === 52, 'Fusion product was not Te.');
        assert(indices.length >= 3 && indices.length <= 5, 'Fusion product particle count is invalid.');
        assert(Math.abs(totalMass - 20) < 1e-5, 'GPU fusion product did not conserve parent mass.');
        assert(computation.particleCount > 4, 'Fusion daughters did not extend active storage.');
        assert(
            starFormation.lastFusionEvent.maximumInternalSpeed
                <= starFormation.lastFusionEvent.escapeSpeed * 0.8 + 1e-8,
            'Fusion daughter pair speeds exceeded the parent escape-speed ceiling.'
        );
        computation.particleMetadataTexture.needsUpdate = true;
        computation.particleStateTexture.needsUpdate = true;
        const activePositionTexture = computation.gpuCompute
            .getCurrentRenderTarget(computation.positionVariable).texture;
        const activeVelocityTexture = computation.gpuCompute
            .getCurrentRenderTarget(computation.velocityVariable).texture;
        for (const index of indices) {
            starFormation.uploadParticle(
                renderer, activePositionTexture, index, starFormation.positions, activePositionTexture.type
            );
            starFormation.uploadParticle(
                renderer, activeVelocityTexture, index, starFormation.velocities, activeVelocityTexture.type
            );
        }
        syncDynamicUniforms(computation, controller);
        let completed = false;
        for (let step = 0; step < 30; step++) {
            completed = stepSemiImplicit(computation);
            assert(completed, `Fusion daughter simulation stopped on step ${step + 1}.`);
        }
        const postStepPositions = readTexture(
            renderer,
            computation.gpuCompute.getCurrentRenderTarget(computation.positionVariable),
            0,
            0,
            computation.textureSize,
            computation.textureSize
        );
        const postStepVelocities = readTexture(
            renderer,
            computation.gpuCompute.getCurrentRenderTarget(computation.velocityVariable),
            0,
            0,
            computation.textureSize,
            computation.textureSize
        );
        const clusterCenter = [0, 0, 0];
        const clusterVelocity = [0, 0, 0];
        for (const particle of indices) {
            for (let axis = 0; axis < 3; axis++) {
                clusterCenter[axis] += postStepPositions[particle * 4 + axis] / indices.length;
                clusterVelocity[axis] += postStepVelocities[particle * 4 + axis] / indices.length;
            }
        }
        let maximumPostStepRadius = 0;
        let maximumPostStepRelativeSpeed = 0;
        for (let first = 0; first < indices.length; first++) {
            const firstOffset = indices[first] * 4;
            maximumPostStepRadius = Math.max(
                maximumPostStepRadius,
                Math.hypot(
                    postStepPositions[firstOffset] - clusterCenter[0],
                    postStepPositions[firstOffset + 1] - clusterCenter[1],
                    postStepPositions[firstOffset + 2] - clusterCenter[2]
                )
            );
            for (let second = first + 1; second < indices.length; second++) {
                const secondOffset = indices[second] * 4;
                maximumPostStepRelativeSpeed = Math.max(
                    maximumPostStepRelativeSpeed,
                    Math.hypot(
                        postStepVelocities[firstOffset] - postStepVelocities[secondOffset],
                        postStepVelocities[firstOffset + 1] - postStepVelocities[secondOffset + 1],
                        postStepVelocities[firstOffset + 2] - postStepVelocities[secondOffset + 2]
                    )
                );
            }
        }
        assert(
            maximumPostStepRadius <= starFormation.lastFusionEvent.clusterRadius * 1.5,
            `Fusion daughters dispersed to ${maximumPostStepRadius} over 30 steps, above their compact cluster radius.`
        );
        assert(
            maximumPostStepRelativeSpeed <= starFormation.lastFusionEvent.localEscapeSpeed * 0.2,
            `Fusion daughters diverged with relative speed ${maximumPostStepRelativeSpeed}.`
        );
        assert(
            Math.abs(Math.hypot(...clusterVelocity) - 0.2) < 0.01,
            `Fusion daughter bulk flow ${Math.hypot(...clusterVelocity)} did not follow the parent flow.`
        );
        return {
            productAtomicNumber: starFormation.lastFusionEvent.atomicNumber,
            daughterCount: indices.length,
            parentMass: totalMass,
            maximumRelativeSpeed: starFormation.lastFusionEvent.maximumInternalSpeed,
            parentEscapeSpeed: starFormation.lastFusionEvent.escapeSpeed,
            localEscapeSpeed: starFormation.lastFusionEvent.localEscapeSpeed,
            clusterRadius: starFormation.lastFusionEvent.clusterRadius,
            maximumPostStepRadius,
            maximumPostStepRelativeSpeed,
            inheritedFlowSpeed: Math.hypot(...clusterVelocity),
            particleCount: computation.particleCount
        };
    } finally {
        positionTexture?.dispose();
        velocityTexture?.dispose();
        starFormation.dispose();
        computation.dispose();
    }
}

async function testHaloAnchorSummary(renderer) {
    const controller = createPreset(SIMULATION_TYPE.GALAXY_COLLISION, QUALITY.NORMAL);
    controller.numberOfStars = 4;
    controller.gasFraction = 0;
    controller.haloMassFactor = 0;
    const computation = createComputation(renderer, controller, QUALITY.NORMAL);
    const summary = new HaloAnchorSummary(renderer);
    const readback = new WebGL2PixelReadback(renderer);
    try {
        const positionTarget = computation.gpuCompute.getCurrentRenderTarget(computation.positionVariable);
        const oldPositions = readTexture(
            renderer,
            positionTarget,
            0,
            0,
            computation.textureSize,
            computation.textureSize
        );
        const centersDistance = Math.hypot(
            oldPositions[0] - oldPositions[4],
            oldPositions[1] - oldPositions[5],
            oldPositions[2] - oldPositions[6]
        );
        const summaryTarget = summary.compute(
            positionTarget.texture,
            computation.textureSize,
            centersDistance + 1e-4
        );
        const expected = readTexture(renderer, summaryTarget, 0, 0, 1, 1);
        readback.start(summaryTarget, 1, 1, summaryTarget.texture.type);
        let asynchronous;
        for (let attempt = 0; attempt < 60 && !asynchronous; attempt++) {
            await new Promise((resolve) => requestAnimationFrame(resolve));
            asynchronous = readback.poll();
        }
        assert(asynchronous, 'Halo summary readback did not complete asynchronously.');
        assert(comparePixels(expected, asynchronous) === 0, 'Halo summary PBO result differed from GPU output.');
        assert(
            Math.abs(expected[0] - 0.5 * (oldPositions[0] + oldPositions[4])) < 2e-6,
            `Halo midpoint x mismatch: ${expected[0]} vs ${(oldPositions[0] + oldPositions[4]) * 0.5}.`
        );
        assert(
            Math.abs(expected[1] - 0.5 * (oldPositions[1] + oldPositions[5])) < 2e-6,
            `Halo midpoint y mismatch: ${expected[1]} vs ${(oldPositions[1] + oldPositions[5]) * 0.5}.`
        );
        assert(
            Math.abs(expected[2] - 0.5 * (oldPositions[2] + oldPositions[6])) < 2e-6,
            `Halo midpoint z mismatch: ${expected[2]} vs ${(oldPositions[2] + oldPositions[6]) * 0.5}.`
        );
        assert(expected[3] === 1, `Halo merge summary flag was ${expected[3]}.`);
        return { centerDistance: centersDistance, merged: expected[3] > 0.5, compactReadbackBytes: 16 };
    } finally {
        readback.dispose();
        summary.dispose();
        computation.dispose();
    }
}

function testToneMapGasPassParity(renderer) {
    const scenePixels = new Float32Array([3.2, 0.7, 0.2, 1]);
    const gasPixels = new Float32Array([0.8, 0.2, 0.1, 1]);
    const sceneTexture = new THREE.DataTexture(
        scenePixels, 1, 1, THREE.RGBAFormat, THREE.FloatType
    );
    const gasTexture = new THREE.DataTexture(
        gasPixels, 1, 1, THREE.RGBAFormat, THREE.FloatType
    );
    sceneTexture.needsUpdate = true;
    gasTexture.needsUpdate = true;
    const intermediate = new THREE.WebGLRenderTarget(1, 1, {
        format: THREE.RGBAFormat,
        type: THREE.HalfFloatType,
        depthBuffer: false
    });
    const oldOutput = new THREE.WebGLRenderTarget(1, 1, {
        format: THREE.RGBAFormat,
        type: THREE.HalfFloatType,
        depthBuffer: false
    });
    const fusedOutput = new THREE.WebGLRenderTarget(1, 1, {
        format: THREE.RGBAFormat,
        type: THREE.HalfFloatType,
        depthBuffer: false
    });
    const vertexShader = ToneMapAndGasShader.vertexShader;
    const toneMaterial = new THREE.ShaderMaterial({
        uniforms: { tDiffuse: { value: sceneTexture } },
        vertexShader,
        fragmentShader: `
            uniform sampler2D tDiffuse;
            varying vec2 vUv;
            void main() {
                vec4 color = texture2D(tDiffuse, vUv);
                float lum = dot(color.rgb, vec3(0.2126, 0.7152, 0.0722));
                gl_FragColor = vec4(color.rgb / (1.0 + lum), color.a);
            }
        `,
        depthTest: false,
        depthWrite: false,
        toneMapped: false
    });
    const gasMaterial = new THREE.ShaderMaterial({
        uniforms: {
            tDiffuse: { value: intermediate.texture },
            tGas: { value: gasTexture },
            uIntensity: { value: 1.7 }
        },
        vertexShader,
        fragmentShader: `
            uniform sampler2D tDiffuse;
            uniform sampler2D tGas;
            uniform float uIntensity;
            varying vec2 vUv;
            void main() {
                vec3 gas = texture2D(tGas, vUv).rgb * uIntensity;
                float lum = dot(gas, vec3(0.2126, 0.7152, 0.0722));
                gas *= 1.0 / (1.0 + lum);
                gl_FragColor = texture2D(tDiffuse, vUv) + vec4(gas, 0.0);
            }
        `,
        depthTest: false,
        depthWrite: false,
        toneMapped: false
    });
    const fusedMaterial = new THREE.ShaderMaterial({
        uniforms: {
            tDiffuse: { value: sceneTexture },
            tGas: { value: gasTexture },
            uIntensity: { value: 1.7 },
            uGasEnabled: { value: 1 }
        },
        vertexShader: ToneMapAndGasShader.vertexShader,
        fragmentShader: ToneMapAndGasShader.fragmentShader,
        depthTest: false,
        depthWrite: false,
        toneMapped: false
    });
    const quad = new FullScreenQuad(toneMaterial);
    const renderInto = (material, target) => {
        quad.material = material;
        const previousTarget = renderer.getRenderTarget();
        renderer.setRenderTarget(target);
        renderer.clear();
        quad.render(renderer);
        renderer.setRenderTarget(previousTarget);
    };
    const readHalfPixel = (target) => {
        const halfPixel = new Uint16Array(4);
        renderer.readRenderTargetPixels(target, 0, 0, 1, 1, halfPixel);
        return Array.from(halfPixel, (value) => THREE.DataUtils.fromHalfFloat(value));
    };

    try {
        renderInto(toneMaterial, intermediate);
        renderInto(gasMaterial, oldOutput);
        renderInto(fusedMaterial, fusedOutput);
        const oldPixel = readHalfPixel(oldOutput);
        const fusedPixel = readHalfPixel(fusedOutput);
        const maximumError = Math.max(...oldPixel.map((value, index) =>
            Math.abs(value - fusedPixel[index])));
        const halfFloatStep = 2 ** (
            Math.floor(Math.log2(Math.max(...oldPixel.map(Math.abs)))) - 10
        );
        assert(
            maximumError <= halfFloatStep + 1e-7,
            `Fused tone/gas pass changed pixels by ${maximumError}, above one half-float step ${halfFloatStep}.`
        );
        return { maximumHalfFloatError: maximumError, oneHalfFloatStep: halfFloatStep };
    } finally {
        quad.dispose();
        toneMaterial.dispose();
        gasMaterial.dispose();
        fusedMaterial.dispose();
        sceneTexture.dispose();
        gasTexture.dispose();
        intermediate.dispose();
        oldOutput.dispose();
        fusedOutput.dispose();
    }
}

function testCausalElementGrowth(renderer) {
    const controller = createPreset(SIMULATION_TYPE.GALAXY, QUALITY.NORMAL);
    controller.numberOfStars = 16;
    controller.timeStep = myrPerSecToTimeStep(0.1);
    controller.gravityModel = 'causal';
    controller.causalGasEnabled = true;
    controller.gasFraction = 1;
    controller.haloMassFactor = 0;
    controller.blackHoleForce = 1;
    const computation = createCausalComputation(renderer, controller);
    const starFormation = new StarFormationSystem();
    const geometry = new THREE.BufferGeometry();
    resizeParticleGeometry(geometry, computation.particleCount, computation.textureSize);
    computation.onCapacityChange = (nextComputation) => {
        resizeParticleGeometry(
            geometry,
            nextComputation.particleCount,
            nextComputation.textureSize
        );
    };
    try {
        assert(computation.step() === true, 'Causal particle pipeline did not warm up before growth.');
        const historyBeforeGrowth = computation.causalSimulation.metricBackend.historyRecords.map(
            (record) => ({ timeMyr: record.timeMyr, slot: record.slot })
        );
        const oldPositions = readTexture(
            renderer,
            computation.gpuCompute.getCurrentRenderTarget(computation.positionVariable),
            0,
            0,
            computation.textureSize,
            computation.textureSize
        );
        const oldVelocities = readTexture(
            renderer,
            computation.gpuCompute.getCurrentRenderTarget(computation.velocityVariable),
            0,
            0,
            computation.textureSize,
            computation.textureSize
        );
        starFormation.ensureBuffers(computation.capacity);
        starFormation.positions.set(oldPositions);
        starFormation.velocities.set(oldVelocities);
        for (let particle = 0; particle < 5; particle++) {
            const offset = particle * 4;
            starFormation.positions.set([particle * 0.05, 0, 0, 1], offset);
            starFormation.velocities.set([0.1, 0, 0, 5], offset);
            computation.particleMetadataData[offset] = 1;
            computation.particleMetadataData[offset + 1] = 1;
            computation.particleMetadataData[offset + 2] = 0;
            computation.particleMetadataData[offset + 3] = 1;
            computation.particleStateData[offset + 1] = 0.25;
            starFormation.denseTimeMyr[particle] = 20;
            starFormation.previousDensity[particle] = 5;
            starFormation.hasDensity[particle] = 1;
        }
        for (let particle = 5; particle < 16; particle++) {
            const offset = particle * 4;
            starFormation.positions[offset + 3] = 0;
            computation.particleMetadataData[offset] = 0;
            computation.particleMetadataData[offset + 1] = 1;
        }
        computation.particleMetadataTexture.needsUpdate = true;
        const eventController = {
            ...controller,
            elementalStarSpawningEnabled: true,
            elementSpawnSeed: 1,
            starFormationHoldMyr: 15,
            stickyRadius: 1,
            softening: 0.01
        };
        const changes = starFormation.createEvents(
            [0], computation.particleCount, eventController, 10, renderer, computation
        );
        const profile = getElementSpawnProfile(2, starFormation.lastElementSpawn.heliumAnchorCount);
        assert(starFormation.lastElementSpawn.atomicNumber === 2, 'Causal seeded draw was not helium.');
        assert(changes.size === profile.count, 'Causal event did not create its full cluster.');
        let constellationMass = 0;
        const constellationMomentum = [0, 0, 0];
        for (const particle of changes) {
            const offset = particle * 4;
            const mass = computation.particleMetadataData[offset + 1];
            constellationMass += mass;
            for (let axis = 0; axis < 3; axis++) {
                constellationMomentum[axis] += mass * starFormation.velocities[offset + axis];
            }
        }
        assert(
            Math.abs(constellationMass - 5) <= 1e-5,
            `Causal element spawn changed parent mass from 5 to ${constellationMass}.`
        );
        assert(
            Math.abs(constellationMomentum[0] - 0.5) <= 1e-5,
            `Causal element spawn changed parent momentum to ${constellationMomentum[0]}.`
        );
        assert(
            Math.abs(computation.causalSimulation.radiatedEnergy - 1.25) <= 1e-5,
            `Causal element spawn radiated-energy accounting was ${computation.causalSimulation.radiatedEnergy}.`
        );
        assert(computation.particleCount > 16 && computation.particleCount <= 512);
        assert(computation.textureSize * computation.textureSize === computation.capacity);
        assert(geometry.drawRange.count === computation.particleCount, 'Causal draw range did not grow.');
        assert(geometry.getAttribute('uv').count === computation.particleCount, 'Causal UV buffer did not grow.');
        assert(computation.particleMetadataData[0] === 2, 'Causal gas slot lost its element ID.');
        assert(computation.particleMetadataData[16 * 4] === 2, 'Causal appended particle lost its element ID.');
        const historyAfterGrowth = computation.causalSimulation.metricBackend.historyRecords;
        assert(
            historyAfterGrowth.length === historyBeforeGrowth.length
                && historyAfterGrowth.every((record, index) =>
                    record.timeMyr === historyBeforeGrowth[index].timeMyr
                    && record.slot === historyBeforeGrowth[index].slot),
            'Causal particle growth reset or reordered the retarded source history.'
        );
        for (let particle = 0; particle < 2; particle++) {
            const offset = particle * 4;
            starFormation.positions.set([particle * 0.01, 0, 0, 0.49], offset);
            starFormation.velocities.set([0.1, 0, 0, 0], offset);
            computation.particleMetadataData[offset] = 26;
            computation.particleMetadataData[offset + 1] = 10;
            computation.particleMetadataData[offset + 2] = 0;
            computation.particleMetadataData[offset + 3] = 1;
        }
        const fusionController = {
            ...eventController,
            elementalFusionEnabled: true,
            elementFusionRatePerMyr: 100,
            elementFusionMinimumAgeMyr: 100,
            elementFusionRadius: 1
        };
        const fusionChanges = starFormation.createFusionEvents(
            computation.particleCount,
            1,
            100,
            fusionController,
            renderer,
            computation
        );
        assert(starFormation.fusionEventCount === 1, 'Causal element pair did not fuse.');
        assert(starFormation.lastFusionEvent.atomicNumber === 52, 'Causal fusion product was not Te.');
        const currentPositionTarget = computation.gpuCompute
            .getCurrentRenderTarget(computation.positionVariable).texture;
        const currentVelocityTarget = computation.gpuCompute
            .getCurrentRenderTarget(computation.velocityVariable).texture;
        for (const index of fusionChanges) {
            starFormation.uploadParticle(
                renderer, currentPositionTarget, index, starFormation.positions, currentPositionTarget.type
            );
            starFormation.uploadParticle(
                renderer, currentVelocityTarget, index, starFormation.velocities, currentVelocityTarget.type
            );
        }
        computation.syncParticleMetadata(starFormation.positions, starFormation.velocities);
        computation.particleMetadataTexture.needsUpdate = true;
        assert(computation.step() === true, 'Expanded causal particle pipeline did not advance.');
        return {
            particleCount: computation.particleCount,
            textureSize: computation.textureSize,
            clusterCount: profile.count,
            conservedMass: constellationMass,
            conservedMomentum: constellationMomentum,
            radiatedEnergy: computation.causalSimulation.radiatedEnergy,
            newElementZ: computation.particleMetadataData[16 * 4],
            fusionProductZ: starFormation.lastFusionEvent.atomicNumber,
            preservedHistoryFrames: historyAfterGrowth.length
        };
    } finally {
        starFormation.dispose();
        geometry.dispose();
        computation.dispose();
    }
}

async function run() {
    const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'low-power' });
    renderer.setSize(1, 1);
    document.body.appendChild(renderer.domElement);

    let simulation;
    try {
        const controller = createPreset(SIMULATION_TYPE.GALAXY, QUALITY.NORMAL);
        controller.numberOfStars = 256;
        controller.timeStep = myrPerSecToTimeStep(0.1);
        controller.gravityModel = 'causal';
        controller.gasFraction = 0;
        controller.haloMassFactor = 0;
        controller.blackHoleForce = 1;

        simulation = new CausalGravitySimulation(controller);
        const initialPositions = new Float32Array(simulation.positionData);
        const initialVelocities = new Float64Array(simulation.velocities);
        const initialVelocityData = new Float32Array(simulation.velocityData);
        const initialMasses = new Float64Array(simulation.masses);
        const cpuInitialMetric = simulation.grid.evaluateRetardedMetric(0, {
            softeningUnits: simulation.grid.softeningUnits
        }).map((field) => new Float64Array(field));

        const cpuReference = new CausalGravitySimulation(controller);
        cpuReference.positionData.set(initialPositions);
        cpuReference.velocityData.set(initialVelocityData);
        cpuReference.velocities.set(initialVelocities);
        cpuReference.masses.set(initialMasses);
        cpuReference.grid.clearStressEnergyHistory();
        cpuReference._recordSource(0, true);

        const particleBackend = new CausalParticleGPU(renderer, simulation);
        const metricBackend = new RetardedMetricFieldGPU(renderer, simulation.grid, { historyCapacity: 8 });
        simulation.setParticleBackend(particleBackend);
        simulation.setMetricBackend(metricBackend);
        simulation.resetSourceHistoryFromParticleBackend();
        metricBackend.evaluate(0, simulation.grid);
        metricBackend.evaluate(0, simulation.grid);

        assert(simulation.grid.sourceHistory.length === 0, 'GPU mode unexpectedly created a CPU source history.');
        assert(metricBackend.metricProbe[0] !== 0, 'Initial GPU metric probe returned zero.');
        const initialMetricComparison = compareMetricFields(
            renderer, metricBackend, cpuInitialMetric, simulation.grid.size
        );
        assert(
            initialMetricComparison.maximumRelativeToFieldMaximum <= 0.03,
            `GPU/CPU initial metric mismatch: ${initialMetricComparison.maximumRelativeToFieldMaximum}`
        );

        const seededPositions = new Float32Array(simulation.positionData);
        assert(simulation.step(), 'GPU simulation did not advance.');
        assert(cpuReference.step(), 'CPU reference simulation did not advance.');
        assert(!simulation.cpuParticleStateCurrent, 'CPU particle state was not marked stale after a GPU step.');
        assert(
            seededPositions.every((value, index) => value === simulation.positionData[index]),
            'GPU particle step unexpectedly copied state back to the CPU.'
        );
        assert(simulation.grid.sourceHistory.length === 0, 'GPU step populated the CPU source history.');
        let maximumPositionError = compareParticlePositions(
            renderer, particleBackend, cpuReference, simulation.textureSize, simulation.grid.cellSizeUnits
        );
        let maximumMetricRelativeError = initialMetricComparison.maximumRelativeToFieldMaximum;
        for (let step = 0; step < 4; step++) {
            assert(simulation.step(), 'GPU simulation stopped during CPU/GPU comparison.');
            assert(cpuReference.step(), 'CPU reference stopped during CPU/GPU comparison.');
            const metricComparison = compareMetricFields(
                renderer, metricBackend, cpuReference.grid.current, simulation.grid.size
            );
            maximumMetricRelativeError = Math.max(
                maximumMetricRelativeError,
                metricComparison.maximumRelativeToFieldMaximum
            );
            maximumPositionError = Math.max(
                maximumPositionError,
                compareParticlePositions(
                    renderer, particleBackend, cpuReference, simulation.textureSize, simulation.grid.cellSizeUnits
                )
            );
        }
        assert(
            maximumMetricRelativeError <= 0.03,
            `GPU/CPU metric mismatch during moving-source steps: ${maximumMetricRelativeError}`
        );
        assert(maximumPositionError <= 0.05, `GPU/CPU position mismatch in cells: ${maximumPositionError}`);

        const seenSlots = new Set(metricBackend.historyRecords.map((record) => record.slot));
        let reusedSlot = false;
        let maximumCopyError = 0;
        const planeHeight = simulation.grid.size * simulation.grid.size;
        const gpuTimer = createGpuTimer(renderer.getContext());
        const cpuSubmitTimes = [];
        const gpuTimes = [];

        for (let frame = 1; frame <= 24; frame++) {
            const timeMyr = simulation.simulatedMyr + frame * 0.01;
            metricBackend.pruneHistoryBefore(timeMyr - 0.015);
            const occupiedSlots = new Set(metricBackend.historyRecords.map((record) => record.slot));
            const measure = () => {
                const sources = particleBackend.depositStressEnergy(simulation.grid, simulation);
                metricBackend.recordSourceSnapshot(timeMyr, sources);
                metricBackend.evaluate(timeMyr, simulation.grid);
            };
            const timing = gpuTimer
                ? await gpuTimer(measure)
                : (() => {
                    const start = performance.now();
                    measure();
                    return { cpuMilliseconds: performance.now() - start, gpuMilliseconds: null };
                })();
            cpuSubmitTimes.push(timing.cpuMilliseconds);
            if (timing.gpuMilliseconds !== null) gpuTimes.push(timing.gpuMilliseconds);
            const record = metricBackend.historyRecords[metricBackend.historyRecords.length - 1];
            if (seenSlots.has(record.slot) && !occupiedSlots.has(record.slot)) reusedSlot = true;
            seenSlots.add(record.slot);

            const sourceTarget = particleBackend.sourceGpu.getCurrentRenderTarget(
                particleBackend.sourceVariables[0]
            );
            const historyTarget = metricBackend.historyGpu.getCurrentRenderTarget(
                metricBackend.historyVariables[0]
            );
            const sourcePixels = readTexture(
                renderer, sourceTarget, 0, 0, simulation.grid.size, planeHeight
            );
            const copiedPixels = readTexture(
                renderer,
                historyTarget,
                0,
                record.slot * planeHeight,
                simulation.grid.size,
                planeHeight
            );
            maximumCopyError = Math.max(maximumCopyError, comparePixels(sourcePixels, copiedPixels));
        }

        assert(reusedSlot, 'GPU history test did not wrap and reuse a freed ring slot.');
        assert(maximumCopyError <= 1e-6, `GPU history copy error exceeded tolerance: ${maximumCopyError}`);
        assert(metricBackend.historyRecords.length <= 8, 'GPU history exceeded its configured capacity.');
        const ringParticleCount = simulation.particleCount;
        const ringGridSize = simulation.grid.size;
        const ringSourceCpuFrames = simulation.grid.sourceHistory.length;
        const ringCpuParticleMirrorCurrent = simulation.cpuParticleStateCurrent;
        const ringCellCount = simulation.grid.cellCount;
        const ringHistoryCapacity = metricBackend.historyCapacity;
        simulation.dispose();
        simulation = null;
        const normalGalaxyProfile = await profileNewtonianPreset(
            renderer, gpuTimer, SIMULATION_TYPE.GALAXY
        );
        const normalUniverseProfile = await profileNewtonianPreset(
            renderer, gpuTimer, SIMULATION_TYPE.UNIVERSE
        );
        const fullSimulationProfile = await profileFullSimulation(renderer, gpuTimer);
        const collisionMode = await testGpuCollisionMode(renderer, gpuTimer);
        const gasHydrodynamics = testConservativeGasHydrodynamics(renderer);
        const causalStarFormationDensity = await testCausalStarFormationDensityReadback(renderer);
        const gasMergerWorker = await testGasMergerWorker();
        const dynamicCapacity = await testParticleTextureGrowth(renderer);
        const elementPairForce = testElementPairForce(renderer);
        const webGpuPairBenchmark = await testWebGpuPairBenchmark(elementPairForce);
        const variableBlackHoleMass = testVariableBlackHoleForce(renderer);
        const elementFusion = testElementFusionGpu(renderer);
        const haloAnchorSummary = await testHaloAnchorSummary(renderer);
        const postProcessingParity = testToneMapGasPassParity(renderer);
        const causalElementGrowth = testCausalElementGrowth(renderer);
        return {
            status: 'passed',
            ringTestDeposits: 24,
            particleCount: ringParticleCount,
            gridSize: ringGridSize,
            initialMetricRelativeError: initialMetricComparison.maximumRelativeToFieldMaximum,
            movingSourceMetricRelativeError: maximumMetricRelativeError,
            movingSourcePositionErrorInCells: maximumPositionError,
            ringSlotReused: reusedSlot,
            maximumHistoryCopyError: maximumCopyError,
            sourceCpuFrames: ringSourceCpuFrames,
            cpuParticleMirrorCurrent: ringCpuParticleMirrorCurrent,
            gpuTimerSupported: Boolean(gpuTimer),
            meanCpuSubmitMs: cpuSubmitTimes.reduce((sum, value) => sum + value, 0) / cpuSubmitTimes.length,
            p95CpuSubmitMs: percentile(cpuSubmitTimes, 0.95),
            meanGpuMs: gpuTimes.length > 0
                ? gpuTimes.reduce((sum, value) => sum + value, 0) / gpuTimes.length
                : null,
            p95GpuMs: percentile(gpuTimes, 0.95),
            maxTextureSize: renderer.capabilities.maxTextureSize,
            estimatedHistoryRingMiB: (2 * 3 * ringCellCount * 4 * 4 * ringHistoryCapacity)
                / (1024 * 1024),
            estimatedHistoryStorageIncludingInitialMiB:
                (3 * 3 * ringCellCount * 4 * 4 * ringHistoryCapacity) / (1024 * 1024),
            estimatedDefaultHistoryRingMiB: (2 * 3 * ringCellCount * 4 * 4 * 256)
                / (1024 * 1024),
            normalGalaxyProfile,
            normalUniverseProfile,
            fullSimulationProfile,
            collisionMode,
            gasHydrodynamics,
            causalStarFormationDensity,
            gasMergerWorker,
            dynamicCapacity,
            elementPairForce,
            webGpuPairBenchmark,
            variableBlackHoleMass,
            elementFusion,
            haloAnchorSummary,
            postProcessingParity,
            causalElementGrowth
        };
    } finally {
        simulation?.dispose();
        renderer.dispose();
        renderer.domElement.remove();
    }
}

const results = document.querySelector('#results');
run().then((result) => {
    results.textContent = JSON.stringify(result, null, 2);
    document.body.dataset.testStatus = 'passed';
}).catch((error) => {
    results.textContent = `${error.name}: ${error.message}`;
    document.body.dataset.testStatus = 'failed';
    console.error(error);
});

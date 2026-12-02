import { SIMULATION_TYPE } from '../config/constants.js';
import { myrPerSecToTimeStep, simulationMyrPerPhysicsStep } from '../config/units.js';
import { CausalGravitySimulation, MAX_CAUSAL_PARTICLES } from './causalGravity.js';
import { CausalParticleGPU } from './causalParticleGpu.js';
import { RetardedMetricFieldGPU } from './causalMetricGpu.js';

const MAX_CAUSAL_TEXTURE_SIDE = Math.ceil(Math.sqrt(MAX_CAUSAL_PARTICLES));

export function createCausalComputation(renderer, controller) {
    if (!renderer.capabilities.isWebGL2) {
        throw new Error('Causal reference rendering currently requires WebGL2 float textures.');
    }

    const simulation = new CausalGravitySimulation(controller);
    const minimumRateMyrPerSecond = simulation.simulationType === SIMULATION_TYPE.GALAXY_COLLISION
        ? 0.3
        : 0.15;
    const minimumStepMyr = simulationMyrPerPhysicsStep(
        myrPerSecToTimeStep(minimumRateMyrPerSecond),
        simulation.simulationType
    );
    const maximumHistoryCapacity = Math.floor(
        renderer.capabilities.maxTextureSize / (simulation.grid.size * simulation.grid.size)
    );
    const requiredHistoryCapacity = Math.ceil(
        Math.sqrt(3) * 2 * simulation.outerRadius / simulation.lightSpeed / minimumStepMyr
    ) + 4;
    const historyCapacity = Math.min(256, maximumHistoryCapacity);
    if (historyCapacity < requiredHistoryCapacity) {
        throw new RangeError(
            `Causal field requires ${requiredHistoryCapacity} history frames; this GPU supports ${historyCapacity}.`
        );
    }

    const particleBackend = new CausalParticleGPU(renderer, simulation);
    const metricBackend = new RetardedMetricFieldGPU(renderer, simulation.grid, { historyCapacity });
    simulation.setParticleBackend(particleBackend);
    simulation.setMetricBackend(metricBackend);
    simulation.resetSourceHistoryFromParticleBackend();
    metricBackend.evaluate(0, simulation.grid);
    metricBackend.evaluate(0, simulation.grid);

    const computation = {
        causal: true,
        causalSimulation: simulation,
        get particleCount() { return simulation.particleCount; },
        get capacity() { return simulation.textureSize * simulation.textureSize; },
        get textureSize() { return simulation.textureSize; },
        get positionTexture() { return simulation.particleBackend.positionTexture; },
        get velocityTexture() { return simulation.particleBackend.velocityTexture; },
        get gasDensityTexture() { return simulation.particleBackend.gasDensityTexture; },
        get gasDensityTarget() { return simulation.particleBackend.gasDensityTarget; },
        get particleMetadataData() { return simulation.particleMetadataData; },
        get particleStateData() { return simulation.particleStateData; },
        get particleMetadataTexture() { return simulation.particleBackend.particleMetadataTexture; },
        get gpuCompute() { return simulation.particleBackend.gpuCompute; },
        get positionVariable() { return simulation.particleBackend.positionVariable; },
        get velocityVariable() { return simulation.particleBackend.velocityVariable; },
        chunkCursor: 0,
        chunkBudget: 0,
        step() {
            return simulation.step();
        },
        syncController(nextController) {
            simulation.syncController(nextController);
        },
        syncParticleMetadata(positions, velocities) {
            if (positions && velocities) {
                if (positions.length !== simulation.positionData.length
                    || velocities.length !== simulation.velocityData.length) {
                    throw new RangeError('Causal CPU mirror buffers do not match particle texture capacity.');
                }
                simulation.positionData.set(positions);
                simulation.velocityData.set(velocities);
                simulation.gasParticleCount = 0;
            }
            for (let particle = 0; particle < simulation.particleCount; particle++) {
                const offset = particle * 4;
                simulation.masses[particle] = simulation.particleMetadataData[offset + 1];
                if (positions && velocities) {
                    simulation.velocities[particle * 3] = velocities[offset];
                    simulation.velocities[particle * 3 + 1] = velocities[offset + 1];
                    simulation.velocities[particle * 3 + 2] = velocities[offset + 2];
                    if (simulation.gasEnabled
                        && positions[offset + 3] > 0.5 && positions[offset + 3] < 1.5) {
                        simulation.gasParticleCount++;
                        simulation.particleStateData[offset + 1] = Math.max(
                            (positions[offset + 3] - 1) * simulation.gasEnergyScale,
                            0
                        ) * simulation.masses[particle];
                    }
                }
            }
            if (positions && velocities) simulation.cpuParticleStateCurrent = true;
        },
        setParticleCount(requestedCount) {
            if (!Number.isInteger(requestedCount)
                || requestedCount < simulation.particleCount
                || requestedCount > computation.capacity) {
                throw new RangeError(`Causal active particle count must be between ${simulation.particleCount} and ${computation.capacity}.`);
            }
            simulation.particleCount = requestedCount;
            simulation.controller.numberOfStars = requestedCount;
            computation.onCapacityChange?.(computation);
        },
        growParticleStorage(rendererRef, requestedCount, positions, velocities, metadata, state) {
            if (!Number.isInteger(requestedCount)
                || requestedCount <= simulation.particleCount
                || requestedCount > MAX_CAUSAL_PARTICLES) {
                throw new RangeError(
                    `Causal particle growth must remain within ${MAX_CAUSAL_PARTICLES} particles: ${requestedCount}.`
                );
            }
            if (positions.length < requestedCount * 4
                || velocities.length < requestedCount * 4
                || metadata.length < requestedCount * 4
                || state.length < requestedCount * 4) {
                throw new RangeError('Causal growth buffers do not contain all requested particle records.');
            }
            const maxSide = Math.min(rendererRef.capabilities.maxTextureSize, MAX_CAUSAL_TEXTURE_SIDE);
            const previousCapacity = simulation.textureSize * simulation.textureSize;
            let nextSide = Math.ceil(Math.sqrt(Math.max(requestedCount, previousCapacity * 1.5)));
            if (nextSide > maxSide) nextSide = Math.ceil(Math.sqrt(requestedCount));
            if (nextSide > maxSide) {
                throw new RangeError(
                    `Causal particle growth to ${requestedCount} exceeds the ${MAX_CAUSAL_PARTICLES}-particle limit.`
                );
            }

            const nextCapacity = nextSide * nextSide;
            const nextPositions = new Float32Array(nextCapacity * 4);
            const nextVelocities = new Float32Array(nextCapacity * 4);
            const nextMetadata = new Float32Array(nextCapacity * 4);
            const nextState = new Float32Array(nextCapacity * 4);
            nextPositions.set(positions.subarray(0, requestedCount * 4));
            nextVelocities.set(velocities.subarray(0, requestedCount * 4));
            nextMetadata.set(metadata.subarray(0, requestedCount * 4));
            nextState.set(state.subarray(0, requestedCount * 4));

            simulation.positionData = nextPositions;
            simulation.velocityData = nextVelocities;
            simulation.velocities = new Float64Array(requestedCount * 3);
            simulation.masses = new Float64Array(requestedCount);
            simulation.particleMetadataData = nextMetadata;
            simulation.particleStateData = nextState;
            simulation.particleCount = requestedCount;
            simulation.textureSize = nextSide;
            simulation.controller.numberOfStars = requestedCount;
            simulation.gasParticleCount = 0;
            for (let particle = 0; particle < requestedCount; particle++) {
                const offset = particle * 4;
                simulation.velocities[particle * 3] = nextVelocities[offset];
                simulation.velocities[particle * 3 + 1] = nextVelocities[offset + 1];
                simulation.velocities[particle * 3 + 2] = nextVelocities[offset + 2];
                simulation.masses[particle] = nextMetadata[offset + 1];
                if (nextPositions[offset + 3] > 0.5 && nextPositions[offset + 3] < 1.5) {
                    simulation.gasParticleCount++;
                }
            }

            const previousBackend = simulation.particleBackend;
            const nextBackend = new CausalParticleGPU(rendererRef, simulation);
            simulation.setParticleBackend(nextBackend);
            simulation.cpuParticleStateCurrent = true;
            previousBackend.dispose();
            computation.onCapacityChange?.(computation);
            return true;
        },
        dispose() {
            simulation.dispose();
        }
    };
    return computation;
}

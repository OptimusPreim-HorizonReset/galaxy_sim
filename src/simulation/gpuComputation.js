import * as THREE from 'three';
import { GPUComputationRenderer } from 'three/examples/jsm/misc/GPUComputationRenderer';
import computeShaderPosition from '../shaders/computeShaderPosition.glsl?raw';
import computeShaderVelocity from '../shaders/computeShaderVelocity.glsl?raw';
import {
    CHUNK_PAIR_BUDGET_MAX,
    HALO_RMAX_FACTOR,
    HALO_MERGE_RADIUS_FACTOR,
    PHYSICS_INTERVAL_MS,
    SIMULATION_TYPE
} from '../config/constants.js';
import { timeStepToMyrPerSec, universeTimeStepToMyrPerSec } from '../config/units.js';
import { buildHaloTexture } from '../physics/halo.js';
import { seedGalaxy, seedGalaxyCollision, seedUniverse } from '../physics/seed.js';
import {
    createParticleMetadataData,
    createParticleMetadataTexture,
    createParticleStateData,
    createParticleStateTexture
} from './particleMetadata.js';
import { disposeGpuComputation } from './gpuComputationCleanup.js';

const ESTIMATED_GPU_BYTES_PER_PARTICLE = 192;
const MAX_DYNAMIC_PARTICLE_GPU_BYTES = 256 * 1024 * 1024;

/**
 * GPGPU particle physics. Particle state lives in two WebGL textures of size
 * sqrt(N) x sqrt(N); each frame two compute passes run:
 *  - computeShaderVelocity.glsl: N-body gravity, updates velocities
 *  - computeShaderPosition.glsl: integrates positions (fixed 1/30 s timestep)
 */

/**
 * Create the GPGPU pipeline for the given controller: seed the initial
 * position/velocity textures and declare the velocity shader uniforms.
 *
 * @returns {{gpuCompute, positionVariable, velocityVariable, velocityUniforms, particleCount}}
 */
function createParticleGpuState(
    renderer,
    controller,
    textureSize,
    positionData,
    velocityData,
    metadataData,
    stateData,
    particleCount
) {
    const capacity = textureSize * textureSize;
    if (positionData.length !== capacity * 4
        || velocityData.length !== capacity * 4
        || metadataData.length !== capacity * 4
        || stateData.length !== capacity * 4
        || !Number.isInteger(particleCount)
        || particleCount < 1
        || particleCount > capacity) {
        throw new RangeError('Particle arrays, active count, and square GPU capacity do not match.');
    }

    const gpuCompute = new GPUComputationRenderer(textureSize, textureSize, renderer);
    if (!renderer.capabilities.isWebGL2) gpuCompute.setDataType(THREE.HalfFloatType);
    const positionInitial = gpuCompute.createTexture();
    const velocityInitial = gpuCompute.createTexture();
    positionInitial.image.data.set(positionData);
    velocityInitial.image.data.set(velocityData);
    const particleMetadataTexture = createParticleMetadataTexture(metadataData, textureSize);
    const particleStateTexture = createParticleStateTexture(stateData, textureSize);

    const velocityVariable = gpuCompute.addVariable(
        'textureVelocity', computeShaderVelocity, velocityInitial
    );
    const positionVariable = gpuCompute.addVariable(
        'texturePosition', computeShaderPosition, positionInitial
    );
    gpuCompute.setVariableDependencies(velocityVariable, [positionVariable, velocityVariable]);
    gpuCompute.setVariableDependencies(positionVariable, [positionVariable, velocityVariable]);

    const velocityUniforms = velocityVariable.material.uniforms;
    Object.assign(velocityUniforms, {
        gravity: { value: 0 },
        interactionRate: { value: 0 },
        timeStep: { value: 0 },
        uMaxAccelerationColor: { value: 0 },
        blackHoleForce: { value: 0 },
        luminosity: { value: 0 },
        uSoftening: { value: 0 },
        uStickiness: { value: 0 },
        uStickyRadius: { value: 0 },
        uGasPressure: { value: 0 },
        uFusionPressure: { value: 0 },
        uFusionSourceIds: { value: null },
        uFusionSourceCount: { value: 0 },
        uHaloGM: { value: 0 },
        uHaloCount: { value: 0 },
        uHalosMerged: { value: 0 },
        uHaloRMax: { value: controller.radius * HALO_RMAX_FACTOR },
        uHaloMergeRadius: { value: controller.radius * HALO_MERGE_RADIUS_FACTOR },
        uHaloProfile: { value: buildHaloTexture(controller.radius) },
        uParticleMetadata: { value: particleMetadataTexture },
        uParticleState: { value: particleStateTexture },
        uElementPairForce: { value: 1 },
        uParticleCount: { value: particleCount },
        uActiveTextureSize: { value: Math.ceil(Math.sqrt(particleCount)) },
        uGasMode: { value: 1 },
        uPairForceCap: {
            value: Number(controller.typeOfSimulation) === SIMULATION_TYPE.UNIVERSE ? 1 : 0
        }
    });
    const positionUniforms = positionVariable.material.uniforms;
    positionUniforms.uFusionAgeStep = { value: 0 };
    positionUniforms.uFusionDurationMyr = {
        value: controller.fusionFeedbackDurationMyr ?? 30
    };

    const error = gpuCompute.init();
    if (error !== null) {
        disposeGpuComputation(gpuCompute);
        particleMetadataTexture.dispose();
        particleStateTexture.dispose();
        velocityUniforms.uHaloProfile.value.dispose();
        throw new Error(`Failed to initialize particle GPU computation: ${error}`);
    }
    return {
        gpuCompute,
        positionVariable,
        velocityVariable,
        velocityUniforms,
        particleMetadataData: metadataData,
        particleMetadataTexture,
        particleStateData: stateData,
        particleStateTexture,
        particleCount,
        capacity,
        textureSize,
        dispose() {
            disposeGpuComputation(gpuCompute);
            particleMetadataTexture.dispose();
            particleStateTexture.dispose();
            velocityUniforms.uHaloProfile.value.dispose();
        }
    };
}

export function createComputation(renderer, controller, quality) {
    const textureSize = Math.round(Math.sqrt(controller.numberOfStars));
    const capacity = textureSize * textureSize;
    const dtPosition = { image: { data: new Float32Array(capacity * 4) } };
    const dtVelocity = { image: { data: new Float32Array(capacity * 4) } };

    const type = Number(controller.typeOfSimulation);
    if (type === SIMULATION_TYPE.GALAXY) {
        seedGalaxy(dtPosition, dtVelocity, controller);
    } else if (type === SIMULATION_TYPE.UNIVERSE) {
        seedUniverse(dtPosition, dtVelocity, controller, quality);
    } else if (type === SIMULATION_TYPE.GALAXY_COLLISION) {
        seedGalaxyCollision(dtPosition, dtVelocity, controller);
    }
    const particleMetadataData = createParticleMetadataData(
        dtPosition.image.data,
        controller.blackHoleForce
    );
    const particleStateData = createParticleStateData(dtPosition.image.data);
    const particleCount = dtPosition.image.data.length / 4;
    const computation = createParticleGpuState(
        renderer,
        controller,
        textureSize,
        dtPosition.image.data,
        dtVelocity.image.data,
        particleMetadataData,
        particleStateData,
        particleCount
    );

    // Particle count captured at creation: the "Number of stars" slider changes
    // the controller immediately but only takes effect after a restart.
    // chunkCursor tracks a velocity pass split over several frames (see
    // stepSemiImplicit); 0 means no accumulation is in progress. chunkBudget
    // is the live tile size, servo-adjusted by the app from the measured
    // frame time so the camera keeps its frame rate on any GPU.
    Object.assign(computation, {
        chunkCursor: 0,
        chunkBudget: CHUNK_PAIR_BUDGET_MAX
    });
    computation.setParticleCount = (requestedCount) => {
        if (!Number.isInteger(requestedCount) || requestedCount < computation.particleCount
            || requestedCount > computation.capacity) {
            throw new RangeError(`Active particle count must be between ${computation.particleCount} and ${computation.capacity}.`);
        }
        computation.particleCount = requestedCount;
        controller.numberOfStars = requestedCount;
        computation.velocityUniforms.uParticleCount.value = requestedCount;
        computation.velocityUniforms.uActiveTextureSize.value = Math.ceil(Math.sqrt(requestedCount));
        syncDynamicUniforms(computation, controller);
        computation.onCapacityChange?.(computation);
    };
    computation.growParticleStorage = (rendererRef, requestedCount, positions, velocities, metadata, state) => {
        if (!Number.isInteger(requestedCount) || requestedCount <= computation.particleCount) {
            throw new RangeError(`Growth count must exceed the active particle count: ${requestedCount}`);
        }
        if (positions.length < requestedCount * 4 || velocities.length < requestedCount * 4
            || metadata.length < requestedCount * 4 || state.length < requestedCount * 4) {
            throw new RangeError('Growth buffers do not contain all requested particle records.');
        }
        if (requestedCount <= computation.capacity) {
            computation.setParticleCount(requestedCount);
            return false;
        }

        const maxTextureSide = rendererRef.capabilities.maxTextureSize;
        const maxMemorySide = Math.floor(
            Math.sqrt(MAX_DYNAMIC_PARTICLE_GPU_BYTES / ESTIMATED_GPU_BYTES_PER_PARTICLE)
        );
        const maxSide = Math.min(maxTextureSide, maxMemorySide);
        let nextSide = Math.ceil(Math.sqrt(Math.max(requestedCount, computation.capacity * 1.5)));
        if (nextSide > maxSide) nextSide = Math.ceil(Math.sqrt(requestedCount));
        if (nextSide > maxSide) {
            throw new RangeError(
                `Particle growth to ${requestedCount} exceeds the GPU safety limit ${maxSide * maxSide}.`
            );
        }
        const nextCapacity = nextSide * nextSide;
        const nextPositions = new Float32Array(nextCapacity * 4);
        const nextVelocities = new Float32Array(nextCapacity * 4);
        const nextMetadata = new Float32Array(nextCapacity * 4);
        const nextParticleState = new Float32Array(nextCapacity * 4);
        nextPositions.set(positions.subarray(0, requestedCount * 4));
        nextVelocities.set(velocities.subarray(0, requestedCount * 4));
        nextMetadata.set(metadata.subarray(0, requestedCount * 4));
        nextParticleState.set(state.subarray(0, requestedCount * 4));

        const previousDispose = computation.dispose;
        const mergedHalos = computation.velocityUniforms.uHalosMerged.value;
        const nextState = createParticleGpuState(
            rendererRef,
            controller,
            nextSide,
            nextPositions,
            nextVelocities,
            nextMetadata,
            nextParticleState,
            requestedCount
        );
        Object.assign(computation, nextState);
        computation.chunkCursor = 0;
        computation.chunkBudget = CHUNK_PAIR_BUDGET_MAX;
        computation.velocityUniforms.uHalosMerged.value = mergedHalos;
        computation.setParticleCount(requestedCount);
        previousDispose();
        return true;
    };
    return computation;
}

/**
 * Push the GUI-adjustable physics parameters into the velocity shader uniforms.
 */
export function syncDynamicUniforms(computation, controller) {
    const uniforms = computation.velocityUniforms;
    uniforms['gravity'].value = controller.gravity;
    uniforms['interactionRate'].value = controller.interactionRate;
    uniforms['timeStep'].value = controller.timeStep;
    uniforms['uMaxAccelerationColor'].value = controller.maxAccelerationColor;
    uniforms['blackHoleForce'].value = controller.blackHoleForce;
    uniforms['luminosity'].value = controller.luminosity;
    uniforms['uSoftening'].value = controller.softening;
    uniforms['uStickiness'].value = controller.stickiness;
    uniforms['uStickyRadius'].value = controller.stickyRadius;
    uniforms['uGasPressure'].value = controller.gasPressure;
    uniforms['uFusionPressure'].value = controller.fusionPressure ?? 0;
    uniforms['uElementPairForce'].value = controller.elementalPairForceEnabled === false ? 0 : 1;
    // One halo per galaxy: single galaxy mode has one at the origin, collision
    // mode one per moving black hole. Halo mass is a multiple of its own
    // galaxy's luminous (particle) mass, so each collision galaxy gets the
    // same halo/stars ratio as the single-galaxy scenario.
    const type = Number(controller.typeOfSimulation);
    const simulatedMyrPerSec = type === SIMULATION_TYPE.UNIVERSE
        ? universeTimeStepToMyrPerSec(controller.timeStep)
        : timeStepToMyrPerSec(controller.timeStep);
    const positionUniforms = computation.positionVariable.material.uniforms;
    positionUniforms['uFusionAgeStep'].value = simulatedMyrPerSec * (PHYSICS_INTERVAL_MS / 1000);
    positionUniforms['uFusionDurationMyr'].value = controller.fusionFeedbackDurationMyr ?? 30;
    const haloCount = type === SIMULATION_TYPE.GALAXY ? 1
        : type === SIMULATION_TYPE.GALAXY_COLLISION ? 2 : 0;
    uniforms['uHaloCount'].value = haloCount;
    uniforms['uHaloMergeRadius'].value = controller.radius * HALO_MERGE_RADIUS_FACTOR;
    uniforms['uHaloGM'].value = haloCount > 0
        ? controller.gravity * controller.haloMassFactor * computation.particleCount / haloCount
        : 0.0;
}

/**
 * Run the two compute passes with semi-implicit (symplectic) Euler coupling.
 *
 * gpuCompute.compute() would feed BOTH passes the previous frame's textures, so
 * the position pass would integrate with the OLD velocity (explicit Euler).
 * Explicit Euler injects energy every frame proportionally to the square of the
 * orbital frequency: the galaxy center (fastest orbits) empties into a ring
 * within one orbital period and the disk slowly evaporates. Feeding the
 * position pass the freshly computed velocity instead makes the integrator
 * symplectic and orbits stable.
 */
/**
 * TDR protection: the velocity pass is issued in scissored tiles of at most
 * CHUNK_PAIR_BUDGET pair interactions each. One call to stepSemiImplicit
 * advances at most one tile, so no single GPU draw call can run long enough
 * to trip the Windows driver watchdog (black screens + lost WebGL contexts)
 * — whatever the particle count and interaction rate. While a heavy pass is
 * being accumulated over several frames the input textures stay frozen, and
 * the position pass + texture flip only happen once the last tile lands, so
 * the integrator stays exactly semi-implicit. Under extreme settings the
 * SIMULATION slows down arbitrarily far, but the page and the camera keep
 * rendering at full frame rate between tiles.
 *
 * @returns true if a full physics step completed during this call
 */
export function stepSemiImplicit(computation) {
    const { gpuCompute, positionVariable, velocityVariable, textureSize } = computation;
    const cur = gpuCompute.currentTextureIndex;
    const nxt = cur === 0 ? 1 : 0;
    const velRT = velocityVariable.renderTargets[nxt];
    const velUniforms = velocityVariable.material.uniforms;
    const totalPixels = textureSize * textureSize;

    if (computation.chunkCursor === 0) {
        // Velocity pass inputs: previous position and velocity. Bound once
        // per pass and untouched until it completes, even if it spans frames.
        velUniforms['texturePosition'].value = positionVariable.renderTargets[cur].texture;
        velUniforms['textureVelocity'].value = velocityVariable.renderTargets[cur].texture;
    }

    // Each fragment loops over N x rate^2 other particles; size the tile so
    // one draw stays within the current pair-interaction budget (min 1
    // pixel: a single fragment is at most N interactions, always tiny).
    const rate = velUniforms['interactionRate'].value;
    const perPixel = Math.max(1, computation.particleCount * rate * rate);
    const maxPixels = Math.max(1, Math.floor(computation.chunkBudget / perPixel));

    if (maxPixels >= totalPixels) {
        velRT.scissorTest = false;
        gpuCompute.doRenderTarget(velocityVariable.material, velRT);
        computation.chunkCursor = totalPixels;
    } else {
        // Scissored tile at the row-major cursor: full rows while the budget
        // allows, single-row segments when even one row exceeds it. The
        // renderer's scissored clear + fullscreen quad only touch the tile,
        // so tiles from earlier frames persist in the target.
        const cursor = computation.chunkCursor;
        const y = Math.floor(cursor / textureSize);
        const x = cursor % textureSize;
        let w;
        let h;
        if (x === 0 && maxPixels >= textureSize) {
            w = textureSize;
            h = Math.min(Math.floor(maxPixels / textureSize), textureSize - y);
        } else {
            w = Math.min(maxPixels, textureSize - x);
            h = 1;
        }
        velRT.scissorTest = true;
        velRT.scissor.set(x, y, w, h);
        gpuCompute.doRenderTarget(velocityVariable.material, velRT);
        velRT.scissorTest = false;
        computation.chunkCursor = cursor + w * h;
    }

    if (computation.chunkCursor < totalPixels) return false;
    computation.chunkCursor = 0;

    // Position pass: reads previous position but the NEW velocity — cheap
    // (no pair loop), always a single full draw
    const posUniforms = positionVariable.material.uniforms;
    posUniforms['texturePosition'].value = positionVariable.renderTargets[cur].texture;
    posUniforms['textureVelocity'].value = velocityVariable.renderTargets[nxt].texture;
    gpuCompute.doRenderTarget(positionVariable.material, positionVariable.renderTargets[nxt]);

    gpuCompute.currentTextureIndex = nxt;
    return true;
}

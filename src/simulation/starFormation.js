import * as THREE from 'three';
import {
    getElementSpawnProfile,
    MAX_DIRECT_GAS_ATOMIC_NUMBER,
    selectElementSpecies
} from '../config/elementalSpecies.js';
import {
    getElementPairMultiplier,
    PARTICLE_STATE_FLAG,
    setParticleElementMetadata
} from './particleMetadata.js';
import { scanGasMergerPairs, sphSphereIntersectionOverUnion } from './gasMergerScan.js';
import { WebGL2PixelReadback } from './webgl2PixelReadback.js';

export { sphSphereIntersectionOverUnion } from './gasMergerScan.js';

const GAS_ROLE = 1;
const NEWBORN_STAR_ROLE = 0.49;
const MIN_SOURCE_PARTICLES = 3;
const MAX_SOURCE_PARTICLES = 5;
const MAX_EVENTS_PER_SCAN = 16;
const MAX_GAS_MERGES_PER_SCAN = 64;
const MIN_GAS_MERGER_SCAN_INTERVAL = 2;
const MAX_GAS_MERGER_SCAN_INTERVAL = 4;
const GAS_MERGER_SCAN_PARTICLES_PER_INTERVAL = 25_000;
const SCAN_STEPS_PER_100K = 30;
const MAX_FUSION_SOURCES = 64;
const MAX_ELEMENT_FUSIONS_PER_SCAN = 4;
const MAX_INITIAL_FUSION_PAIR_ESCAPE_FRACTION = 0.1;
const MAX_INITIAL_CLUSTER_STEP_DISPLACEMENT_FRACTION = 0.01;
// Position integration in computeShaderPosition.glsl uses a fixed 1/30 step.
const PARTICLE_POSITION_STEP_SECONDS = 1 / 30;
const ELEMENTAL_GLOW_TRANSITION_LOW = 0.3;
const ELEMENTAL_GLOW_TRANSITION_HIGH = 0.7;
const ELEMENTAL_GLOW_TRANSITION_TARGET = 0.5;

export function planFormationBudget(sourceCount, efficiency) {
    if (!Number.isInteger(sourceCount) || sourceCount < MIN_SOURCE_PARTICLES) {
        return { starCount: 0, returnedGasCount: 0 };
    }

    const starCount = Math.max(1, Math.min(3, Math.floor(sourceCount * THREE.MathUtils.clamp(efficiency, 0, 1))));
    return {
        starCount,
        returnedGasCount: sourceCount - starCount
    };
}

export function splitGasPair(recipientPosition, donorPosition, recipientVelocity, donorVelocity, axis, separation, driftSpeed) {
    const centerPosition = recipientPosition.map((value, i) => 0.5 * (value + donorPosition[i]));
    const centerVelocity = recipientVelocity.map((value, i) => 0.5 * (value + donorVelocity[i]));

    return {
        recipientPosition: centerPosition.map((value, i) => value - axis[i] * separation * 0.5),
        donorPosition: centerPosition.map((value, i) => value + axis[i] * separation * 0.5),
        recipientVelocity: centerVelocity.map((value, i) => value - axis[i] * driftSpeed * 0.5),
        donorVelocity: centerVelocity.map((value, i) => value + axis[i] * driftSpeed * 0.5)
    };
}

function hash32(value) {
    value = Math.imul(value ^ (value >>> 16), 0x7feb352d);
    value = Math.imul(value ^ (value >>> 15), 0x846ca68b);
    return (value ^ (value >>> 16)) >>> 0;
}

function seededRandom(seed) {
    let state = seed >>> 0;
    return () => {
        state = (state + 0x6d2b79f5) >>> 0;
        let value = state;
        value = Math.imul(value ^ (value >>> 15), value | 1);
        value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
        return ((value ^ (value >>> 14)) >>> 0) / 0x100000000;
    };
}

function gaussianRandom(random) {
    const u = Math.max(random(), 1e-12);
    const v = random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function vectorLength(vector) {
    return Math.hypot(vector[0], vector[1], vector[2]);
}

function vectorCross(a, b) {
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    ];
}

function createElementCluster(
    profile,
    sourceIds,
    positions,
    velocities,
    metadata,
    controller,
    random,
    maximumSpeed = Infinity,
    preserveMassAndMomentum = false
) {
    const center = [0, 0, 0];
    const centerVelocity = [0, 0, 0];
    const sourceMasses = [];
    let totalSourceMass = 0;
    for (const index of sourceIds) {
        const offset = index * 4;
        const mass = metadata[offset + 1];
        if (!Number.isFinite(mass) || mass <= 0) {
            throw new RangeError('Element-cluster source masses must be finite and positive.');
        }
        sourceMasses.push(mass);
        totalSourceMass += mass;
        for (let axis = 0; axis < 3; axis++) {
            center[axis] += positions[offset + axis] * mass;
            centerVelocity[axis] += velocities[offset + axis] * mass;
        }
    }
    for (let axis = 0; axis < 3; axis++) {
        center[axis] /= totalSourceMass;
        centerVelocity[axis] /= totalSourceMass;
    }

    const orientation = profile.orientation;
    const reference = Math.abs(orientation[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    const firstAxis = vectorCross(orientation, reference);
    const firstLength = vectorLength(firstAxis) || 1;
    for (let axis = 0; axis < 3; axis++) firstAxis[axis] /= firstLength;
    const secondAxis = vectorCross(orientation, firstAxis);
    const baseRadius = Math.max(controller.stickyRadius * 0.12, controller.softening * 0.05, 1e-4);
    const clusterRadius = baseRadius * profile.radiusFactor;
    const count = profile.count;
    const clusterPositions = new Float64Array(count * 3);
    const clusterVelocities = new Float64Array(count * 3);

    for (let particle = 0; particle < count; particle++) {
        const radius = clusterRadius * Math.sqrt(random());
        const angle = random() * Math.PI * 2;
        const thickness = (random() - 0.5) * clusterRadius * 0.12;
        const offset = particle * 3;
        for (let axis = 0; axis < 3; axis++) {
            clusterPositions[offset + axis] = center[axis]
                + firstAxis[axis] * radius * Math.cos(angle)
                + secondAxis[axis] * radius * Math.sin(angle)
                + orientation[axis] * thickness;
        }
        if (!preserveMassAndMomentum) {
            const massPosition = (particle + 0.5) * totalSourceMass / count;
            let parentIndex = sourceIds.length - 1;
            let cumulativeMass = 0;
            for (let source = 0; source < sourceIds.length; source++) {
                cumulativeMass += sourceMasses[source];
                if (massPosition < cumulativeMass) {
                    parentIndex = source;
                    break;
                }
            }
            const parentOffset = sourceIds[parentIndex] * 4;
            const speed = Math.hypot(
                velocities[parentOffset],
                velocities[parentOffset + 1],
                velocities[parentOffset + 2]
            );
            if (!Number.isFinite(speed) || speed > maximumSpeed) {
                throw new RangeError('Parent gas velocity exceeds the causal particle speed limit.');
            }
            for (let axis = 0; axis < 3; axis++) {
                clusterVelocities[offset + axis] = velocities[parentOffset + axis];
            }
        }
    }

    if (preserveMassAndMomentum) {
        const clusterParticleMass = totalSourceMass / count;
        const massTolerance = totalSourceMass * 1e-12;
        let sourceIndex = 0;
        let remainingSourceMass = sourceMasses[0];
        for (let particle = 0; particle < count; particle++) {
            let remainingClusterMass = clusterParticleMass;
            const momentum = [0, 0, 0];
            while (remainingClusterMass > massTolerance) {
                if (sourceIndex >= sourceIds.length) {
                    throw new Error('Element cluster mass allocation exceeded its gas source mass.');
                }
                const contributionMass = Math.min(remainingClusterMass, remainingSourceMass);
                const sourceOffset = sourceIds[sourceIndex] * 4;
                const speed = Math.hypot(
                    velocities[sourceOffset],
                    velocities[sourceOffset + 1],
                    velocities[sourceOffset + 2]
                );
                if (!Number.isFinite(speed) || speed > maximumSpeed) {
                    throw new RangeError('Parent gas velocity exceeds the causal particle speed limit.');
                }
                for (let axis = 0; axis < 3; axis++) {
                    momentum[axis] += contributionMass * velocities[sourceOffset + axis];
                }
                remainingClusterMass -= contributionMass;
                remainingSourceMass -= contributionMass;
                if (remainingSourceMass <= massTolerance) {
                    sourceIndex++;
                    remainingSourceMass = sourceMasses[sourceIndex] ?? 0;
                }
            }
            const offset = particle * 3;
            for (let axis = 0; axis < 3; axis++) {
                clusterVelocities[offset + axis] = momentum[axis] / clusterParticleMass;
            }
        }
    }

    return {
        center,
        centerVelocity,
        totalSourceMass,
        positions: clusterPositions,
        velocities: clusterVelocities
    };
}

function randomUnitVector(seed) {
    const a = hash32(seed) / 0x100000000 * 2 - 1;
    const b = hash32(seed ^ 0x9e3779b9) / 0x100000000 * 2 - 1;
    const c = hash32(seed ^ 0x85ebca6b) / 0x100000000 * 2 - 1;
    const length = Math.hypot(a, b, c) || 1;
    return [a / length, b / length, c / length];
}

function cellKey(x, y, z) {
    return `${x},${y},${z}`;
}

function isGasParticleRole(role) {
    return role > 0.5 && role < 1.5;
}

function getParticlePosition(positions, index) {
    const offset = index * 4;
    return [positions[offset], positions[offset + 1], positions[offset + 2]];
}

function getParticleVelocity(velocities, index) {
    const offset = index * 4;
    return [velocities[offset], velocities[offset + 1], velocities[offset + 2]];
}

function distanceSquared(a, b) {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

export class StarFormationSystem {
    constructor() {
        this.stepsSinceScan = 0;
        this.lastScanMyr = null;
        this.eventSerial = 0;
        this.fusionSerial = 0;
        this.positions = null;
        this.velocities = null;
        this.hasDensity = null;
        this.previousDensity = null;
        this.denseTimeMyr = null;
        this.splitOnce = null;
        this.gasDensity = null;
        this.uploadData = null;
        this.uploadTexture = null;
        this.uploadHalfFloat = false;
        this.uploadPosition = new THREE.Vector2();
        this.eventCount = 0;
        this.fusionEventCount = 0;
        this.hasElementalParticles = false;
        this.lastReadbackMs = 0;
        this.lastReadbackLatencyMs = 0;
        this.lastGasMergeScanMs = 0;
        this.positionReadback = null;
        this.velocityReadback = null;
        this.gasDensityReadback = null;
        this.pendingReadback = null;
        this.gasMergerWorker = null;
        this.pendingGasMergerScan = null;
        this.gasMergerRequestSerial = 0;
        this.gasDensity = null;
        this.useExternalGasDensity = false;
        this.fusionSources = new Map();
        this.gasPairPersistence = new Map();
        this.gasMergeScanSerial = 0;
        this.gasMergeScanInterval = null;
        this.fusionSourceData = new Float32Array(MAX_FUSION_SOURCES * 4);
        this.fusionSourceTexture = new THREE.DataTexture(
            this.fusionSourceData, MAX_FUSION_SOURCES, 1, THREE.RGBAFormat, THREE.FloatType
        );
        this.fusionSourceTexture.minFilter = THREE.NearestFilter;
        this.fusionSourceTexture.magFilter = THREE.NearestFilter;
        this.fusionSourceTexture.generateMipmaps = false;
        this.fusionSourceTexture.needsUpdate = true;
        this.fusionSourcesDirty = true;
    }

    bindComputation(computation) {
        if (!computation.velocityUniforms?.uFusionSourceIds) return;
        computation.velocityUniforms['uFusionSourceIds'].value = this.fusionSourceTexture;
        computation.velocityUniforms['uFusionSourceCount'].value = 0;
    }

    get hasPendingReadback() {
        return this.pendingReadback !== null || this.pendingGasMergerScan !== null;
    }

    update(renderer, computation, controller, simulatedMyr) {
        this.lastReadbackMs = 0;
        this.lastGasMergeScanMs = 0;
        if (this.pendingReadback) {
            this.pollPendingReadback(renderer);
            return;
        }
        if (this.pendingGasMergerScan) {
            this.pollGasMergerWorker(renderer);
            return;
        }
        if (computation.velocityUniforms?.uFusionSourceIds) {
            this.pruneFusionSources(simulatedMyr, controller.fusionFeedbackDurationMyr ?? 30);
            this.syncFusionSources(computation.velocityUniforms);
        }
        const hasGas = controller.gasFraction > 0;
        const starFormationEnabled = controller.starFormationEnabled && hasGas;
        const gasMergersEnabled = controller.gasMergersEnabled !== false
            && hasGas
            && computation.particleMetadataData
            && computation.particleStateData;
        if (!gasMergersEnabled) {
            this.gasMergeScanSerial = 0;
            this.gasMergeScanInterval = null;
            if (this.gasPairPersistence.size > 0) this.gasPairPersistence.clear();
        }
        const elementalFusionEnabled = controller.elementalFusionEnabled !== false
            && this.hasElementalParticles
            && computation.particleMetadataData
            && computation.particleStateData;
        if (!starFormationEnabled && !gasMergersEnabled && !elementalFusionEnabled) return;

        const particleCount = computation.particleCount;
        const capacity = computation.capacity ?? computation.textureSize * computation.textureSize;
        const scanEvery = Math.max(15, Math.ceil(particleCount / 100000) * SCAN_STEPS_PER_100K);
        this.stepsSinceScan++;
        if (this.stepsSinceScan < scanEvery) return;
        this.stepsSinceScan = 0;

        this.ensureBuffers(capacity);
        const { gpuCompute, positionVariable, velocityVariable, textureSize } = computation;
        let positionTarget = gpuCompute.getCurrentRenderTarget(positionVariable);
        let velocityTarget = gpuCompute.getCurrentRenderTarget(velocityVariable);
        const positionType = positionTarget.texture.type;
        const velocityType = velocityTarget.texture.type;
        if (renderer.capabilities?.isWebGL2) {
            this.startStateReadback(
                renderer,
                positionTarget,
                velocityTarget,
                textureSize,
                positionType,
                velocityType,
                particleCount,
                controller,
                computation,
                simulatedMyr
            );
            return;
        }

        const readbackStart = performance.now();
        this.readState(renderer, positionTarget, velocityTarget, textureSize, positionType, velocityType);
        this.lastReadbackMs = performance.now() - readbackStart;
        this.processReadState(
            renderer,
            computation,
            controller,
            simulatedMyr,
            particleCount,
            positionTarget,
            velocityTarget,
            positionType,
            velocityType
        );
    }

    startStateReadback(
        renderer,
        positionTarget,
        velocityTarget,
        textureSize,
        positionType,
        velocityType,
        particleCount,
        controller,
        computation,
        simulatedMyr
    ) {
        this.positionReadback ??= new WebGL2PixelReadback(renderer);
        this.velocityReadback ??= new WebGL2PixelReadback(renderer);
        const causalGasDensityTarget = computation.causal
            && computation.causalSimulation.gasEnabled
            ? computation.gasDensityTarget
            : null;
        if (computation.causal && computation.causalSimulation.gasEnabled
            && !causalGasDensityTarget) {
            throw new Error('Causal star-formation scans require the current SPH density target.');
        }
        if (causalGasDensityTarget) this.gasDensityReadback ??= new WebGL2PixelReadback(renderer);
        const start = performance.now();
        this.positionReadback.start(positionTarget, textureSize, textureSize, positionType);
        try {
            this.velocityReadback.start(velocityTarget, textureSize, textureSize, velocityType);
            if (causalGasDensityTarget) {
                this.gasDensityReadback.start(
                    causalGasDensityTarget,
                    textureSize,
                    textureSize,
                    causalGasDensityTarget.texture.type
                );
            }
        } catch (error) {
            this.positionReadback.cancelPending();
            this.velocityReadback.cancelPending();
            this.gasDensityReadback?.cancelPending();
            throw error;
        }
        this.pendingReadback = {
            requestedAt: performance.now(),
            particleCount,
            simulatedMyr,
            controller,
            computation,
            positionTarget,
            velocityTarget,
            gasDensityTarget: causalGasDensityTarget,
            textureSize,
            positionType,
            velocityType,
            gasDensityType: causalGasDensityTarget?.texture.type ?? null,
            positionData: null,
            velocityData: null,
            gasDensityData: null
        };
        this.lastReadbackMs = performance.now() - start;
    }

    pollPendingReadback(renderer) {
        const pending = this.pendingReadback;
        if (!pending) return;
        const pollStart = performance.now();
        if (!pending.positionData) pending.positionData = this.positionReadback.poll();
        if (!pending.velocityData) pending.velocityData = this.velocityReadback.poll();
        if (pending.gasDensityTarget && !pending.gasDensityData) {
            pending.gasDensityData = this.gasDensityReadback.poll();
        }
        this.lastReadbackMs = performance.now() - pollStart;
        if (!pending.positionData || !pending.velocityData
            || (pending.gasDensityTarget && !pending.gasDensityData)) return;

        this.pendingReadback = null;
        const valueCount = this.positions.length;
        if (pending.positionType === THREE.HalfFloatType) {
            for (let i = 0; i < valueCount; i++) {
                this.positions[i] = THREE.DataUtils.fromHalfFloat(pending.positionData[i]);
            }
        } else {
            this.positions.set(pending.positionData);
        }
        if (pending.velocityType === THREE.HalfFloatType) {
            for (let i = 0; i < valueCount; i++) {
                this.velocities[i] = THREE.DataUtils.fromHalfFloat(pending.velocityData[i]);
            }
        } else {
            this.velocities.set(pending.velocityData);
        }
        this.useExternalGasDensity = Boolean(pending.gasDensityTarget);
        if (pending.gasDensityData) {
            const densityValues = this.gasDensity.length;
            if (pending.gasDensityType === THREE.HalfFloatType) {
                for (let particle = 0; particle < densityValues; particle++) {
                    this.gasDensity[particle] = THREE.DataUtils.fromHalfFloat(
                        pending.gasDensityData[particle * 4]
                    );
                }
            } else {
                for (let particle = 0; particle < densityValues; particle++) {
                    this.gasDensity[particle] = pending.gasDensityData[particle * 4];
                }
            }
        }
        this.lastReadbackLatencyMs = performance.now() - pending.requestedAt;
        this.processReadState(
            renderer,
            pending.computation,
            pending.controller,
            pending.simulatedMyr,
            pending.particleCount,
            pending.positionTarget,
            pending.velocityTarget,
            pending.positionType,
            pending.velocityType
        );
    }

    processReadState(
        renderer,
        computation,
        controller,
        simulatedMyr,
        particleCount,
        positionTarget,
        velocityTarget,
        positionType,
        velocityType
    ) {
        const hasGas = controller.gasFraction > 0;
        const starFormationEnabled = controller.starFormationEnabled && hasGas;
        const gasMergersEnabled = controller.gasMergersEnabled !== false
            && hasGas
            && computation.particleMetadataData
            && computation.particleStateData;
        const elementalFusionEnabled = controller.elementalFusionEnabled !== false
            && this.hasElementalParticles
            && computation.particleMetadataData
            && computation.particleStateData;
        if (this.lastScanMyr === null) {
            this.seedDensityHistory(particleCount);
            this.lastScanMyr = simulatedMyr;
            return;
        }

        const elapsedMyr = Math.max(0, simulatedMyr - this.lastScanMyr);
        this.lastScanMyr = simulatedMyr;
        if (computation.causal) {
            computation.syncParticleMetadata?.(this.positions, this.velocities);
        }
        const candidates = this.updateDensityHistory(particleCount, controller, elapsedMyr);
        const scanMergers = this.shouldScanGasMergers(gasMergersEnabled, particleCount);
        if (scanMergers && renderer.capabilities?.isWebGL2 && typeof Worker === 'function') {
            this.startGasMergerWorkerScan({
                computation,
                controller,
                simulatedMyr,
                particleCount,
                positionType,
                velocityType,
                elapsedMyr,
                candidates
            });
            return;
        }
        const changes = scanMergers
            ? this.mergeGasParticles(particleCount, controller, simulatedMyr, computation)
            : new Set();
        this.finishReadState(
            renderer,
            computation,
            controller,
            simulatedMyr,
            particleCount,
            positionType,
            velocityType,
            elapsedMyr,
            candidates,
            changes
        );
    }

    finishReadState(
        renderer,
        computation,
        controller,
        simulatedMyr,
        particleCount,
        positionType,
        velocityType,
        elapsedMyr,
        candidates,
        changes
    ) {
        const starFormationEnabled = controller.starFormationEnabled && controller.gasFraction > 0;
        const elementalFusionEnabled = controller.elementalFusionEnabled !== false
            && this.hasElementalParticles
            && computation.particleMetadataData
            && computation.particleStateData;
        if (starFormationEnabled && candidates.length > 0) {
            for (const index of this.createEvents(
                candidates, particleCount, controller, simulatedMyr, renderer, computation
            )) {
                changes.add(index);
            }
        }
        if (elementalFusionEnabled && elapsedMyr > 0) {
            for (const index of this.createFusionEvents(
                computation.particleCount,
                elapsedMyr,
                simulatedMyr,
                controller,
                renderer,
                computation
            )) {
                changes.add(index);
            }
        }
        if (changes.size === 0) return;

        const positionTarget = computation.gpuCompute.getCurrentRenderTarget(
            computation.positionVariable
        );
        const velocityTarget = computation.gpuCompute.getCurrentRenderTarget(
            computation.velocityVariable
        );
        for (const index of changes) {
            this.uploadParticle(renderer, positionTarget.texture, index, this.positions, positionType);
            this.uploadParticle(renderer, velocityTarget.texture, index, this.velocities, velocityType);
        }
        computation.syncParticleMetadata?.(this.positions, this.velocities);
        if (computation.particleMetadataTexture) {
            computation.particleMetadataTexture.needsUpdate = true;
        }
        if (computation.particleStateTexture) {
            computation.particleStateTexture.needsUpdate = true;
        }
        if (computation.velocityUniforms?.uFusionSourceIds) {
            this.syncFusionSources(computation.velocityUniforms);
        }
    }

    startGasMergerWorkerScan({
        computation,
        controller,
        simulatedMyr,
        particleCount,
        positionType,
        velocityType,
        elapsedMyr,
        candidates
    }) {
        this.gasMergerWorker ??= new Worker(
            new URL('./gasMergerWorker.js', import.meta.url),
            { type: 'module' }
        );
        this.gasMergerWorker.onmessage = (event) => {
            const pending = this.pendingGasMergerScan;
            if (pending && event.data.id === pending.id) pending.response = event.data;
        };
        this.gasMergerWorker.onerror = (event) => {
            const pending = this.pendingGasMergerScan;
            if (pending) {
                pending.error = new Error(event.message || 'Gas-merger worker failed.');
            }
        };

        const id = ++this.gasMergerRequestSerial;
        const positions = this.positions.slice(0, particleCount * 4);
        const velocities = this.velocities.slice(0, particleCount * 4);
        const metadata = computation.particleMetadataData.slice(0, particleCount * 4);
        const state = computation.particleStateData.slice(0, particleCount * 4);
        const denseTimeMyr = this.denseTimeMyr.slice(0, particleCount);
        const gasDensity = this.useExternalGasDensity
            ? this.gasDensity.slice(0, particleCount)
            : null;
        const pairPersistence = new Float64Array(this.gasPairPersistence.size * 4);
        let pairOffset = 0;
        for (const [pair, timer] of this.gasPairPersistence) {
            pairPersistence[pairOffset++] = pair;
            pairPersistence[pairOffset++] = timer.startMyr;
            pairPersistence[pairOffset++] = timer.first ?? -1;
            pairPersistence[pairOffset++] = timer.second ?? -1;
        }
        const mergeController = {
            gasMergeSmoothingLength: controller.gasMergeSmoothingLength,
            gasMergeIoUThreshold: controller.gasMergeIoUThreshold,
            gasMergeHysteresisFraction: controller.gasMergeHysteresisFraction,
            gasMergePersistenceMyr: controller.gasMergePersistenceMyr,
            gasSoundSpeed: controller.gasSoundSpeed,
            gasPressure: controller.gasPressure,
            gravity: controller.gravity,
            softening: controller.softening,
            starFormationDensityThreshold: controller.starFormationDensityThreshold,
            smbhFormationDensityMultiplier: controller.smbhFormationDensityMultiplier,
            smbhFormationHoldMyr: controller.smbhFormationHoldMyr
        };
        const transfer = [
            positions.buffer,
            velocities.buffer,
            metadata.buffer,
            state.buffer,
            denseTimeMyr.buffer,
            pairPersistence.buffer
        ];
        if (gasDensity) transfer.push(gasDensity.buffer);

        this.pendingGasMergerScan = {
            id,
            computation,
            controller,
            simulatedMyr,
            particleCount,
            positionType,
            velocityType,
            elapsedMyr,
            candidates,
            response: null,
            error: null
        };
        try {
            this.gasMergerWorker.postMessage({
                id,
                particleCount,
                positions,
                velocities,
                metadata,
                state,
                denseTimeMyr,
                gasDensity,
                pairPersistence,
                controller: mergeController,
                simulatedMyr,
                candidateLimit: MAX_GAS_MERGES_PER_SCAN * 8
            }, transfer);
        } catch (error) {
            this.pendingGasMergerScan = null;
            throw error;
        }
    }

    pollGasMergerWorker(renderer) {
        const pending = this.pendingGasMergerScan;
        if (!pending) return;
        if (pending.error) {
            this.pendingGasMergerScan = null;
            this.gasMergerWorker?.terminate();
            this.gasMergerWorker = null;
            throw pending.error;
        }
        const response = pending.response;
        if (!response) return;
        this.pendingGasMergerScan = null;
        if (response.error) {
            const error = new Error(response.error.message);
            error.name = response.error.name || 'Error';
            throw error;
        }
        if (!(response.pairPersistence instanceof Float64Array)
            || response.pairPersistence.length % 4 !== 0
            || !Array.isArray(response.candidates)
            || !Number.isFinite(response.scanMs)) {
            throw new Error('Gas-merger worker returned an invalid scan result.');
        }

        if (pending.controller.gasMergersEnabled === false
            || !(pending.controller.gasFraction > 0)) {
            this.gasPairPersistence.clear();
        } else {
            this.gasPairPersistence = new Map();
            for (let offset = 0; offset < response.pairPersistence.length; offset += 4) {
                this.gasPairPersistence.set(response.pairPersistence[offset], {
                    startMyr: response.pairPersistence[offset + 1],
                    first: response.pairPersistence[offset + 2],
                    second: response.pairPersistence[offset + 3]
                });
            }
        }
        const changes = pending.controller.gasMergersEnabled === false
            || !(pending.controller.gasFraction > 0)
            ? new Set()
            : this.applyGasMergerCandidates(
                response.candidates,
                pending.particleCount,
                pending.simulatedMyr,
                pending.controller,
                pending.computation
            );
        this.lastGasMergeScanMs = response.scanMs;
        this.finishReadState(
            renderer,
            pending.computation,
            pending.controller,
            pending.simulatedMyr,
            pending.particleCount,
            pending.positionType,
            pending.velocityType,
            pending.elapsedMyr,
            pending.candidates,
            changes
        );
    }

    applyGasMergerCandidates(candidates, particleCount, simulatedMyr, controller, computation) {
        const metadata = computation.particleMetadataData;
        const consumed = new Uint8Array(particleCount);
        const mergedParticles = new Set();
        const changes = new Set();
        let merges = 0;
        for (const candidate of candidates) {
            if (merges >= MAX_GAS_MERGES_PER_SCAN) break;
            const { first, second, promote } = candidate;
            if (consumed[first] || consumed[second]) continue;
            const firstOffset = first * 4;
            const secondOffset = second * 4;
            if (!isGasParticleRole(this.positions[firstOffset + 3])
                || !isGasParticleRole(this.positions[secondOffset + 3])
                || metadata[firstOffset + 3] < 0.5
                || metadata[secondOffset + 3] < 0.5) continue;
            this.mergeGasPair(first, second, promote, simulatedMyr, controller, computation);
            consumed[first] = 1;
            consumed[second] = 1;
            mergedParticles.add(first);
            mergedParticles.add(second);
            changes.add(first);
            changes.add(second);
            merges++;
        }
        if (mergedParticles.size > 0) {
            for (const [pairId, timer] of this.gasPairPersistence) {
                if (mergedParticles.has(timer.first) || mergedParticles.has(timer.second)) {
                    this.gasPairPersistence.delete(pairId);
                }
            }
        }
        return changes;
    }

    shouldScanGasMergers(enabled, particleCount = 0) {
        if (!enabled) {
            this.gasMergeScanSerial = 0;
            this.gasMergeScanInterval = null;
            return false;
        }
        const interval = Math.min(
            MAX_GAS_MERGER_SCAN_INTERVAL,
            Math.max(
                MIN_GAS_MERGER_SCAN_INTERVAL,
                Math.ceil(particleCount / GAS_MERGER_SCAN_PARTICLES_PER_INTERVAL)
            )
        );
        if (this.gasMergeScanInterval !== interval) {
            this.gasMergeScanInterval = interval;
            this.gasMergeScanSerial = 0;
        }
        this.gasMergeScanSerial++;
        return this.gasMergeScanSerial % interval === 0;
    }

    pruneFusionSources(simulatedMyr, durationMyr) {
        let changed = false;
        for (const [index, birthMyr] of this.fusionSources) {
            if (simulatedMyr - birthMyr >= durationMyr) {
                this.fusionSources.delete(index);
                changed = true;
            }
        }
        if (changed) this.fusionSourcesDirty = true;
    }

    syncFusionSources(uniforms) {
        if (!this.fusionSourcesDirty) return;

        this.fusionSourceData.fill(0);
        let count = 0;
        for (const index of this.fusionSources.keys()) {
            if (count >= MAX_FUSION_SOURCES) break;
            const offset = count * 4;
            this.fusionSourceData[offset] = index;
            this.fusionSourceData[offset + 1] = 1.0;
            count++;
        }
        this.fusionSourceTexture.needsUpdate = true;
        uniforms['uFusionSourceIds'].value = this.fusionSourceTexture;
        uniforms['uFusionSourceCount'].value = count;
        this.fusionSourcesDirty = false;
    }

    ensureBuffers(particleCount) {
        if (this.positions && this.positions.length === particleCount * 4) return;
        const previousPositions = this.positions;
        const previousVelocities = this.velocities;
        const previousHasDensity = this.hasDensity;
        const previousDensity = this.previousDensity;
        const previousDenseTime = this.denseTimeMyr;
        const previousSplitOnce = this.splitOnce;
        const previousGasDensity = this.gasDensity;
        const previousCount = previousPositions ? previousPositions.length / 4 : 0;
        const copyCount = Math.min(previousCount, particleCount);
        this.positions = new Float32Array(particleCount * 4);
        this.velocities = new Float32Array(particleCount * 4);
        this.hasDensity = new Uint8Array(particleCount);
        this.previousDensity = new Float32Array(particleCount);
        this.denseTimeMyr = new Float32Array(particleCount);
        this.splitOnce = new Uint8Array(particleCount);
        this.gasDensity = new Float32Array(particleCount);
        if (previousPositions) {
            this.positions.set(previousPositions.subarray(0, copyCount * 4));
            this.velocities.set(previousVelocities.subarray(0, copyCount * 4));
            this.hasDensity.set(previousHasDensity.subarray(0, copyCount));
            this.previousDensity.set(previousDensity.subarray(0, copyCount));
            this.denseTimeMyr.set(previousDenseTime.subarray(0, copyCount));
            this.splitOnce.set(previousSplitOnce.subarray(0, copyCount));
            this.gasDensity.set(previousGasDensity.subarray(0, copyCount));
        } else {
            this.lastScanMyr = null;
            this.stepsSinceScan = 0;
        }
    }

    readState(renderer, positionTarget, velocityTarget, textureSize, positionType, velocityType) {
        this.useExternalGasDensity = false;
        const count = this.positions.length;
        const positionIsHalf = positionType === THREE.HalfFloatType;
        const velocityIsHalf = velocityType === THREE.HalfFloatType;

        if (positionIsHalf) {
            const raw = new Uint16Array(count);
            renderer.readRenderTargetPixels(positionTarget, 0, 0, textureSize, textureSize, raw);
            for (let i = 0; i < count; i++) this.positions[i] = THREE.DataUtils.fromHalfFloat(raw[i]);
        } else {
            renderer.readRenderTargetPixels(positionTarget, 0, 0, textureSize, textureSize, this.positions);
        }

        if (velocityIsHalf) {
            const raw = new Uint16Array(count);
            renderer.readRenderTargetPixels(velocityTarget, 0, 0, textureSize, textureSize, raw);
            for (let i = 0; i < count; i++) this.velocities[i] = THREE.DataUtils.fromHalfFloat(raw[i]);
        } else {
            renderer.readRenderTargetPixels(velocityTarget, 0, 0, textureSize, textureSize, this.velocities);
        }
    }

    seedDensityHistory(particleCount) {
        for (let i = 0; i < particleCount; i++) {
            if (!isGasParticleRole(this.positions[i * 4 + 3])) continue;
            this.previousDensity[i] = this.getGasDensity(i);
            this.hasDensity[i] = 1;
        }
    }

    getGasDensity(index) {
        const density = this.useExternalGasDensity
            ? this.gasDensity[index]
            : this.velocities[index * 4 + 3];
        return Math.max(0, density);
    }

    updateDensityHistory(particleCount, controller, elapsedMyr) {
        const threshold = Math.max(1, controller.starFormationDensityThreshold);
        const candidates = [];

        for (let i = 0; i < particleCount; i++) {
            const offset = i * 4;
            if (!isGasParticleRole(this.positions[offset + 3])) {
                this.hasDensity[i] = 0;
                this.denseTimeMyr[i] = 0;
                continue;
            }

            const density = this.getGasDensity(i);
            if (this.hasDensity[i]) {
                if (density >= threshold && this.previousDensity[i] >= threshold * 0.75) {
                    this.denseTimeMyr[i] += elapsedMyr;
                } else if (density < threshold * 0.75) {
                    this.denseTimeMyr[i] = 0;
                } else {
                    this.denseTimeMyr[i] = Math.max(0, this.denseTimeMyr[i] - elapsedMyr * 0.5);
                }
            }
            this.previousDensity[i] = density;
            this.hasDensity[i] = 1;

            if (this.denseTimeMyr[i] >= controller.starFormationHoldMyr) {
                candidates.push(i);
            }
        }

        candidates.sort((a, b) => {
            const timeDelta = this.denseTimeMyr[b] - this.denseTimeMyr[a];
            if (timeDelta !== 0) return timeDelta;
            const densityDelta = this.previousDensity[b] - this.previousDensity[a];
            return densityDelta || a - b;
        });
        return candidates;
    }

    mergeGasParticles(particleCount, controller, simulatedMyr, computation) {
        const scanStart = performance.now();
        const scan = scanGasMergerPairs({
            particleCount,
            positions: this.positions,
            velocities: this.velocities,
            metadata: computation.particleMetadataData,
            state: computation.particleStateData,
            gasDensity: this.useExternalGasDensity ? this.gasDensity : null,
            denseTimeMyr: this.denseTimeMyr,
            gasPairPersistence: this.gasPairPersistence,
            controller,
            simulatedMyr,
            candidateLimit: MAX_GAS_MERGES_PER_SCAN * 8
        });
        this.gasPairPersistence = scan.pairTimers;
        const changes = this.applyGasMergerCandidates(
            scan.candidates,
            particleCount,
            simulatedMyr,
            controller,
            computation
        );
        this.lastGasMergeScanMs = performance.now() - scanStart;
        return changes;
    }

    mergeGasPair(first, second, promote, simulatedMyr, controller, computation) {
        const metadata = computation.particleMetadataData;
        const state = computation.particleStateData;
        const firstOffset = first * 4;
        const secondOffset = second * 4;
        const massA = metadata[firstOffset + 1];
        const massB = metadata[secondOffset + 1];
        const totalMass = massA + massB;
        const survivor = massA > massB || (massA === massB && first < second) ? first : second;
        const removed = survivor === first ? second : first;
        const survivorOffset = survivor * 4;
        const removedOffset = removed * 4;
        const dx = this.positions[firstOffset] - this.positions[secondOffset];
        const dy = this.positions[firstOffset + 1] - this.positions[secondOffset + 1];
        const dz = this.positions[firstOffset + 2] - this.positions[secondOffset + 2];
        const distance = Math.hypot(dx, dy, dz);
        const softening = Math.max(controller.softening ?? 0, 0);
        const pairBindingEnergy = -Math.max(controller.gravity ?? 0, 0) * massA * massB
            / Math.sqrt(distance * distance + softening * softening);
        const relativeVelocity = [
            this.velocities[firstOffset] - this.velocities[secondOffset],
            this.velocities[firstOffset + 1] - this.velocities[secondOffset + 1],
            this.velocities[firstOffset + 2] - this.velocities[secondOffset + 2]
        ];
        const relativeKineticEnergy = 0.5 * massA * massB / totalMass
            * vectorLength(relativeVelocity) ** 2;
        for (let axis = 0; axis < 3; axis++) {
            this.positions[survivorOffset + axis] = (
                massA * this.positions[firstOffset + axis]
                + massB * this.positions[secondOffset + axis]
            ) / totalMass;
            this.velocities[survivorOffset + axis] = (
                massA * this.velocities[firstOffset + axis]
                + massB * this.velocities[secondOffset + axis]
            ) / totalMass;
        }
        this.positions[survivorOffset + 3] = promote ? 2 : GAS_ROLE;
        this.velocities[survivorOffset + 3] = 0;
        metadata[survivorOffset] = metadata[firstOffset] === metadata[secondOffset]
            ? metadata[firstOffset]
            : 0;
        metadata[survivorOffset + 1] = totalMass;
        metadata[survivorOffset + 2] = promote ? simulatedMyr : metadata[survivorOffset + 2];
        metadata[survivorOffset + 3] = 1;
        state[survivorOffset] = promote
            ? PARTICLE_STATE_FLAG.VARIABLE_MASS
            : state[survivorOffset];
        state[survivorOffset + 1] = state[firstOffset + 1] + state[secondOffset + 1]
            + relativeKineticEnergy;
        state[survivorOffset + 2] = state[firstOffset + 2] + state[secondOffset + 2]
            + pairBindingEnergy;
        state[survivorOffset + 3] = state[firstOffset + 3] + state[secondOffset + 3] + 1;
        if (computation.causal && !promote) {
            const specificEnergy = Math.max(state[survivorOffset + 1] / totalMass, 0);
            this.positions[survivorOffset + 3] = 1
                + specificEnergy / computation.causalSimulation.gasEnergyScale;
        }
        this.positions[removedOffset + 3] = 0;
        this.velocities[removedOffset + 3] = 0;
        metadata[removedOffset] = 0;
        metadata[removedOffset + 1] = 0;
        metadata[removedOffset + 3] = 0;
        state.fill(0, removedOffset, removedOffset + 4);
        this.hasDensity[survivor] = 0;
        this.hasDensity[removed] = 0;
        this.denseTimeMyr[survivor] = 0;
        this.denseTimeMyr[removed] = 0;
        this.splitOnce[survivor] = 1;
        this.splitOnce[removed] = 1;
    }

    prioritizeOuterGasCondensations(candidates, particleCount, positions, controller) {
        const gasGlowScale = controller.gasDensityScale ?? 1;
        if (!Number.isFinite(gasGlowScale) || gasGlowScale <= 0) {
            throw new RangeError(`Gas glow threshold must be finite and positive: ${gasGlowScale}.`);
        }
        const galaxyCenters = [];
        for (let particle = 0; particle < particleCount; particle++) {
            const offset = particle * 4;
            const role = positions[offset + 3];
            if (role > 1.5 && role < 2.5
                && Number.isFinite(
                    positions[offset] + positions[offset + 1] + positions[offset + 2]
                )) {
                galaxyCenters.push([
                    positions[offset],
                    positions[offset + 1],
                    positions[offset + 2]
                ]);
            }
        }

        if (galaxyCenters.length === 0) {
            const center = [0, 0, 0];
            let gasCount = 0;
            for (let particle = 0; particle < particleCount; particle++) {
                const offset = particle * 4;
                if (!isGasParticleRole(positions[offset + 3])) continue;
                center[0] += positions[offset];
                center[1] += positions[offset + 1];
                center[2] += positions[offset + 2];
                gasCount++;
            }
            if (gasCount === 0) return [...candidates];
            for (let axis = 0; axis < 3; axis++) center[axis] /= gasCount;
            galaxyCenters.push(center);
        }

        const radiusSquaredByParticle = new Float64Array(particleCount);
        const glowMixByParticle = new Float64Array(particleCount);
        const inGlowTransition = new Uint8Array(particleCount);
        for (const particle of candidates) {
            const offset = particle * 4;
            let nearestCenterDistanceSquared = Infinity;
            for (const center of galaxyCenters) {
                const dx = positions[offset] - center[0];
                const dy = positions[offset + 1] - center[1];
                const dz = positions[offset + 2] - center[2];
                nearestCenterDistanceSquared = Math.min(
                    nearestCenterDistanceSquared,
                    dx * dx + dy * dy + dz * dz
                );
            }
            radiusSquaredByParticle[particle] = nearestCenterDistanceSquared;
            const density = Math.max(0, this.previousDensity[particle]);
            const glowMix = 1 - Math.exp(-density / gasGlowScale);
            glowMixByParticle[particle] = glowMix;
            inGlowTransition[particle] = glowMix >= ELEMENTAL_GLOW_TRANSITION_LOW
                && glowMix <= ELEMENTAL_GLOW_TRANSITION_HIGH
                ? 1
                : 0;
        }

        return [...candidates].sort((a, b) => {
            const transitionPreference = inGlowTransition[b] - inGlowTransition[a];
            if (transitionPreference !== 0) return transitionPreference;
            const colorDelta = Math.abs(glowMixByParticle[a] - ELEMENTAL_GLOW_TRANSITION_TARGET)
                - Math.abs(glowMixByParticle[b] - ELEMENTAL_GLOW_TRANSITION_TARGET);
            if (colorDelta !== 0) return colorDelta;
            const radiusDelta = radiusSquaredByParticle[b] - radiusSquaredByParticle[a];
            return radiusDelta
                || this.denseTimeMyr[b] - this.denseTimeMyr[a]
                || this.previousDensity[b] - this.previousDensity[a]
                || a - b;
        });
    }

    createEvents(candidates, particleCount, controller, simulatedMyr = 0, renderer = null, computation = null) {
        const positions = this.positions;
        const velocities = this.velocities;
        const elementalMode = controller.elementalStarSpawningEnabled === true;
        const eventLeaders = elementalMode
            ? this.prioritizeOuterGasCondensations(
                candidates, particleCount, positions, controller
            )
            : candidates;
        const stickyRadius = Math.max(controller.stickyRadius, 1e-4);
        const cellSize = stickyRadius * 2;
        const cells = new Map();

        for (let i = 0; i < particleCount; i++) {
            if (!isGasParticleRole(positions[i * 4 + 3])) continue;
            const x = positions[i * 4];
            const y = positions[i * 4 + 1];
            const z = positions[i * 4 + 2];
            if (!Number.isFinite(x + y + z)) continue;
            const key = cellKey(Math.floor(x / cellSize), Math.floor(y / cellSize), Math.floor(z / cellSize));
            let bucket = cells.get(key);
            if (!bucket) cells.set(key, bucket = []);
            bucket.push(i);
        }

        const claimed = new Uint8Array(particleCount);
        const changes = new Set();
        let events = 0;
        let activeParticleCount = particleCount;
        let attempts = 0;
        const maxAttempts = MAX_EVENTS_PER_SCAN * 12;
        const eventLimit = elementalMode ? 1 : MAX_EVENTS_PER_SCAN;

        for (const leader of eventLeaders) {
            if (events >= eventLimit || attempts++ >= maxAttempts) break;
            if (claimed[leader]) continue;

            const leaderPosition = getParticlePosition(positions, leader);
            const nearbySources = this.queryNearby(
                cells, positions, leaderPosition, stickyRadius, cellSize
            ).filter((index) => !claimed[index] && this.denseTimeMyr[index] >= controller.starFormationHoldMyr);
            nearbySources.sort((a, b) => {
                const densityDelta = this.previousDensity[b] - this.previousDensity[a];
                return densityDelta || a - b;
            });

            const sourceIds = nearbySources.slice(0, MAX_SOURCE_PARTICLES);
            if (sourceIds.length < MIN_SOURCE_PARTICLES) continue;

            if (elementalMode) {
                if (!renderer || !computation) {
                    throw new Error('Elemental star spawning requires particle renderer and computation state.');
                }
                const elementChanges = this.createElementEvent(
                    sourceIds,
                    activeParticleCount,
                    controller,
                    simulatedMyr,
                    renderer,
                    computation
                );
                if (!elementChanges) continue;
                for (const index of elementChanges.indices) {
                    changes.add(index);
                    if (index < claimed.length) claimed[index] = 1;
                }
                for (const index of sourceIds) {
                    if (index < claimed.length) claimed[index] = 1;
                    this.denseTimeMyr[index] = 0;
                    this.hasDensity[index] = 0;
                }
                activeParticleCount = computation.particleCount;
                this.eventSerial++;
                events++;
                continue;
            }

            const budget = planFormationBudget(sourceIds.length, controller.starFormationEfficiency);
            const starIds = sourceIds.slice(0, budget.starCount);
            const donorIds = sourceIds.slice(budget.starCount);
            const center = this.meanPosition(sourceIds);
            const recipientCandidates = this.queryNearby(
                cells, positions, center, stickyRadius * 3, cellSize
            ).filter((index) => !claimed[index]
                && !sourceIds.includes(index)
                && !this.splitOnce[index]
                && this.previousDensity[index] < Math.max(1, controller.starFormationDensityThreshold * 0.75));
            const recipients = this.chooseRecipients(
                recipientCandidates, positions, budget.returnedGasCount, stickyRadius, leader
            );
            if (recipients.length !== budget.returnedGasCount) continue;

            for (const index of sourceIds) claimed[index] = 1;
            for (const index of recipients) claimed[index] = 1;

            for (const star of starIds) {
                positions[star * 4 + 3] = NEWBORN_STAR_ROLE;
                velocities[star * 4 + 3] = 0.99;
                this.denseTimeMyr[star] = 0;
                this.hasDensity[star] = 0;
                if (this.fusionSources.size >= MAX_FUSION_SOURCES) {
                    const oldest = this.fusionSources.keys().next().value;
                    this.fusionSources.delete(oldest);
                }
                this.fusionSources.set(star, simulatedMyr);
                this.fusionSourcesDirty = true;
                changes.add(star);
            }

            for (let i = 0; i < donorIds.length; i++) {
                const donor = donorIds[i];
                const recipient = recipients[i];
                const recipientPosition = getParticlePosition(positions, recipient);
                const donorPosition = getParticlePosition(positions, donor);
                const recipientVelocity = getParticleVelocity(velocities, recipient);
                const donorVelocity = getParticleVelocity(velocities, donor);
                const axis = randomUnitVector(hash32(leader ^ donor ^ this.eventSerial));
                const separation = stickyRadius * 0.12;
                const driftSpeed = this.getDriftSpeed(controller, sourceIds.length, stickyRadius);
                const pair = splitGasPair(
                    recipientPosition, donorPosition,
                    recipientVelocity, donorVelocity,
                    axis, separation, driftSpeed
                );

                this.writeParticle(recipient, pair.recipientPosition, pair.recipientVelocity);
                this.writeParticle(donor, pair.donorPosition, pair.donorVelocity);
                this.splitOnce[recipient] = 1;
                this.splitOnce[donor] = 1;
                this.denseTimeMyr[recipient] = 0;
                this.denseTimeMyr[donor] = 0;
                this.hasDensity[recipient] = 0;
                this.hasDensity[donor] = 0;
                changes.add(recipient);
                changes.add(donor);
            }

            this.eventSerial++;
            events++;
        }

        this.eventCount += events;
        return changes;
    }

    createElementEvent(sourceIds, activeParticleCount, controller, simulatedMyr, renderer, computation) {
        const random = seededRandom(hash32(
            (controller.elementSpawnSeed ?? 0x51f15e) ^ this.eventSerial ^ sourceIds[0]
        ));
        const element = selectElementSpecies(random, MAX_DIRECT_GAS_ATOMIC_NUMBER);
        const heliumCount = 100 + Math.floor(random() * 21);
        const profile = getElementSpawnProfile(element.atomicNumber, heliumCount);
        const particleMetadata = computation.particleMetadataData;
        const particleState = computation.particleStateData;
        const preserveMassAndMomentum = Boolean(computation.causal);
        let sourceInternalEnergy = 0;
        let sourceKineticEnergy = 0;
        let sourceBindingEnergy = 0;
        let sourceMergeCount = 0;
        if (preserveMassAndMomentum) {
            if (typeof computation.causalSimulation?.recordRadiatedEnergy !== 'function') {
                throw new Error('Causal star formation requires an energy-accounting sink.');
            }
            for (const index of sourceIds) {
                const offset = index * 4;
                const mass = particleMetadata[offset + 1];
                const internalEnergy = particleState[offset + 1];
                const bindingEnergy = particleState[offset + 2];
                const mergeCount = particleState[offset + 3];
                const vx = this.velocities[offset];
                const vy = this.velocities[offset + 1];
                const vz = this.velocities[offset + 2];
                if (!Number.isFinite(mass) || mass <= 0
                    || ![internalEnergy, bindingEnergy, mergeCount, vx, vy, vz]
                        .every(Number.isFinite)) {
                    throw new RangeError('Causal gas state must be finite during star formation.');
                }
                sourceInternalEnergy += Math.max(internalEnergy, 0);
                sourceKineticEnergy += 0.5 * mass * (vx * vx + vy * vy + vz * vz);
                sourceBindingEnergy += bindingEnergy;
                sourceMergeCount += mergeCount;
            }
        }
        this.hasElementalParticles = true;
        this.lastElementSpawn = {
            atomicNumber: element.atomicNumber,
            heliumAnchorCount: heliumCount,
            particleCount: profile.count
        };
        const maximumSpeed = computation.causal
            ? computation.causalSimulation.lightSpeed * 0.999999
            : Infinity;
        const constellation = createElementCluster(
            profile,
            sourceIds,
            this.positions,
            this.velocities,
            particleMetadata,
            controller,
            random,
            maximumSpeed,
            preserveMassAndMomentum
        );
        const particleMass = preserveMassAndMomentum
            ? constellation.totalSourceMass / profile.count
            : element.relativeMass;
        let radiatedEnergy = 0;
        if (preserveMassAndMomentum) {
            let clusterKineticEnergy = 0;
            for (let particle = 0; particle < profile.count; particle++) {
                const offset = particle * 3;
                const vx = constellation.velocities[offset];
                const vy = constellation.velocities[offset + 1];
                const vz = constellation.velocities[offset + 2];
                clusterKineticEnergy += 0.5 * particleMass * (vx * vx + vy * vy + vz * vz);
            }
            const energyDifference = sourceInternalEnergy + sourceKineticEnergy - clusterKineticEnergy;
            const tolerance = Math.max(1, sourceInternalEnergy + sourceKineticEnergy) * 1e-10;
            if (energyDifference < -tolerance) {
                throw new Error('Causal star formation would create kinetic energy from the parent gas.');
            }
            radiatedEnergy = Math.max(0, energyDifference);
        }
        const reusedCount = Math.min(sourceIds.length, profile.count);
        const extraCount = profile.count - reusedCount;
        const sourceSet = new Set(sourceIds);
        const reusableSlots = [];
        for (let index = 0; index < activeParticleCount && reusableSlots.length < extraCount; index++) {
            if (particleMetadata[index * 4 + 3] < 0.5 && !sourceSet.has(index)) {
                reusableSlots.push(index);
            }
        }
        const appendedCount = extraCount - reusableSlots.length;
        const requestedCount = activeParticleCount + appendedCount;
        let spawnPositions = this.positions;
        let spawnVelocities = this.velocities;
        let spawnMetadata = particleMetadata;
        let spawnState = particleState;

        if (extraCount > 0) {
            const requiredLength = requestedCount * 4;
            if (requestedCount > computation.capacity) {
                spawnPositions = new Float32Array(requiredLength);
                spawnVelocities = new Float32Array(requiredLength);
                spawnMetadata = new Float32Array(requiredLength);
                spawnState = new Float32Array(requiredLength);
                spawnPositions.set(this.positions.subarray(0, activeParticleCount * 4));
                spawnVelocities.set(this.velocities.subarray(0, activeParticleCount * 4));
                spawnMetadata.set(particleMetadata.subarray(0, activeParticleCount * 4));
                spawnState.set(particleState.subarray(0, activeParticleCount * 4));
            }
        }

        for (let clusterIndex = 0; clusterIndex < profile.count; clusterIndex++) {
            const extraIndex = clusterIndex - reusedCount;
            const particleIndex = clusterIndex < reusedCount
                ? sourceIds[clusterIndex]
                : extraIndex < reusableSlots.length
                    ? reusableSlots[extraIndex]
                    : activeParticleCount + extraIndex - reusableSlots.length;
            const positionOffset = particleIndex * 4;
            const velocityOffset = particleIndex * 4;
            const clusterOffset = clusterIndex * 3;
            spawnPositions[positionOffset] = constellation.positions[clusterOffset];
            spawnPositions[positionOffset + 1] = constellation.positions[clusterOffset + 1];
            spawnPositions[positionOffset + 2] = constellation.positions[clusterOffset + 2];
            spawnPositions[positionOffset + 3] = NEWBORN_STAR_ROLE;
            spawnVelocities[velocityOffset] = constellation.velocities[clusterOffset];
            spawnVelocities[velocityOffset + 1] = constellation.velocities[clusterOffset + 1];
            spawnVelocities[velocityOffset + 2] = constellation.velocities[clusterOffset + 2];
            spawnVelocities[velocityOffset + 3] = 0.99;
            setParticleElementMetadata(
                spawnMetadata, particleIndex, element, simulatedMyr, particleMass
            );
            spawnState.fill(0, particleIndex * 4, particleIndex * 4 + 4);
            if (preserveMassAndMomentum) {
                spawnState[particleIndex * 4 + 2] = sourceBindingEnergy / profile.count;
                spawnState[particleIndex * 4 + 3] = sourceMergeCount / profile.count;
            }
        }

        if (requestedCount > activeParticleCount) {
            if (requestedCount > computation.capacity) {
                computation.growParticleStorage(
                    renderer,
                    requestedCount,
                    spawnPositions,
                    spawnVelocities,
                    spawnMetadata,
                    spawnState
                );
                this.ensureBuffers(computation.capacity);
                this.positions.set(spawnPositions.subarray(0, requestedCount * 4));
                this.velocities.set(spawnVelocities.subarray(0, requestedCount * 4));
            } else {
                computation.setParticleCount(requestedCount);
            }
        }
        if (preserveMassAndMomentum) {
            computation.causalSimulation.recordRadiatedEnergy(radiatedEnergy);
        }

        for (let clusterIndex = 0; clusterIndex < profile.count; clusterIndex++) {
            const extraIndex = clusterIndex - reusedCount;
            const particleIndex = clusterIndex < reusedCount
                ? sourceIds[clusterIndex]
                : extraIndex < reusableSlots.length
                    ? reusableSlots[extraIndex]
                    : activeParticleCount + extraIndex - reusableSlots.length;
            if (this.fusionSources.size < MAX_FUSION_SOURCES) {
                this.fusionSources.set(particleIndex, simulatedMyr);
                this.fusionSourcesDirty = true;
            }
        }
        return {
            indices: Array.from({ length: profile.count }, (_, index) => {
                const extraIndex = index - reusedCount;
                return index < reusedCount
                    ? sourceIds[index]
                    : extraIndex < reusableSlots.length
                        ? reusableSlots[extraIndex]
                        : activeParticleCount + extraIndex - reusableSlots.length;
            })
        };
    }

    createFusionEvents(particleCount, elapsedMyr, simulatedMyr, controller, renderer, computation) {
        const changes = new Set();
        if (controller.elementalFusionEnabled === false || !(elapsedMyr > 0)) return changes;
        const eventRate = controller.elementFusionRatePerMyr ?? 5e-5;
        const minimumAge = controller.elementFusionMinimumAgeMyr ?? 100;
        const fusionRadius = controller.elementFusionRadius
            ?? Math.max((controller.softening ?? 0) * 0.05, (controller.stickyRadius ?? 0) * 0.12, 1e-4);
        if (!Number.isFinite(eventRate) || eventRate < 0
            || !Number.isFinite(minimumAge) || minimumAge < 0
            || !Number.isFinite(fusionRadius) || fusionRadius <= 0) {
            throw new RangeError('Element-fusion rate, age, or interaction radius is invalid.');
        }
        if (eventRate === 0) return changes;

        const metadata = computation.particleMetadataData;
        const cellSize = 2 * fusionRadius;
        const cells = new Map();
        for (let index = 0; index < particleCount; index++) {
            const offset = index * 4;
            const atomicNumber = Math.round(metadata[offset]);
            if (metadata[offset + 3] < 0.5 || atomicNumber < 2
                || !Number.isFinite(metadata[offset + 2])
                || simulatedMyr - metadata[offset + 2] < minimumAge
                || isGasParticleRole(this.positions[offset + 3])
                || this.positions[offset + 3] >= 1.5) continue;
            const x = this.positions[offset];
            const y = this.positions[offset + 1];
            const z = this.positions[offset + 2];
            if (!Number.isFinite(x + y + z)) continue;
            const key = cellKey(Math.floor(x / cellSize), Math.floor(y / cellSize), Math.floor(z / cellSize));
            let bucket = cells.get(key);
            if (!bucket) cells.set(key, bucket = []);
            bucket.push(index);
        }

        const probability = -Math.expm1(-eventRate * elapsedMyr);
        const timeBucket = Math.floor(simulatedMyr / Math.max(elapsedMyr, 1e-4));
        const candidates = [];
        for (const bucket of cells.values()) {
            for (const first of bucket) {
                if (candidates.length >= MAX_ELEMENT_FUSIONS_PER_SCAN * 8) break;
                const center = getParticlePosition(this.positions, first);
                for (const second of this.queryNearby(cells, this.positions, center, fusionRadius, cellSize)) {
                    if (second <= first) continue;
                    const firstOffset = first * 4;
                    const secondOffset = second * 4;
                    const speciesA = Math.round(metadata[firstOffset]);
                    const speciesB = Math.round(metadata[secondOffset]);
                    const productAtomicNumber = Math.min(118, speciesA + speciesB);
                    if (productAtomicNumber <= MAX_DIRECT_GAS_ATOMIC_NUMBER) continue;

                    const displacement = [
                        this.positions[firstOffset] - this.positions[secondOffset],
                        this.positions[firstOffset + 1] - this.positions[secondOffset + 1],
                        this.positions[firstOffset + 2] - this.positions[secondOffset + 2]
                    ];
                    const distance = vectorLength(displacement);
                    const massA = metadata[firstOffset + 1];
                    const massB = metadata[secondOffset + 1];
                    if (!(massA > 0) || !(massB > 0)) continue;
                    const relativeVelocity = [
                        this.velocities[firstOffset] - this.velocities[secondOffset],
                        this.velocities[firstOffset + 1] - this.velocities[secondOffset + 1],
                        this.velocities[firstOffset + 2] - this.velocities[secondOffset + 2]
                    ];
                    const reducedMass = massA * massB / (massA + massB);
                    const softening = Math.max(controller.softening ?? 0, 0);
                    const effectiveDistance = Math.sqrt(
                        distance * distance + softening * softening + 0.0001
                    );
                    const relativeKineticEnergy = 0.5 * reducedMass
                        * vectorLength(relativeVelocity) ** 2;
                    const pairMultiplier = computation.causal
                        ? 1
                        : getElementPairMultiplier(
                            speciesA,
                            speciesB,
                            controller.elementalPairForceEnabled !== false
                        );
                    const bindingEnergy = Math.max(controller.gravity ?? 0, 0)
                        * massA * massB * pairMultiplier / effectiveDistance;
                    if (relativeKineticEnergy >= bindingEnergy) continue;

                    const seed = hash32(
                        (controller.elementSpawnSeed ?? 0x51f15e)
                        ^ this.fusionSerial
                        ^ Math.imul(first + 1, 0x9e3779b9)
                        ^ Math.imul(second + 1, 0x85ebca6b)
                        ^ timeBucket
                    );
                    const occurrence = seededRandom(seed);
                    if (occurrence() >= probability) continue;
                    candidates.push({ first, second, productAtomicNumber, seed, distance });
                }
            }
            if (candidates.length >= MAX_ELEMENT_FUSIONS_PER_SCAN * 8) break;
        }

        candidates.sort((a, b) => a.first - b.first || a.second - b.second);
        const claimed = new Uint8Array(particleCount);
        for (const candidate of candidates) {
            if (changes.size >= MAX_ELEMENT_FUSIONS_PER_SCAN * 5) break;
            if (claimed[candidate.first] || claimed[candidate.second]) continue;
            const eventChanges = this.createFusionProduct(
                candidate.first,
                candidate.second,
                candidate.productAtomicNumber,
                candidate.distance,
                simulatedMyr,
                controller,
                renderer,
                computation,
                seededRandom(hash32(candidate.seed ^ 0xa511e9b3))
            );
            if (eventChanges.length === 0) continue;
            for (const index of eventChanges) {
                changes.add(index);
                if (index < claimed.length) claimed[index] = 1;
            }
            claimed[candidate.first] = 1;
            claimed[candidate.second] = 1;
            this.fusionSerial++;
            this.fusionEventCount++;
        }
        return changes;
    }

    createFusionProduct(
        first,
        second,
        atomicNumber,
        distance,
        simulatedMyr,
        controller,
        renderer,
        computation,
        random
    ) {
        const metadata = computation.particleMetadataData;
        const state = computation.particleStateData;
        const firstOffset = first * 4;
        const secondOffset = second * 4;
        const massA = metadata[firstOffset + 1];
        const massB = metadata[secondOffset + 1];
        const totalMass = massA + massB;
        const reducedMass = massA * massB / totalMass;
        const relativeVelocity = [
            this.velocities[firstOffset] - this.velocities[secondOffset],
            this.velocities[firstOffset + 1] - this.velocities[secondOffset + 1],
            this.velocities[firstOffset + 2] - this.velocities[secondOffset + 2]
        ];
        const relativeSpeed = vectorLength(relativeVelocity);
        const softening = Math.max(controller.softening ?? 0, 0);
        const effectiveDistance = Math.sqrt(distance * distance + softening * softening + 0.0001);
        const relativeKineticEnergy = 0.5 * reducedMass * relativeSpeed ** 2;
        const parentPairMultiplier = computation.causal
            ? 1
            : getElementPairMultiplier(
                metadata[firstOffset],
                metadata[secondOffset],
                controller.elementalPairForceEnabled !== false
            );
        const pairBindingEnergy = -Math.max(controller.gravity ?? 0, 0)
            * massA * massB * parentPairMultiplier / effectiveDistance;
        if (relativeKineticEnergy >= -pairBindingEnergy) return [];
        const parentEscapeSpeed = Math.sqrt(
            2 * Math.max(controller.gravity ?? 0, 0) * (massA + massB)
                * parentPairMultiplier / effectiveDistance
        );

        const center = [0, 0, 0];
        const centerVelocity = [0, 0, 0];
        for (let axis = 0; axis < 3; axis++) {
            center[axis] = (
                massA * this.positions[firstOffset + axis]
                + massB * this.positions[secondOffset + axis]
            ) / totalMass;
            centerVelocity[axis] = (
                massA * this.velocities[firstOffset + axis]
                + massB * this.velocities[secondOffset + axis]
            ) / totalMass;
        }

        const element = getElementSpawnProfile(atomicNumber, 100);
        this.hasElementalParticles = true;
        const count = 3 + Math.floor(random() * 3);
        const particleMass = totalMass / count;
        const sourceIds = [first, second];
        const sourceSet = new Set(sourceIds);
        const reusableSlots = [];
        const activeParticleCount = computation.particleCount;
        for (let index = 0; index < activeParticleCount && reusableSlots.length < count - 2; index++) {
            if (metadata[index * 4 + 3] < 0.5 && !sourceSet.has(index)) reusableSlots.push(index);
        }
        const appendedCount = count - 2 - reusableSlots.length;
        const requestedCount = activeParticleCount + appendedCount;
        let spawnPositions = this.positions;
        let spawnVelocities = this.velocities;
        let spawnMetadata = metadata;
        let spawnState = state;
        if (requestedCount > computation.capacity) {
            const length = requestedCount * 4;
            spawnPositions = new Float32Array(length);
            spawnVelocities = new Float32Array(length);
            spawnMetadata = new Float32Array(length);
            spawnState = new Float32Array(length);
            spawnPositions.set(this.positions.subarray(0, activeParticleCount * 4));
            spawnVelocities.set(this.velocities.subarray(0, activeParticleCount * 4));
            spawnMetadata.set(metadata.subarray(0, activeParticleCount * 4));
            spawnState.set(state.subarray(0, activeParticleCount * 4));
        }

        const orientation = element.orientation;
        const reference = Math.abs(orientation[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
        const firstAxis = vectorCross(orientation, reference);
        const firstAxisLength = vectorLength(firstAxis) || 1;
        for (let axis = 0; axis < 3; axis++) firstAxis[axis] /= firstAxisLength;
        const secondAxis = vectorCross(orientation, firstAxis);
        const baseRadius = Math.max(
            (controller.stickyRadius ?? 0) * 0.12,
            (controller.softening ?? 0) * 0.05,
            1e-4
        );
        const clusterRadius = baseRadius * element.radiusFactor * 0.25;
        const positions = new Float64Array(count * 3);
        const velocityOffsets = new Float64Array(count * 3);
        for (let particle = 0; particle < count; particle++) {
            const offset = particle * 3;
            const radius = clusterRadius * Math.sqrt(random());
            const angle = random() * Math.PI * 2;
            const thickness = (random() - 0.5) * clusterRadius * 0.04;
            for (let axis = 0; axis < 3; axis++) {
                positions[offset + axis] = center[axis]
                    + firstAxis[axis] * radius * Math.cos(angle)
                    + secondAxis[axis] * radius * Math.sin(angle)
                    + orientation[axis] * thickness;
                velocityOffsets[offset + axis] = gaussianRandom(random);
            }
        }

        const meanOffset = [0, 0, 0];
        for (let particle = 0; particle < count; particle++) {
            for (let axis = 0; axis < 3; axis++) meanOffset[axis] += velocityOffsets[particle * 3 + axis] / count;
        }
        for (let particle = 0; particle < count; particle++) {
            const offset = particle * 3;
            for (let axis = 0; axis < 3; axis++) velocityOffsets[offset + axis] -= meanOffset[axis];
        }

        let maximumPairwiseOffsetSpeed = 0;
        let minimumDaughterPairEscapeSpeed = Infinity;
        const daughterPairMultiplier = computation.causal
            ? 1
            : getElementPairMultiplier(
                atomicNumber,
                atomicNumber,
                controller.elementalPairForceEnabled !== false
            );
        for (let firstParticle = 0; firstParticle < count; firstParticle++) {
            for (let secondParticle = firstParticle + 1; secondParticle < count; secondParticle++) {
                const firstVectorOffset = firstParticle * 3;
                const secondVectorOffset = secondParticle * 3;
                const firstPositionOffset = firstParticle * 3;
                const secondPositionOffset = secondParticle * 3;
                maximumPairwiseOffsetSpeed = Math.max(
                    maximumPairwiseOffsetSpeed,
                    vectorLength([
                        velocityOffsets[firstVectorOffset] - velocityOffsets[secondVectorOffset],
                        velocityOffsets[firstVectorOffset + 1] - velocityOffsets[secondVectorOffset + 1],
                        velocityOffsets[firstVectorOffset + 2] - velocityOffsets[secondVectorOffset + 2]
                    ])
                );
                const daughterSeparation = vectorLength([
                    positions[firstPositionOffset] - positions[secondPositionOffset],
                    positions[firstPositionOffset + 1] - positions[secondPositionOffset + 1],
                    positions[firstPositionOffset + 2] - positions[secondPositionOffset + 2]
                ]);
                const daughterEffectiveDistance = Math.sqrt(
                    daughterSeparation * daughterSeparation
                        + softening * softening + 0.0001
                );
                minimumDaughterPairEscapeSpeed = Math.min(
                    minimumDaughterPairEscapeSpeed,
                    Math.sqrt(
                        2 * Math.max(controller.gravity ?? 0, 0) * 2 * particleMass
                            * daughterPairMultiplier / daughterEffectiveDistance
                    )
                );
            }
        }

        let allowedJitterSpeed = Math.min(
            parentEscapeSpeed * 0.8,
            minimumDaughterPairEscapeSpeed * MAX_INITIAL_FUSION_PAIR_ESCAPE_FRACTION,
            clusterRadius * MAX_INITIAL_CLUSTER_STEP_DISPLACEMENT_FRACTION
                / PARTICLE_POSITION_STEP_SECONDS
        );
        const centerSpeed = vectorLength(centerVelocity);
        if (computation.causal) {
            const causalSpeedHeadroom = computation.causalSimulation.lightSpeed * 0.999 - centerSpeed;
            if (causalSpeedHeadroom < 0) {
                throw new RangeError('Fusion parent flow exceeds the causal particle speed limit.');
            }
            allowedJitterSpeed = Math.min(allowedJitterSpeed, causalSpeedHeadroom);
        }
        const jitterScale = maximumPairwiseOffsetSpeed > 0
            ? allowedJitterSpeed / maximumPairwiseOffsetSpeed
            : 0;
        let maximumOffsetSpeed = 0;
        let jitterKineticEnergy = 0;
        for (let particle = 0; particle < count; particle++) {
            const offset = particle * 3;
            for (let axis = 0; axis < 3; axis++) velocityOffsets[offset + axis] *= jitterScale;
            maximumOffsetSpeed = Math.max(maximumOffsetSpeed, vectorLength([
                velocityOffsets[offset],
                velocityOffsets[offset + 1],
                velocityOffsets[offset + 2]
            ]));
            jitterKineticEnergy += 0.5 * particleMass * vectorLength([
                velocityOffsets[offset],
                velocityOffsets[offset + 1],
                velocityOffsets[offset + 2]
            ]) ** 2;
        }

        const internalEnergy = (
            state[firstOffset + 1] + state[secondOffset + 1] + relativeKineticEnergy
        ) / count;
        const bindingEnergy = (
            state[firstOffset + 2] + state[secondOffset + 2]
            + pairBindingEnergy - jitterKineticEnergy
        ) / count;
        const mergeCount = (state[firstOffset + 3] + state[secondOffset + 3] + 1) / count;
        const indices = [];
        for (let particle = 0; particle < count; particle++) {
            const extraIndex = particle - 2;
            const particleIndex = particle < 2
                ? sourceIds[particle]
                : extraIndex < reusableSlots.length
                    ? reusableSlots[extraIndex]
                    : activeParticleCount + extraIndex - reusableSlots.length;
            const offset = particleIndex * 4;
            const vectorOffset = particle * 3;
            spawnPositions[offset] = positions[vectorOffset];
            spawnPositions[offset + 1] = positions[vectorOffset + 1];
            spawnPositions[offset + 2] = positions[vectorOffset + 2];
            spawnPositions[offset + 3] = NEWBORN_STAR_ROLE;
            for (let axis = 0; axis < 3; axis++) {
                spawnVelocities[offset + axis] = centerVelocity[axis] + velocityOffsets[vectorOffset + axis];
            }
            spawnVelocities[offset + 3] = 0.99;
            setParticleElementMetadata(spawnMetadata, particleIndex, element, simulatedMyr);
            spawnMetadata[offset + 1] = particleMass;
            spawnState[offset] = 0;
            spawnState[offset + 1] = internalEnergy;
            spawnState[offset + 2] = bindingEnergy;
            spawnState[offset + 3] = mergeCount;
            indices.push(particleIndex);
        }

        if (requestedCount > activeParticleCount) {
            if (requestedCount > computation.capacity) {
                computation.growParticleStorage(
                    renderer,
                    requestedCount,
                    spawnPositions,
                    spawnVelocities,
                    spawnMetadata,
                    spawnState
                );
                this.ensureBuffers(computation.capacity);
                this.positions.set(spawnPositions.subarray(0, requestedCount * 4));
                this.velocities.set(spawnVelocities.subarray(0, requestedCount * 4));
            } else {
                computation.setParticleCount(requestedCount);
            }
        }
        for (const index of indices) {
            if (this.fusionSources.size >= MAX_FUSION_SOURCES
                && !this.fusionSources.has(index)) {
                const oldest = this.fusionSources.keys().next().value;
                this.fusionSources.delete(oldest);
            }
            this.fusionSources.set(index, simulatedMyr);
            this.fusionSourcesDirty = true;
        }
        this.lastFusionEvent = {
            atomicNumber,
            particleCount: count,
            parentMass: totalMass,
            particleMass,
            clusterRadius,
            escapeSpeed: parentEscapeSpeed,
            localEscapeSpeed: minimumDaughterPairEscapeSpeed,
            maximumPairwiseInternalSpeed: maximumPairwiseOffsetSpeed * jitterScale,
            maximumInternalSpeed: maximumPairwiseOffsetSpeed * jitterScale,
            maximumIndividualOffsetSpeed: maximumOffsetSpeed,
            maximumInternalStepDisplacement: maximumPairwiseOffsetSpeed * jitterScale
                * PARTICLE_POSITION_STEP_SECONDS
        };
        return indices;
    }

    queryNearby(cells, positions, center, radius, cellSize) {
        const range = Math.ceil(radius / cellSize);
        const cx = Math.floor(center[0] / cellSize);
        const cy = Math.floor(center[1] / cellSize);
        const cz = Math.floor(center[2] / cellSize);
        const radiusSq = radius * radius;
        const found = [];

        for (let dz = -range; dz <= range; dz++) {
            for (let dy = -range; dy <= range; dy++) {
                for (let dx = -range; dx <= range; dx++) {
                    const bucket = cells.get(cellKey(cx + dx, cy + dy, cz + dz));
                    if (!bucket) continue;
                    for (const index of bucket) {
                        const position = getParticlePosition(positions, index);
                        const distanceSq = distanceSquared(position, center);
                        if (distanceSq <= radiusSq) found.push(index);
                    }
                }
            }
        }
        return found;
    }

    meanPosition(indices) {
        const center = [0, 0, 0];
        for (const index of indices) {
            const offset = index * 4;
            center[0] += this.positions[offset];
            center[1] += this.positions[offset + 1];
            center[2] += this.positions[offset + 2];
        }
        const inverseCount = 1 / indices.length;
        return center.map((value) => value * inverseCount);
    }

    chooseRecipients(candidates, positions, count, stickyRadius, leader) {
        candidates.sort((a, b) => {
            const hashDelta = hash32(a ^ leader ^ this.eventSerial) - hash32(b ^ leader ^ this.eventSerial);
            if (hashDelta !== 0) return hashDelta;
            return a - b;
        });

        const chosen = [];
        const minDistanceSq = stickyRadius * stickyRadius * 0.12 * 0.12;
        for (const index of candidates) {
            const position = getParticlePosition(positions, index);
            if (chosen.some((other) => distanceSquared(position, getParticlePosition(positions, other)) < minDistanceSq)) {
                continue;
            }
            chosen.push(index);
            if (chosen.length === count) break;
        }
        return chosen;
    }

    getDriftSpeed(controller, sourceCount, stickyRadius) {
        const accelerationScale = Math.max(controller.timeStep * 30, 0);
        const escapeSpeed = Math.sqrt(
            2 * Math.max(controller.gravity, 0) * sourceCount * accelerationScale / stickyRadius
        );
        return escapeSpeed * 0.04;
    }

    writeParticle(index, position, velocity) {
        const offset = index * 4;
        this.positions[offset] = position[0];
        this.positions[offset + 1] = position[1];
        this.positions[offset + 2] = position[2];
        this.positions[offset + 3] = GAS_ROLE;
        this.velocities[offset] = velocity[0];
        this.velocities[offset + 1] = velocity[1];
        this.velocities[offset + 2] = velocity[2];
        this.velocities[offset + 3] = 0;
    }

    uploadParticle(renderer, destination, index, source, type) {
        if (!this.uploadTexture || this.uploadHalfFloat !== (type === THREE.HalfFloatType)) {
            this.uploadTexture?.dispose();
            this.uploadHalfFloat = type === THREE.HalfFloatType;
            this.uploadData = this.uploadHalfFloat ? new Uint16Array(4) : new Float32Array(4);
            this.uploadTexture = new THREE.DataTexture(
                this.uploadData, 1, 1, THREE.RGBAFormat,
                this.uploadHalfFloat ? THREE.HalfFloatType : THREE.FloatType
            );
            this.uploadTexture.minFilter = THREE.NearestFilter;
            this.uploadTexture.magFilter = THREE.NearestFilter;
            this.uploadTexture.generateMipmaps = false;
            this.uploadTexture.needsUpdate = true;
        }

        const offset = index * 4;
        for (let channel = 0; channel < 4; channel++) {
            this.uploadData[channel] = this.uploadHalfFloat
                ? THREE.DataUtils.toHalfFloat(source[offset + channel])
                : source[offset + channel];
        }

        this.uploadPosition.set(index % Math.sqrt(source.length / 4), Math.floor(index / Math.sqrt(source.length / 4)));
        renderer.copyTextureToTexture(this.uploadPosition, this.uploadTexture, destination);
    }

    dispose() {
        this.uploadTexture?.dispose();
        this.fusionSourceTexture.dispose();
        this.positionReadback?.dispose();
        this.velocityReadback?.dispose();
        this.gasDensityReadback?.dispose();
        this.gasMergerWorker?.terminate();
        this.uploadTexture = null;
        this.positionReadback = null;
        this.velocityReadback = null;
        this.gasDensityReadback = null;
        this.pendingReadback = null;
        this.gasMergerWorker = null;
        this.pendingGasMergerScan = null;
        this.fusionSources.clear();
        this.gasPairPersistence.clear();
        this.positions = null;
        this.velocities = null;
        this.hasDensity = null;
        this.previousDensity = null;
        this.denseTimeMyr = null;
        this.splitOnce = null;
    }
}

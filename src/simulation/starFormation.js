import * as THREE from 'three';

const GAS_ROLE = 1;
const NEWBORN_STAR_ROLE = 0.49;
const MIN_SOURCE_PARTICLES = 3;
const MAX_SOURCE_PARTICLES = 5;
const MAX_EVENTS_PER_SCAN = 16;
const SCAN_STEPS_PER_100K = 30;
const MAX_FUSION_SOURCES = 64;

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
        this.positions = null;
        this.velocities = null;
        this.hasDensity = null;
        this.previousDensity = null;
        this.denseTimeMyr = null;
        this.splitOnce = null;
        this.uploadData = null;
        this.uploadTexture = null;
        this.uploadHalfFloat = false;
        this.uploadPosition = new THREE.Vector2();
        this.eventCount = 0;
        this.fusionSources = new Map();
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
        computation.velocityUniforms['uFusionSourceIds'].value = this.fusionSourceTexture;
        computation.velocityUniforms['uFusionSourceCount'].value = 0;
    }

    update(renderer, computation, controller, simulatedMyr) {
        this.pruneFusionSources(simulatedMyr, controller.fusionFeedbackDurationMyr ?? 30);
        this.syncFusionSources(computation.velocityUniforms);
        if (!controller.starFormationEnabled || !(controller.gasFraction > 0)) return;

        const particleCount = computation.textureSize * computation.textureSize;
        const scanEvery = Math.max(15, Math.ceil(particleCount / 100000) * SCAN_STEPS_PER_100K);
        this.stepsSinceScan++;
        if (this.stepsSinceScan < scanEvery) return;
        this.stepsSinceScan = 0;

        this.ensureBuffers(particleCount);
        const { gpuCompute, positionVariable, velocityVariable, textureSize } = computation;
        const positionTarget = gpuCompute.getCurrentRenderTarget(positionVariable);
        const velocityTarget = gpuCompute.getCurrentRenderTarget(velocityVariable);
        const positionType = positionTarget.texture.type;
        const velocityType = velocityTarget.texture.type;
        this.readState(renderer, positionTarget, velocityTarget, textureSize, positionType, velocityType);

        if (this.lastScanMyr === null) {
            this.seedDensityHistory(particleCount);
            this.lastScanMyr = simulatedMyr;
            return;
        }

        const elapsedMyr = Math.max(0, simulatedMyr - this.lastScanMyr);
        this.lastScanMyr = simulatedMyr;
        const candidates = this.updateDensityHistory(particleCount, controller, elapsedMyr);
        if (candidates.length === 0) return;

        const changes = this.createEvents(candidates, particleCount, controller, simulatedMyr);
        if (changes.size === 0) return;

        for (const index of changes) {
            this.uploadParticle(renderer, positionTarget.texture, index, this.positions, positionType);
            this.uploadParticle(renderer, velocityTarget.texture, index, this.velocities, velocityType);
        }
        this.syncFusionSources(computation.velocityUniforms);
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
        this.positions = new Float32Array(particleCount * 4);
        this.velocities = new Float32Array(particleCount * 4);
        this.hasDensity = new Uint8Array(particleCount);
        this.previousDensity = new Float32Array(particleCount);
        this.denseTimeMyr = new Float32Array(particleCount);
        this.splitOnce = new Uint8Array(particleCount);
        this.lastScanMyr = null;
        this.stepsSinceScan = 0;
    }

    readState(renderer, positionTarget, velocityTarget, textureSize, positionType, velocityType) {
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
            if (this.positions[i * 4 + 3] !== GAS_ROLE) continue;
            this.previousDensity[i] = Math.max(0, this.velocities[i * 4 + 3]);
            this.hasDensity[i] = 1;
        }
    }

    updateDensityHistory(particleCount, controller, elapsedMyr) {
        const threshold = Math.max(1, controller.starFormationDensityThreshold);
        const candidates = [];

        for (let i = 0; i < particleCount; i++) {
            const offset = i * 4;
            if (this.positions[offset + 3] !== GAS_ROLE) {
                this.hasDensity[i] = 0;
                this.denseTimeMyr[i] = 0;
                continue;
            }

            const density = Math.max(0, this.velocities[offset + 3]);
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

    createEvents(candidates, particleCount, controller, simulatedMyr = 0) {
        const positions = this.positions;
        const velocities = this.velocities;
        const stickyRadius = Math.max(controller.stickyRadius, 1e-4);
        const cellSize = stickyRadius * 2;
        const cells = new Map();

        for (let i = 0; i < particleCount; i++) {
            if (positions[i * 4 + 3] !== GAS_ROLE) continue;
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
        let attempts = 0;
        const maxAttempts = MAX_EVENTS_PER_SCAN * 12;

        for (const leader of candidates) {
            if (events >= MAX_EVENTS_PER_SCAN || attempts++ >= maxAttempts) break;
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
        this.uploadTexture = null;
        this.fusionSources.clear();
        this.positions = null;
        this.velocities = null;
        this.hasDensity = null;
        this.previousDensity = null;
        this.denseTimeMyr = null;
        this.splitOnce = null;
    }
}

function cellKey(x, y, z) {
    return `${x},${y},${z}`;
}

function particlePairKey(first, second) {
    const sum = first + second;
    return sum * (sum + 1) / 2 + second;
}

function gasDensityAt(index, velocities, density) {
    return Math.max(0, density ? density[index] : velocities[index * 4 + 3]);
}

function effectiveSoundSpeed(controller, density, internalEnergy, mass) {
    if (Number.isFinite(controller.gasSoundSpeed) && controller.gasSoundSpeed >= 0) {
        return controller.gasSoundSpeed;
    }
    if (internalEnergy > 0 && mass > 0) {
        return Math.sqrt((5 / 3) * (2 / 3) * (internalEnergy / mass));
    }
    const pressure = Math.max(0, controller.gasPressure ?? 0);
    return Math.sqrt((5 / 3) * pressure / Math.max(density, 1));
}

export function sphSphereIntersectionOverUnion(radiusA, radiusB, distance) {
    if (!Number.isFinite(radiusA) || !Number.isFinite(radiusB) || !Number.isFinite(distance)
        || radiusA <= 0 || radiusB <= 0 || distance < 0) {
        throw new RangeError('SPH sphere radii must be positive and separation non-negative.');
    }

    const volumeA = 4 * Math.PI * radiusA ** 3 / 3;
    const volumeB = 4 * Math.PI * radiusB ** 3 / 3;
    if (distance >= radiusA + radiusB) return 0;
    if (distance <= Math.abs(radiusA - radiusB)) {
        return Math.min(volumeA, volumeB) / Math.max(volumeA, volumeB);
    }
    if (radiusA === radiusB) {
        const intersection = Math.PI * (2 * radiusA - distance) ** 2
            * (distance ** 2 + 4 * distance * radiusA)
            / (12 * distance);
        return intersection / (2 * volumeA - intersection);
    }

    const intersection = Math.PI * (radiusA + radiusB - distance) ** 2
        * (distance ** 2 + 2 * distance * (radiusA + radiusB)
            - 3 * (radiusA - radiusB) ** 2)
        / (12 * distance);
    return intersection / (volumeA + volumeB - intersection);
}

function sphereOverlapDistanceForThreshold(radius, threshold) {
    let minimum = 0;
    let maximum = 2 * radius;
    for (let iteration = 0; iteration < 24; iteration++) {
        const distance = 0.5 * (minimum + maximum);
        if (sphSphereIntersectionOverUnion(radius, radius, distance) >= threshold) {
            minimum = distance;
        } else {
            maximum = distance;
        }
    }
    return minimum;
}

export function scanGasMergerPairs({
    particleCount,
    positions,
    velocities,
    metadata,
    state,
    gasDensity = null,
    denseTimeMyr,
    gasPairPersistence,
    controller,
    simulatedMyr,
    candidateLimit = Infinity
}) {
    if (!Number.isInteger(particleCount) || particleCount < 0
        || positions.length < particleCount * 4
        || velocities.length < particleCount * 4
        || metadata.length < particleCount * 4
        || state.length < particleCount * 4
        || denseTimeMyr.length < particleCount
        || (gasDensity && gasDensity.length < particleCount)) {
        throw new RangeError('Gas-merger scan buffers do not match the active particle count.');
    }

    const smoothingLength = controller.gasMergeSmoothingLength;
    const enterThreshold = controller.gasMergeIoUThreshold ?? 0.5;
    const hysteresis = controller.gasMergeHysteresisFraction ?? 0.2;
    const persistenceMyr = controller.gasMergePersistenceMyr ?? 250;
    if (!Number.isFinite(smoothingLength) || smoothingLength <= 0
        || !Number.isFinite(enterThreshold) || enterThreshold <= 0 || enterThreshold > 1
        || !Number.isFinite(hysteresis) || hysteresis < 0 || hysteresis >= 1
        || !Number.isFinite(persistenceMyr) || persistenceMyr < 0
        || !Number.isFinite(simulatedMyr)
        || !(candidateLimit > 0)) {
        throw new RangeError('Gas merger overlap and persistence settings are invalid.');
    }

    const enterDistance = sphereOverlapDistanceForThreshold(smoothingLength, enterThreshold);
    const hysteresisDistance = sphereOverlapDistanceForThreshold(
        smoothingLength, enterThreshold * (1 - hysteresis)
    );
    const cellSize = hysteresisDistance;
    const enterDistanceSquared = enterDistance * enterDistance;
    const hysteresisDistanceSquared = hysteresisDistance * hysteresisDistance;
    const smbhDensityThreshold = Math.max(
        1, controller.starFormationDensityThreshold ?? 1
    ) * (controller.smbhFormationDensityMultiplier ?? 2);
    const smbhHoldMyr = controller.smbhFormationHoldMyr ?? 30;
    const gasParticles = [];
    const cellCoordinates = new Float64Array(particleCount * 3);
    const minimumCell = [Infinity, Infinity, Infinity];
    const maximumCell = [-Infinity, -Infinity, -Infinity];
    for (let index = 0; index < particleCount; index++) {
        const offset = index * 4;
        if (positions[offset + 3] <= 0.5 || positions[offset + 3] >= 1.5
            || metadata[offset + 3] < 0.5) continue;
        const x = positions[offset];
        const y = positions[offset + 1];
        const z = positions[offset + 2];
        if (!Number.isFinite(x + y + z)) continue;
        const cellOffset = index * 3;
        const cellX = Math.floor(x / cellSize);
        const cellY = Math.floor(y / cellSize);
        const cellZ = Math.floor(z / cellSize);
        cellCoordinates[cellOffset] = cellX;
        cellCoordinates[cellOffset + 1] = cellY;
        cellCoordinates[cellOffset + 2] = cellZ;
        gasParticles.push(index);
        minimumCell[0] = Math.min(minimumCell[0], cellX);
        minimumCell[1] = Math.min(minimumCell[1], cellY);
        minimumCell[2] = Math.min(minimumCell[2], cellZ);
        maximumCell[0] = Math.max(maximumCell[0], cellX);
        maximumCell[1] = Math.max(maximumCell[1], cellY);
        maximumCell[2] = Math.max(maximumCell[2], cellZ);
    }

    const cellCounts = maximumCell.map((maximum, axis) => maximum - minimumCell[axis] + 1);
    const numericCellKeys = cellCounts.reduce((product, count) => product * count, 1)
        <= Number.MAX_SAFE_INTEGER;
    const getCellKey = numericCellKeys
        ? (x, y, z) => (x - minimumCell[0]) + cellCounts[0]
            * ((y - minimumCell[1]) + cellCounts[1] * (z - minimumCell[2]))
        : cellKey;
    const neighborOffsets = [];
    for (let z = -1; z <= 1; z++) {
        for (let y = -1; y <= 1; y++) {
            for (let x = -1; x <= 1; x++) {
                neighborOffsets.push({
                    x,
                    y,
                    z,
                    keyOffset: x + cellCounts[0] * (y + cellCounts[1] * z)
                });
            }
        }
    }
    const cells = new Map();
    for (const index of gasParticles) {
        const cellOffset = index * 3;
        const key = getCellKey(
            cellCoordinates[cellOffset],
            cellCoordinates[cellOffset + 1],
            cellCoordinates[cellOffset + 2]
        );
        let bucket = cells.get(key);
        if (!bucket) cells.set(key, bucket = []);
        bucket.push(index);
    }

    const gasDensityValues = new Float32Array(particleCount);
    const gasSoundSpeedSquared = new Float64Array(particleCount);
    for (const index of gasParticles) {
        const offset = index * 4;
        const density = gasDensityAt(index, velocities, gasDensity);
        const mass = Math.max(metadata[offset + 1], 0);
        const soundSpeed = effectiveSoundSpeed(
            controller, density, state[offset + 1], mass
        );
        gasDensityValues[index] = density;
        gasSoundSpeedSquared[index] = soundSpeed * soundSpeed;
    }

    const pairTimers = new Map(gasPairPersistence);
    const observedPairs = new Set();
    const candidates = [];
    for (const first of gasParticles) {
        if (candidates.length >= candidateLimit) break;
        const firstOffset = first * 4;
        const cellOffset = first * 3;
        const cellX = cellCoordinates[cellOffset];
        const cellY = cellCoordinates[cellOffset + 1];
        const cellZ = cellCoordinates[cellOffset + 2];
        const firstCellKey = getCellKey(cellX, cellY, cellZ);
        for (const neighborOffset of neighborOffsets) {
            const neighborX = cellX + neighborOffset.x;
            const neighborY = cellY + neighborOffset.y;
            const neighborZ = cellZ + neighborOffset.z;
            if (neighborX < minimumCell[0] || neighborX > maximumCell[0]
                || neighborY < minimumCell[1] || neighborY > maximumCell[1]
                || neighborZ < minimumCell[2] || neighborZ > maximumCell[2]) continue;
            const neighborKey = numericCellKeys
                ? firstCellKey + neighborOffset.keyOffset
                : getCellKey(neighborX, neighborY, neighborZ);
            const nearby = cells.get(neighborKey);
            if (!nearby) continue;
            for (const second of nearby) {
                if (second <= first) continue;
                const secondOffset = second * 4;
                const dx = positions[firstOffset] - positions[secondOffset];
                const dy = positions[firstOffset + 1] - positions[secondOffset + 1];
                const dz = positions[firstOffset + 2] - positions[secondOffset + 2];
                const pairDistanceSquared = dx * dx + dy * dy + dz * dz;
                if (pairDistanceSquared > hysteresisDistanceSquared) continue;
                const pairId = particlePairKey(first, second);
                const previous = pairTimers.get(pairId);
                if (!previous && pairDistanceSquared > enterDistanceSquared) continue;
                const distance = Math.sqrt(pairDistanceSquared);
                const overlap = sphSphereIntersectionOverUnion(
                    smoothingLength, smoothingLength, distance
                );
                const minimumOverlap = previous
                    ? enterThreshold * (1 - hysteresis)
                    : enterThreshold;
                if (overlap < minimumOverlap) continue;

                const massA = Math.max(metadata[firstOffset + 1], 0);
                const massB = Math.max(metadata[secondOffset + 1], 0);
                const totalMass = massA + massB;
                if (!(massA > 0) || !(massB > 0) || !(totalMass > 0)) {
                    pairTimers.delete(pairId);
                    continue;
                }
                const relativeX = velocities[firstOffset] - velocities[secondOffset];
                const relativeY = velocities[firstOffset + 1] - velocities[secondOffset + 1];
                const relativeZ = velocities[firstOffset + 2] - velocities[secondOffset + 2];
                const relativeSpeedSquared = relativeX * relativeX
                    + relativeY * relativeY
                    + relativeZ * relativeZ;
                if (relativeSpeedSquared
                    > gasSoundSpeedSquared[first] + gasSoundSpeedSquared[second]) {
                    pairTimers.delete(pairId);
                    continue;
                }
                const reducedMass = massA * massB / totalMass;
                const relativeKineticEnergy = 0.5 * reducedMass * relativeSpeedSquared;
                const softening = Math.max(controller.softening ?? 0, 0);
                const bindingEnergy = Math.max(controller.gravity ?? 0, 0) * massA * massB
                    / Math.sqrt(distance * distance + softening * softening);
                if (relativeKineticEnergy >= bindingEnergy) {
                    pairTimers.delete(pairId);
                    continue;
                }

                observedPairs.add(pairId);
                const densityA = gasDensityValues[first];
                const densityB = gasDensityValues[second];
                const denseAndPersistent = densityA >= smbhDensityThreshold
                    && densityB >= smbhDensityThreshold
                    && denseTimeMyr[first] >= smbhHoldMyr
                    && denseTimeMyr[second] >= smbhHoldMyr;
                if (denseAndPersistent) {
                    candidates.push({ first, second, promote: true, overlap });
                } else {
                    const timer = previous ?? { startMyr: simulatedMyr, first, second };
                    pairTimers.set(pairId, timer);
                    if (simulatedMyr - timer.startMyr >= persistenceMyr) {
                        candidates.push({ first, second, promote: false, overlap });
                    }
                }
            }
        }
    }

    for (const pairId of pairTimers.keys()) {
        if (!observedPairs.has(pairId)) pairTimers.delete(pairId);
    }
    candidates.sort((a, b) => Number(b.promote) - Number(a.promote)
        || b.overlap - a.overlap
        || a.first - b.first
        || a.second - b.second);
    return { pairTimers, candidates };
}

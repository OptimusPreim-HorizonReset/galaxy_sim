const COMPONENTS_PER_TENSOR = 6;

function assertFiniteVector(vector, label) {
    if (!vector || vector.length !== 3 || !Array.from(vector).every(Number.isFinite)) {
        throw new RangeError(`${label} must contain three finite coordinates.`);
    }
}

/**
 * Analytic time-symmetric Schwarzschild initial data in isotropic coordinates.
 * The grid is a local exterior patch; the puncture itself is not sampled.
 */
export function createSchwarzschildIsotropicInitialData({
    gridSize,
    cellSpacing,
    mass,
    patchCenter = [3, 0, 0],
    blackHoleCenter = [0, 0, 0]
}) {
    if (!Number.isInteger(gridSize) || gridSize < 5 || gridSize > 32) {
        throw new RangeError('Schwarzschild initial-data grid size must be an integer from 5 to 32.');
    }
    if (!Number.isFinite(cellSpacing) || cellSpacing <= 0
        || !Number.isFinite(mass) || mass <= 0) {
        throw new RangeError('Schwarzschild grid spacing and mass must be finite and positive.');
    }
    assertFiniteVector(patchCenter, 'Patch center');
    assertFiniteVector(blackHoleCenter, 'Black-hole center');

    const cellCount = gridSize ** 3;
    const metric = new Float64Array(cellCount * COMPONENTS_PER_TENSOR);
    const extrinsicCurvature = new Float64Array(cellCount * COMPONENTS_PER_TENSOR);
    const lapse = new Float64Array(cellCount);
    const coordinates = new Float64Array(cellCount * 3);

    for (let z = 0; z < gridSize; z++) {
        for (let y = 0; y < gridSize; y++) {
            for (let x = 0; x < gridSize; x++) {
                const cell = x + gridSize * (y + gridSize * z);
                const position = [
                    patchCenter[0] + (x - (gridSize - 1) / 2) * cellSpacing,
                    patchCenter[1] + (y - (gridSize - 1) / 2) * cellSpacing,
                    patchCenter[2] + (z - (gridSize - 1) / 2) * cellSpacing
                ];
                const radius = Math.hypot(
                    position[0] - blackHoleCenter[0],
                    position[1] - blackHoleCenter[1],
                    position[2] - blackHoleCenter[2]
                );
                if (!(radius > mass * 0.5)) {
                    throw new RangeError(
                        `Schwarzschild exterior patch must remain outside the isotropic horizon; found r=${radius}.`
                    );
                }

                const psi = 1 + mass / (2 * radius);
                const conformalFactor = psi ** 4;
                const tensorOffset = cell * COMPONENTS_PER_TENSOR;
                metric[tensorOffset] = conformalFactor;
                metric[tensorOffset + 3] = conformalFactor;
                metric[tensorOffset + 5] = conformalFactor;
                lapse[cell] = (1 - mass / (2 * radius)) / psi;
                coordinates.set(position, cell * 3);
            }
        }
    }

    return {
        gridSize,
        cellSpacing,
        mass,
        metric,
        extrinsicCurvature,
        lapse,
        coordinates
    };
}

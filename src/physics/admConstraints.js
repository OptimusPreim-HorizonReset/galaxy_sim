export const ADM_SYMMETRIC_COMPONENTS = Object.freeze([
    Object.freeze([0, 0]),
    Object.freeze([0, 1]),
    Object.freeze([0, 2]),
    Object.freeze([1, 1]),
    Object.freeze([1, 2]),
    Object.freeze([2, 2])
]);
const COMPONENT_INDEX = [
    [0, 1, 2],
    [1, 3, 4],
    [2, 4, 5]
];
const STRIDES = (size) => [1, size, size * size];
const MAX_GRID_SIZE = 32;

export function getAdmTensorValue(data, cell, row, column) {
    return data[cell * 6 + COMPONENT_INDEX[row][column]];
}

const tensorValue = getAdmTensorValue;

function inverseMetricAt(metric, cell) {
    const xx = tensorValue(metric, cell, 0, 0);
    const xy = tensorValue(metric, cell, 0, 1);
    const xz = tensorValue(metric, cell, 0, 2);
    const yy = tensorValue(metric, cell, 1, 1);
    const yz = tensorValue(metric, cell, 1, 2);
    const zz = tensorValue(metric, cell, 2, 2);
    const minor2 = xx * yy - xy * xy;
    const determinant = xx * (yy * zz - yz * yz)
        - xy * (xy * zz - xz * yz)
        + xz * (xy * yz - xz * yy);
    if (!(xx > 0) || !(minor2 > 0) || !(determinant > 0)
        || !Number.isFinite(determinant)) {
        throw new RangeError(`Spatial metric must be positive definite at cell ${cell}.`);
    }

    return [
        (yy * zz - yz * yz) / determinant,
        (xz * yz - xy * zz) / determinant,
        (xy * yz - xz * yy) / determinant,
        (xz * yz - xy * zz) / determinant,
        (xx * zz - xz * xz) / determinant,
        (xy * xz - xx * yz) / determinant,
        (xy * yz - xz * yy) / determinant,
        (xy * xz - xx * yz) / determinant,
        (xx * yy - xy * xy) / determinant
    ];
}

function gammaValue(christoffel, cell, upper, first, second) {
    return christoffel[cell * 27 + upper * 9 + first * 3 + second];
}

function metricDerivative(metric, cell, direction, row, column, strides, spacing) {
    const offset = strides[direction];
    return (
        tensorValue(metric, cell + offset, row, column)
        - tensorValue(metric, cell - offset, row, column)
    ) / (2 * spacing);
}

function gammaDerivative(
    christoffel,
    cell,
    direction,
    upper,
    first,
    second,
    strides,
    spacing
) {
    const offset = strides[direction];
    return (
        gammaValue(christoffel, cell + offset, upper, first, second)
        - gammaValue(christoffel, cell - offset, upper, first, second)
    ) / (2 * spacing);
}

function assertFinite(values, label) {
    for (let index = 0; index < values.length; index++) {
        if (!Number.isFinite(values[index])) {
            throw new RangeError(`${label} must contain only finite values; found ${values[index]} at ${index}.`);
        }
    }
}

/**
 * Evaluate 3+1 ADM constraints on a uniform Cartesian grid with centered
 * finite differences. Tensor records use [xx, xy, xz, yy, yz, zz] ordering;
 * source densities use geometrized G=c=1 units.
 */
export function evaluateAdmConstraints({
    gridSize,
    cellSpacing,
    metric,
    extrinsicCurvature,
    energyDensity = null,
    momentumDensity = null
}) {
    if (!Number.isInteger(gridSize) || gridSize < 5 || gridSize > MAX_GRID_SIZE) {
        throw new RangeError(`ADM constraint grid size must be an integer from 5 to ${MAX_GRID_SIZE}.`);
    }
    if (!Number.isFinite(cellSpacing) || cellSpacing <= 0) {
        throw new RangeError(`ADM constraint grid spacing must be finite and positive: ${cellSpacing}.`);
    }
    const cellCount = gridSize ** 3;
    const valueCount = cellCount * ADM_SYMMETRIC_COMPONENTS.length;
    if (!metric || metric.length !== valueCount
        || !extrinsicCurvature || extrinsicCurvature.length !== valueCount) {
        throw new RangeError('ADM metric and extrinsic-curvature arrays must match the six-component grid layout.');
    }
    if (energyDensity !== null && energyDensity.length !== cellCount) {
        throw new RangeError('ADM energy density must contain one value per grid cell.');
    }
    if (momentumDensity !== null && momentumDensity.length !== cellCount * 3) {
        throw new RangeError('ADM momentum density must contain three values per grid cell.');
    }
    assertFinite(metric, 'ADM spatial metric');
    assertFinite(extrinsicCurvature, 'ADM extrinsic curvature');
    const sourceEnergy = energyDensity === null
        ? new Float64Array(cellCount)
        : Float64Array.from(energyDensity);
    const sourceMomentum = momentumDensity === null
        ? new Float64Array(cellCount * 3)
        : Float64Array.from(momentumDensity);
    assertFinite(sourceEnergy, 'ADM energy density');
    assertFinite(sourceMomentum, 'ADM momentum density');
    for (let cell = 0; cell < cellCount; cell++) {
        if (sourceEnergy[cell] < 0) {
            throw new RangeError(`ADM energy density must be non-negative at cell ${cell}.`);
        }
    }

    const strides = STRIDES(gridSize);
    const inverseMetrics = new Float64Array(cellCount * 9);
    const extrinsicUpper = new Float64Array(cellCount * 9);
    const traceExtrinsic = new Float64Array(cellCount);
    const traceFreeUpper = new Float64Array(cellCount * 9);
    const christoffel = new Float64Array(cellCount * 27);

    for (let cell = 0; cell < cellCount; cell++) {
        inverseMetrics.set(inverseMetricAt(metric, cell), cell * 9);
    }

    for (let z = 1; z < gridSize - 1; z++) {
        for (let y = 1; y < gridSize - 1; y++) {
            for (let x = 1; x < gridSize - 1; x++) {
                const cell = x + gridSize * (y + gridSize * z);
                const inverseOffset = cell * 9;
                const gammaOffset = cell * 27;
                for (let upper = 0; upper < 3; upper++) {
                    for (let first = 0; first < 3; first++) {
                        for (let second = 0; second < 3; second++) {
                            let value = 0;
                            for (let lower = 0; lower < 3; lower++) {
                                value += 0.5 * inverseMetrics[inverseOffset + upper * 3 + lower] * (
                                    metricDerivative(
                                        metric, cell, first, second, lower, strides, cellSpacing
                                    )
                                    + metricDerivative(
                                        metric, cell, second, first, lower, strides, cellSpacing
                                    )
                                    - metricDerivative(
                                        metric, cell, lower, first, second, strides, cellSpacing
                                    )
                                );
                            }
                            christoffel[gammaOffset + upper * 9 + first * 3 + second] = value;
                        }
                    }
                }
            }
        }
    }

    for (let cell = 0; cell < cellCount; cell++) {
        const inverseOffset = cell * 9;
        let trace = 0;
        for (let first = 0; first < 3; first++) {
            for (let second = 0; second < 3; second++) {
                trace += inverseMetrics[inverseOffset + first * 3 + second]
                    * tensorValue(extrinsicCurvature, cell, first, second);
            }
        }
        traceExtrinsic[cell] = trace;

        const upperOffset = cell * 9;
        for (let first = 0; first < 3; first++) {
            for (let second = 0; second < 3; second++) {
                let raised = 0;
                for (let a = 0; a < 3; a++) {
                    for (let b = 0; b < 3; b++) {
                        raised += inverseMetrics[inverseOffset + first * 3 + a]
                            * inverseMetrics[inverseOffset + second * 3 + b]
                            * tensorValue(extrinsicCurvature, cell, a, b);
                    }
                }
                extrinsicUpper[upperOffset + first * 3 + second] = raised;
                traceFreeUpper[upperOffset + first * 3 + second] = raised
                    - inverseMetrics[inverseOffset + first * 3 + second] * trace;
            }
        }
    }

    const hamiltonian = new Float64Array(cellCount);
    const momentum = new Float64Array(cellCount * 3);
    const validMask = new Uint8Array(cellCount);
    const spatialRicciTensor = new Float64Array(valueCount);
    const spatialRicciScalar = new Float64Array(cellCount);
    hamiltonian.fill(Number.NaN);
    momentum.fill(Number.NaN);
    spatialRicciTensor.fill(Number.NaN);
    spatialRicciScalar.fill(Number.NaN);
    let validCellCount = 0;
    let maximumHamiltonianAbs = 0;
    let maximumMomentumNorm = 0;

    for (let z = 2; z < gridSize - 2; z++) {
        for (let y = 2; y < gridSize - 2; y++) {
            for (let x = 2; x < gridSize - 2; x++) {
                const cell = x + gridSize * (y + gridSize * z);
                const inverseOffset = cell * 9;
                const upperOffset = cell * 9;
                const ricci = new Float64Array(9);
                for (let first = 0; first < 3; first++) {
                    for (let second = 0; second < 3; second++) {
                        let component = 0;
                        for (let k = 0; k < 3; k++) {
                            component += gammaDerivative(
                                christoffel, cell, k, k, first, second, strides, cellSpacing
                            ) - gammaDerivative(
                                christoffel, cell, second, k, first, k, strides, cellSpacing
                            );
                            for (let l = 0; l < 3; l++) {
                                component += gammaValue(christoffel, cell, k, first, second)
                                    * gammaValue(christoffel, cell, l, k, l)
                                    - gammaValue(christoffel, cell, l, first, k)
                                        * gammaValue(christoffel, cell, k, second, l);
                            }
                        }
                        ricci[first * 3 + second] = component;
                    }
                }

                let scalarCurvature = 0;
                let extrinsicTraceSquared = traceExtrinsic[cell] ** 2;
                let extrinsicNormSquared = 0;
                for (let first = 0; first < 3; first++) {
                    for (let second = 0; second < 3; second++) {
                        const symmetricComponent = 0.5 * (
                            ricci[first * 3 + second] + ricci[second * 3 + first]
                        );
                        const componentIndex = COMPONENT_INDEX[first][second];
                        spatialRicciTensor[cell * 6 + componentIndex] = symmetricComponent;
                        scalarCurvature += inverseMetrics[inverseOffset + first * 3 + second]
                            * ricci[first * 3 + second];
                        extrinsicNormSquared += tensorValue(
                            extrinsicCurvature, cell, first, second
                        ) * extrinsicUpper[upperOffset + first * 3 + second];
                    }
                }
                spatialRicciScalar[cell] = scalarCurvature;
                const hamiltonianValue = scalarCurvature
                    + extrinsicTraceSquared - extrinsicNormSquared
                    - 16 * Math.PI * sourceEnergy[cell];
                hamiltonian[cell] = hamiltonianValue;
                maximumHamiltonianAbs = Math.max(maximumHamiltonianAbs, Math.abs(hamiltonianValue));

                let momentumNormSquared = 0;
                for (let upper = 0; upper < 3; upper++) {
                    let divergence = 0;
                    for (let direction = 0; direction < 3; direction++) {
                        const offset = strides[direction];
                        divergence += (
                            traceFreeUpper[(cell + offset) * 9 + upper * 3 + direction]
                            - traceFreeUpper[(cell - offset) * 9 + upper * 3 + direction]
                        ) / (2 * cellSpacing);
                        for (let contracted = 0; contracted < 3; contracted++) {
                            divergence += gammaValue(
                                christoffel, cell, upper, direction, contracted
                            ) * traceFreeUpper[upperOffset + contracted * 3 + direction]
                                + gammaValue(
                                    christoffel, cell, direction, direction, contracted
                                ) * traceFreeUpper[upperOffset + upper * 3 + contracted];
                        }
                    }
                    const constraint = divergence - 8 * Math.PI
                        * sourceMomentum[cell * 3 + upper];
                    momentum[cell * 3 + upper] = constraint;
                    momentumNormSquared += constraint * constraint;
                }
                maximumMomentumNorm = Math.max(maximumMomentumNorm, Math.sqrt(momentumNormSquared));
                validMask[cell] = 1;
                validCellCount++;
            }
        }
    }

    return {
        hamiltonian,
        momentum,
        validMask,
        validCellCount,
        maximumHamiltonianAbs,
        maximumMomentumNorm,
        geometry: {
            inverseMetric: inverseMetrics,
            christoffel,
            traceExtrinsic,
            spatialRicciTensor,
            spatialRicciScalar
        }
    };
}

export function evaluateVacuumAdmConstraints(options) {
    return evaluateAdmConstraints(options);
}

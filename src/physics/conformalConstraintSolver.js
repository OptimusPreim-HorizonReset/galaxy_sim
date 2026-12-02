const MAX_GRID_SIZE = 32;
const TWO_PI = 2 * Math.PI;

function linearIndex(size, x, y, z) {
    return x + size * (y + size * z);
}

function isBoundary(size, x, y, z) {
    return x === 0 || y === 0 || z === 0
        || x === size - 1 || y === size - 1 || z === size - 1;
}

function residualAt(value, neighborSum, inverseSpacingSquared, density) {
    return inverseSpacingSquared * (neighborSum - 6 * value)
        + TWO_PI * density * value ** 5;
}

function getResidualNorm(size, inverseSpacingSquared, psi, density) {
    let maximum = 0;
    for (let z = 1; z < size - 1; z++) {
        for (let y = 1; y < size - 1; y++) {
            for (let x = 1; x < size - 1; x++) {
                const index = linearIndex(size, x, y, z);
                const neighborSum = psi[index - 1] + psi[index + 1]
                    + psi[index - size] + psi[index + size]
                    + psi[index - size * size] + psi[index + size * size];
                maximum = Math.max(
                    maximum,
                    Math.abs(residualAt(
                        psi[index],
                        neighborSum,
                        inverseSpacingSquared,
                        density[index]
                    ))
                );
            }
        }
    }
    return maximum;
}

/**
 * Solve Δψ = -2πρψ⁵ for time-symmetric, conformally-flat initial data.
 * The outer boundary is held at ψ=1; ρ is an energy density in G=c=1 units.
 */
export function solveConformalHamiltonianConstraint({
    gridSize,
    cellSpacing,
    energyDensity,
    tolerance = 1e-10,
    maxIterations = 10000
}) {
    if (!Number.isInteger(gridSize) || gridSize < 5 || gridSize > MAX_GRID_SIZE) {
        throw new RangeError(`Constraint solver grid size must be an integer from 5 to ${MAX_GRID_SIZE}.`);
    }
    if (!Number.isFinite(cellSpacing) || cellSpacing <= 0
        || !Number.isFinite(tolerance) || tolerance <= 0
        || !Number.isInteger(maxIterations) || maxIterations < 1) {
        throw new RangeError('Constraint solver spacing, tolerance, or iteration limit is invalid.');
    }
    const cellCount = gridSize ** 3;
    if (!energyDensity || energyDensity.length !== cellCount) {
        throw new RangeError('Constraint solver energy density must contain one value per grid cell.');
    }
    const density = Float64Array.from(energyDensity);
    for (let index = 0; index < density.length; index++) {
        if (!Number.isFinite(density[index]) || density[index] < 0) {
            throw new RangeError(`Energy density must be finite and non-negative at cell ${index}.`);
        }
    }
    for (let z = 0; z < gridSize; z++) {
        for (let y = 0; y < gridSize; y++) {
            for (let x = 0; x < gridSize; x++) {
                if (isBoundary(gridSize, x, y, z)
                    && density[linearIndex(gridSize, x, y, z)] !== 0) {
                    throw new RangeError('Energy density must vanish on the fixed outer boundary.');
                }
            }
        }
    }

    const psi = new Float64Array(cellCount);
    psi.fill(1);
    const inverseSpacingSquared = 1 / (cellSpacing * cellSpacing);
    let residualNorm = getResidualNorm(gridSize, inverseSpacingSquared, psi, density);
    if (residualNorm <= tolerance) {
        return { gridSize, cellSpacing, psi, iterations: 0, residualNorm };
    }

    for (let iteration = 1; iteration <= maxIterations; iteration++) {
        for (let color = 0; color < 2; color++) {
            for (let z = 1; z < gridSize - 1; z++) {
                for (let y = 1; y < gridSize - 1; y++) {
                    for (let x = 1; x < gridSize - 1; x++) {
                        if ((x + y + z) % 2 !== color) continue;
                        const index = linearIndex(gridSize, x, y, z);
                        const value = psi[index];
                        const source = density[index];
                        const neighborSum = psi[index - 1] + psi[index + 1]
                            + psi[index - gridSize] + psi[index + gridSize]
                            + psi[index - gridSize * gridSize]
                            + psi[index + gridSize * gridSize];
                        const residual = residualAt(
                            value, neighborSum, inverseSpacingSquared, source
                        );
                        if (Math.abs(residual) <= tolerance * 0.1) continue;
                        const derivative = -6 * inverseSpacingSquared
                            + 5 * TWO_PI * source * value ** 4;
                        if (!(derivative < 0) || !Number.isFinite(derivative)) {
                            throw new RangeError(
                                `Constraint solver left the positive Newton branch at cell ${index}.`
                            );
                        }

                        let damping = 1;
                        let candidate = value - residual / derivative;
                        while (damping >= 1 / 1024) {
                            candidate = value - damping * residual / derivative;
                            if (candidate > 0
                                && Math.abs(residualAt(
                                    candidate,
                                    neighborSum,
                                    inverseSpacingSquared,
                                    source
                                )) < Math.abs(residual)) {
                                break;
                            }
                            damping *= 0.5;
                        }
                        if (damping < 1 / 1024 || !Number.isFinite(candidate)) {
                            throw new RangeError(
                                `Constraint solver could not find a positive update at cell ${index}.`
                            );
                        }
                        psi[index] = candidate;
                    }
                }
            }
        }

        residualNorm = getResidualNorm(gridSize, inverseSpacingSquared, psi, density);
        if (residualNorm <= tolerance) {
            return { gridSize, cellSpacing, psi, iterations: iteration, residualNorm };
        }
    }
    throw new RangeError(
        `Constraint solver did not converge in ${maxIterations} iterations; residual=${residualNorm}.`
    );
}

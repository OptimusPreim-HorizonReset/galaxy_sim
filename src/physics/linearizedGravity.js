export const LINEARIZED_METRIC_COMPONENTS = Object.freeze([
    '00', '01', '02', '03', '11', '12', '13', '22', '23', '33'
]);

const COMPONENT_PAIRS = [
    [0, 0], [0, 1], [0, 2], [0, 3],
    [1, 1], [1, 2], [1, 3],
    [2, 2], [2, 3], [3, 3]
];
const COMPONENT_INDEX = new Map(LINEARIZED_METRIC_COMPONENTS.map((name, index) => [name, index]));
const ETA_DIAGONAL = [-1, 1, 1, 1];
const MAX_3D_COURANT = 1 / Math.sqrt(3);

function assertFinitePositive(value, label) {
    if (!Number.isFinite(value) || value <= 0) {
        throw new RangeError(`${label} must be finite and positive: ${value}`);
    }
}

function resolveComponent(component) {
    if (Number.isInteger(component) && component >= 0 && component < COMPONENT_PAIRS.length) {
        return component;
    }
    if (typeof component === 'string' && COMPONENT_INDEX.has(component)) {
        return COMPONENT_INDEX.get(component);
    }
    throw new RangeError(`Unknown symmetric metric component: ${component}`);
}

function symmetricComponentIndex(mu, nu) {
    const key = mu <= nu ? `${mu}${nu}` : `${nu}${mu}`;
    return COMPONENT_INDEX.get(key);
}

function createMetricMatrix() {
    return Array.from({ length: 4 }, () => new Float64Array(4));
}

function invertMetric(matrix) {
    const augmented = matrix.map((row, i) => [
        ...row,
        ...(i === 0 ? [1, 0, 0, 0] : i === 1 ? [0, 1, 0, 0] : i === 2 ? [0, 0, 1, 0] : [0, 0, 0, 1])
    ]);

    for (let column = 0; column < 4; column++) {
        let pivot = column;
        for (let row = column + 1; row < 4; row++) {
            if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) {
                pivot = row;
            }
        }
        if (Math.abs(augmented[pivot][column]) < 1e-14) {
            throw new RangeError('Metric is singular at the requested position.');
        }
        if (pivot !== column) {
            [augmented[pivot], augmented[column]] = [augmented[column], augmented[pivot]];
        }

        const divisor = augmented[column][column];
        for (let j = 0; j < 8; j++) augmented[column][j] /= divisor;
        for (let row = 0; row < 4; row++) {
            if (row === column) continue;
            const factor = augmented[row][column];
            for (let j = 0; j < 8; j++) augmented[row][j] -= factor * augmented[column][j];
        }
    }

    return augmented.map((row) => row.slice(4));
}

/**
 * Small, double-precision linearized-Einstein reference tools in Lorenz gauge.
 * `evaluateRetardedMetric` is the causal Green-function reference. `step()` is
 * a finite-difference wave stencil used for dispersion/CFL experiments; its
 * discrete domain of dependence is wider than the continuum light cone and it
 * must not be used as the causal force path.
 *
 * Coordinates use x^0 = c t, metric signature (-,+,+,+), and stress-energy
 * components are covariant T_mu_nu in simulation units:
 *   □ hbar_mu_nu = -16 pi G T_mu_nu / c^4.
 */
export class LinearizedGravityGrid {
    constructor({
        size,
        cellSizeUnits,
        deltaMyr,
        lightSpeedUnitsPerMyr,
        gravitationalConstant = 1,
        origin,
        boundaryLayers = 2,
        spongeStrength = 1.5
    }) {
        if (!Number.isInteger(size) || size < 3) {
            throw new RangeError(`Grid size must be an integer >= 3: ${size}`);
        }
        assertFinitePositive(cellSizeUnits, 'Cell size');
        assertFinitePositive(deltaMyr, 'Time step');
        assertFinitePositive(lightSpeedUnitsPerMyr, 'Light speed');
        assertFinitePositive(gravitationalConstant, 'Gravitational constant');
        if (!Number.isInteger(boundaryLayers) || boundaryLayers < 0 || boundaryLayers > Math.floor((size - 1) / 2)) {
            throw new RangeError(`Invalid absorbing boundary layer count: ${boundaryLayers}`);
        }
        if (!Number.isFinite(spongeStrength) || spongeStrength < 0) {
            throw new RangeError(`Sponge strength must be finite and non-negative: ${spongeStrength}`);
        }

        this.size = size;
        this.cellSizeUnits = cellSizeUnits;
        this.deltaMyr = deltaMyr;
        this.lightSpeedUnitsPerMyr = lightSpeedUnitsPerMyr;
        this.gravitationalConstant = gravitationalConstant;
        this.courantNumber = lightSpeedUnitsPerMyr * deltaMyr / cellSizeUnits;
        if (this.courantNumber > MAX_3D_COURANT + 1e-12) {
            throw new RangeError(
                `3D wave step violates CFL stability: ${this.courantNumber} > ${MAX_3D_COURANT}`
            );
        }
        this.origin = origin == null
            ? [-1, -1, -1].map(() => -0.5 * (size - 1) * cellSizeUnits)
            : [...origin];
        if (this.origin.length !== 3 || this.origin.some((value) => !Number.isFinite(value))) {
            throw new RangeError('Grid origin must contain three finite coordinates.');
        }
        this.boundaryLayers = boundaryLayers;
        this.spongeStrength = spongeStrength;
        this.cellCount = size ** 3;
        this.previous = this._createComponents();
        this.previousPrevious = this._createComponents();
        this.current = this._createComponents();
        this.next = this._createComponents();
        this.stressEnergy = this._createComponents();
        this.sourceHistory = [];
        this.staticPrehistory = false;
        this.retardedInitialized = false;
        this.cpuMetricMirrorCurrent = true;
        this.stepCount = 0;
        this.timeMyr = 0;
    }

    _createComponents() {
        return COMPONENT_PAIRS.map(() => new Float64Array(this.cellCount));
    }

    _index(x, y, z) {
        return x + this.size * (y + this.size * z);
    }

    _componentField(fields, component) {
        return fields[resolveComponent(component)];
    }

    _positionToGrid(position) {
        if (!position || position.length !== 3 || position.some((value) => !Number.isFinite(value))) {
            throw new RangeError('Position must contain three finite coordinates.');
        }
        const coordinates = position.map((value, axis) => (value - this.origin[axis]) / this.cellSizeUnits);
        const max = this.size - 1;
        if (coordinates.some((value) => value < 0 || value > max)) {
            throw new RangeError('Position lies outside the causal field grid.');
        }
        const low = coordinates.map(Math.floor);
        const high = low.map((value) => Math.min(value + 1, max));
        const fraction = coordinates.map((value, axis) => high[axis] === low[axis] ? 0 : value - low[axis]);
        return { low, high, fraction };
    }

    _sampleComponent(position, component, fields) {
        const { low, high, fraction } = this._positionToGrid(position);
        const field = this._componentField(fields, component);
        let value = 0;
        for (let dz = 0; dz <= 1; dz++) {
            for (let dy = 0; dy <= 1; dy++) {
                for (let dx = 0; dx <= 1; dx++) {
                    const wx = dx === 0 ? 1 - fraction[0] : fraction[0];
                    const wy = dy === 0 ? 1 - fraction[1] : fraction[1];
                    const wz = dz === 0 ? 1 - fraction[2] : fraction[2];
                    const x = dx === 0 ? low[0] : high[0];
                    const y = dy === 0 ? low[1] : high[1];
                    const z = dz === 0 ? low[2] : high[2];
                    value += wx * wy * wz * field[this._index(x, y, z)];
                }
            }
        }
        return value;
    }

    setInitialComponent(component, currentValues, previousValues = currentValues) {
        const index = resolveComponent(component);
        if (!currentValues || currentValues.length !== this.cellCount
            || !previousValues || previousValues.length !== this.cellCount) {
            throw new RangeError(`Initial fields must each contain ${this.cellCount} values.`);
        }
        for (let i = 0; i < this.cellCount; i++) {
            const current = currentValues[i];
            const previous = previousValues[i];
            if (!Number.isFinite(current) || !Number.isFinite(previous)) {
                throw new RangeError('Initial metric fields must contain only finite values.');
            }
            this.current[index][i] = current;
            this.previous[index][i] = previous;
        }
    }

    clearStressEnergy() {
        for (const component of this.stressEnergy) component.fill(0);
    }

    setStressEnergy(components) {
        if (!components || components.length !== COMPONENT_PAIRS.length) {
            throw new RangeError(`Stress-energy input must contain ${COMPONENT_PAIRS.length} components.`);
        }
        for (let component = 0; component < COMPONENT_PAIRS.length; component++) {
            const values = components[component];
            if (!values || values.length !== this.cellCount) {
                throw new RangeError(`Stress-energy component ${component} has an invalid size.`);
            }
            for (let i = 0; i < this.cellCount; i++) {
                if (!Number.isFinite(values[i])) {
                    throw new RangeError(`Stress-energy component ${component} contains a non-finite value.`);
                }
            }
            this.stressEnergy[component].set(values);
        }
    }

    /**
     * CIC-deposit collisionless point particles as covariant T_mu_nu.
     * Velocities are world units per simulated Myr; masses are in the chosen
     * internal mass unit. Relativistic/non-conserved matter models are rejected.
     */
    depositParticles(particles) {
        if (!Array.isArray(particles)) {
            throw new TypeError('Particles must be provided as an array.');
        }
        this.clearStressEnergy();
        const c = this.lightSpeedUnitsPerMyr;
        const cellVolume = this.cellSizeUnits ** 3;

        for (const [particleIndex, particle] of particles.entries()) {
            if (!particle || !Number.isFinite(particle.mass) || particle.mass <= 0) {
                throw new RangeError(`Particle ${particleIndex} must have a finite positive mass.`);
            }
            if (!particle.velocity || particle.velocity.length !== 3
                || particle.velocity.some((value) => !Number.isFinite(value))) {
                throw new RangeError(`Particle ${particleIndex} must have a finite 3D velocity.`);
            }
            const speedSq = particle.velocity.reduce((sum, value) => sum + value * value, 0);
            if (speedSq >= c * c) {
                throw new RangeError(`Particle ${particleIndex} has speed >= c.`);
            }
            const { low, high, fraction } = this._positionToGrid(particle.position);
            const [vx, vy, vz] = particle.velocity;
            const values = [
                particle.mass * c * c / cellVolume,
                -particle.mass * c * vx / cellVolume,
                -particle.mass * c * vy / cellVolume,
                -particle.mass * c * vz / cellVolume,
                particle.mass * vx * vx / cellVolume,
                particle.mass * vx * vy / cellVolume,
                particle.mass * vx * vz / cellVolume,
                particle.mass * vy * vy / cellVolume,
                particle.mass * vy * vz / cellVolume,
                particle.mass * vz * vz / cellVolume
            ];

            for (let dz = 0; dz <= 1; dz++) {
                for (let dy = 0; dy <= 1; dy++) {
                    for (let dx = 0; dx <= 1; dx++) {
                        const wx = dx === 0 ? 1 - fraction[0] : fraction[0];
                        const wy = dy === 0 ? 1 - fraction[1] : fraction[1];
                        const wz = dz === 0 ? 1 - fraction[2] : fraction[2];
                        const weight = wx * wy * wz;
                        if (weight === 0) continue;
                        const x = dx === 0 ? low[0] : high[0];
                        const y = dy === 0 ? low[1] : high[1];
                        const z = dz === 0 ? low[2] : high[2];
                        const cell = this._index(x, y, z);
                        for (let component = 0; component < values.length; component++) {
                            this.stressEnergy[component][cell] += weight * values[component];
                        }
                    }
                }
            }
        }
        return this.stressEnergyMoments();
    }

    stressEnergyMoments() {
        const volume = this.cellSizeUnits ** 3;
        const c = this.lightSpeedUnitsPerMyr;
        let energy = 0;
        const momentum = [0, 0, 0];
        for (let i = 0; i < this.cellCount; i++) {
            energy += this.stressEnergy[0][i] * volume;
            momentum[0] -= this.stressEnergy[1][i] * volume / c;
            momentum[1] -= this.stressEnergy[2][i] * volume / c;
            momentum[2] -= this.stressEnergy[3][i] * volume / c;
        }
        return { mass: energy / (c * c), energy, momentum };
    }

    recordStressEnergySnapshot(timeMyr, components = this.stressEnergy, { staticPast = false } = {}) {
        if (!Number.isFinite(timeMyr)) throw new RangeError(`Snapshot time must be finite: ${timeMyr}`);
        const previousSnapshot = this.sourceHistory[this.sourceHistory.length - 1];
        if (previousSnapshot && timeMyr <= previousSnapshot.timeMyr) {
            throw new RangeError('Stress-energy snapshots must have strictly increasing times.');
        }
        if (staticPast && previousSnapshot) {
            throw new RangeError('Static prehistory can only be declared on the first source snapshot.');
        }
        if (!components || components.length !== COMPONENT_PAIRS.length) {
            throw new RangeError(`Stress-energy input must contain ${COMPONENT_PAIRS.length} components.`);
        }

        const copiedComponents = this._createComponents();
        const activeCells = new Set(previousSnapshot ? previousSnapshot.activeCells : []);
        for (let component = 0; component < COMPONENT_PAIRS.length; component++) {
            const values = components[component];
            if (!values || values.length !== this.cellCount) {
                throw new RangeError(`Stress-energy component ${component} has an invalid size.`);
            }
            for (let cell = 0; cell < this.cellCount; cell++) {
                const value = values[cell];
                if (!Number.isFinite(value)) {
                    throw new RangeError(`Stress-energy component ${component} contains a non-finite value.`);
                }
                copiedComponents[component][cell] = value;
                if (value !== 0) activeCells.add(cell);
            }
        }
        this.sourceHistory.push({ timeMyr, components: copiedComponents, activeCells: [...activeCells] });
        if (this.sourceHistory.length === 1) this.staticPrehistory = staticPast;
    }

    pruneStressEnergyHistoryBefore(timeMyr) {
        if (!Number.isFinite(timeMyr)) throw new RangeError(`History cutoff must be finite: ${timeMyr}`);
        let removed = false;
        while (this.sourceHistory.length > 2 && this.sourceHistory[1].timeMyr < timeMyr) {
            this.sourceHistory.shift();
            removed = true;
        }
        if (removed) this.staticPrehistory = false;
    }

    clearStressEnergyHistory() {
        this.sourceHistory.length = 0;
        this.staticPrehistory = false;
        this.retardedInitialized = false;
        this.cpuMetricMirrorCurrent = true;
        this.stepCount = 0;
        this.timeMyr = 0;
        this.clearStressEnergy();
        for (const component of this.previous) component.fill(0);
        for (const component of this.previousPrevious) component.fill(0);
        for (const component of this.current) component.fill(0);
        for (const component of this.next) component.fill(0);
    }

    _retardedSourceBracket(timeMyr) {
        const first = this.sourceHistory[0];
        const last = this.sourceHistory[this.sourceHistory.length - 1];
        if (timeMyr < first.timeMyr) {
            return this.staticPrehistory
                ? { lower: 0, upper: 0, fraction: 0 }
                : null;
        }
        if (timeMyr >= last.timeMyr) {
            return { lower: this.sourceHistory.length - 1, upper: this.sourceHistory.length - 1, fraction: 0 };
        }

        let low = 0;
        let high = this.sourceHistory.length - 1;
        while (low < high) {
            const middle = Math.floor((low + high) / 2);
            if (this.sourceHistory[middle].timeMyr < timeMyr) low = middle + 1;
            else high = middle;
        }
        const upper = this.sourceHistory[low];
        if (upper.timeMyr === timeMyr || low === 0) {
            return { lower: low, upper: low, fraction: 0 };
        }
        const lower = low - 1;
        const fraction = (timeMyr - this.sourceHistory[lower].timeMyr)
            / (upper.timeMyr - this.sourceHistory[lower].timeMyr);
        return { lower, upper: low, fraction };
    }

    /**
     * Evaluate the Lorenz-gauge retarded Green-function solution at every
     * grid cell. This is the causal CPU reference; unlike a finite-difference
     * wave stencil, it cannot produce a field change outside the past light cone.
     * Its O(gridCells^2 * history) cost intentionally limits it to small grids.
     */
    evaluateRetardedMetric(timeMyr, { softeningUnits = this.cellSizeUnits * 0.5 } = {}) {
        if (!Number.isFinite(timeMyr)) throw new RangeError(`Evaluation time must be finite: ${timeMyr}`);
        if (this.sourceHistory.length === 0) {
            throw new Error('Record at least one stress-energy snapshot before evaluating the retarded metric.');
        }
        if (timeMyr < this.sourceHistory[this.sourceHistory.length - 1].timeMyr) {
            throw new RangeError('Retarded metric time cannot precede the latest source snapshot.');
        }
        if (!this.cpuMetricMirrorCurrent) {
            throw new Error('CPU retarded metric data is unavailable after a GPU-only evaluation.');
        }
        if (this.retardedInitialized && timeMyr < this.timeMyr) {
            throw new RangeError('Retarded metric evaluations must be monotonic in time.');
        }
        assertFinitePositive(softeningUnits, 'Retarded source softening');

        const sourceCells = this.sourceHistory[this.sourceHistory.length - 1].activeCells;
        const volume = this.cellSizeUnits ** 3;
        const c = this.lightSpeedUnitsPerMyr;
        const scale = 4 * this.gravitationalConstant * volume / (c ** 4);
        for (const component of this.next) component.fill(0);

        for (let z = 0; z < this.size; z++) {
            const observerZ = this.origin[2] + z * this.cellSizeUnits;
            for (let y = 0; y < this.size; y++) {
                const observerY = this.origin[1] + y * this.cellSizeUnits;
                for (let x = 0; x < this.size; x++) {
                    const observerX = this.origin[0] + x * this.cellSizeUnits;
                    const observer = this._index(x, y, z);
                    for (const source of sourceCells) {
                        const sourceX = source % this.size;
                        const sourceY = Math.floor(source / this.size) % this.size;
                        const sourceZ = Math.floor(source / (this.size * this.size));
                        const dx = observerX - (this.origin[0] + sourceX * this.cellSizeUnits);
                        const dy = observerY - (this.origin[1] + sourceY * this.cellSizeUnits);
                        const dz = observerZ - (this.origin[2] + sourceZ * this.cellSizeUnits);
                        const distanceSq = dx * dx + dy * dy + dz * dz;
                        const sourceTime = timeMyr - Math.sqrt(distanceSq) / c;
                        const kernel = scale / Math.sqrt(distanceSq + softeningUnits ** 2);
                        const bracket = this._retardedSourceBracket(sourceTime);
                        if (!bracket) continue;
                        for (let component = 0; component < COMPONENT_PAIRS.length; component++) {
                            const lowerValue = this.sourceHistory[bracket.lower].components[component][source];
                            const upperValue = this.sourceHistory[bracket.upper].components[component][source];
                            const retardedValue = lowerValue
                                + bracket.fraction * (upperValue - lowerValue);
                            this.next[component][observer] += kernel * retardedValue;
                        }
                    }
                }
            }
        }

        this.installRetardedMetric(this.next, timeMyr);
        return this.current;
    }

    recordRetardedMetricEvaluation(timeMyr, latestSourceTime = null) {
        if (!Number.isFinite(timeMyr)) throw new RangeError(`Metric time must be finite: ${timeMyr}`);
        const latestSnapshot = this.sourceHistory[this.sourceHistory.length - 1];
        const sourceTime = latestSourceTime === null
            ? latestSnapshot && latestSnapshot.timeMyr
            : latestSourceTime;
        if (!Number.isFinite(sourceTime)) {
            throw new Error('Record at least one stress-energy snapshot before evaluating the retarded metric.');
        }
        if (timeMyr < sourceTime) {
            throw new RangeError('Retarded metric time cannot precede the latest source snapshot.');
        }
        if (this.retardedInitialized && timeMyr < this.timeMyr) {
            throw new RangeError('Retarded metric evaluations must be monotonic in time.');
        }
        this.retardedInitialized = true;
        this.cpuMetricMirrorCurrent = false;
        this.timeMyr = timeMyr;
        this.stepCount++;
    }

    installRetardedMetric(components, timeMyr) {
        if (!Number.isFinite(timeMyr)) throw new RangeError(`Metric time must be finite: ${timeMyr}`);
        if (this.retardedInitialized && timeMyr < this.timeMyr) {
            throw new RangeError('Retarded metric snapshots must be installed monotonically in time.');
        }
        if (!this.cpuMetricMirrorCurrent) {
            throw new Error('Cannot install a CPU metric snapshot after a GPU-only evaluation.');
        }
        if (components.length !== COMPONENT_PAIRS.length
            || components.some((field) => !field || field.length !== this.cellCount)) {
            throw new RangeError(`Metric snapshot must contain ${COMPONENT_PAIRS.length} complete fields.`);
        }
        for (const field of components) {
            for (let cell = 0; cell < this.cellCount; cell++) {
                if (!Number.isFinite(field[cell])) throw new RangeError('Metric snapshot contains a non-finite value.');
            }
        }

        if (!this.retardedInitialized && this.staticPrehistory) {
            for (let component = 0; component < COMPONENT_PAIRS.length; component++) {
                this.previous[component].set(components[component]);
                this.previousPrevious[component].set(components[component]);
            }
        } else {
            for (let component = 0; component < COMPONENT_PAIRS.length; component++) {
                this.previousPrevious[component].set(this.previous[component]);
                this.previous[component].set(this.current[component]);
            }
        }
        for (let component = 0; component < COMPONENT_PAIRS.length; component++) {
            this.current[component].set(components[component]);
        }
        this.retardedInitialized = true;
        this.cpuMetricMirrorCurrent = true;
        this.timeMyr = timeMyr;
        this.stepCount++;
        return this.current;
    }

    initializeStaticPointMass({ position = [0, 0, 0], mass, softening, gravitationalConstant = this.gravitationalConstant }) {
        if (!Number.isFinite(mass) || mass <= 0) throw new RangeError('Point mass must be finite and positive.');
        assertFinitePositive(softening, 'Point-mass softening');
        assertFinitePositive(gravitationalConstant, 'Gravitational constant');
        this._positionToGrid(position);
        this.clearStressEnergy();

        const c = this.lightSpeedUnitsPerMyr;
        const cSq = c * c;
        const volume = this.cellSizeUnits ** 3;
        const rhoScale = 3 * mass * softening * softening / (4 * Math.PI);
        for (let z = 0; z < this.size; z++) {
            for (let y = 0; y < this.size; y++) {
                for (let x = 0; x < this.size; x++) {
                    const cell = this._index(x, y, z);
                    const dx = this.origin[0] + x * this.cellSizeUnits - position[0];
                    const dy = this.origin[1] + y * this.cellSizeUnits - position[1];
                    const dz = this.origin[2] + z * this.cellSizeUnits - position[2];
                    const radiusSq = dx * dx + dy * dy + dz * dz + softening * softening;
                    const radius = Math.sqrt(radiusSq);
                    const potential = gravitationalConstant * mass / radius;
                    const traceReversed00 = 4 * potential / cSq;
                    this.current[0][cell] = traceReversed00;
                    this.previous[0][cell] = traceReversed00;
                    const density = rhoScale / (radiusSq * radiusSq * radius);
                    this.stressEnergy[0][cell] = density * cSq;
                }
            }
        }
        this.cpuMetricMirrorCurrent = true;
        this.timeMyr = 0;
        this.stepCount = 0;
    }

    metricAt(position, level = 'current') {
        if (!this.cpuMetricMirrorCurrent) {
            throw new Error('CPU metric fields are unavailable; use the GPU metric textures.');
        }
        const fields = level === 'current' ? this.current
            : level === 'previous' ? this.previous
                : level === 'previousPrevious' ? this.previousPrevious
                : null;
        if (!fields) throw new RangeError(`Unknown metric time level: ${level}`);
        const bar = createMetricMatrix();
        for (let component = 0; component < COMPONENT_PAIRS.length; component++) {
            const [mu, nu] = COMPONENT_PAIRS[component];
            const value = this._sampleComponent(position, component, fields);
            bar[mu][nu] = value;
            bar[nu][mu] = value;
        }
        const trace = -bar[0][0] + bar[1][1] + bar[2][2] + bar[3][3];
        const metric = createMetricMatrix();
        for (let mu = 0; mu < 4; mu++) {
            for (let nu = 0; nu < 4; nu++) {
                const eta = mu === nu ? ETA_DIAGONAL[mu] : 0;
                const traceReversedToMetric = bar[mu][nu] - 0.5 * eta * trace;
                metric[mu][nu] = eta + traceReversedToMetric;
            }
        }
        return metric;
    }

    tidalTensorAt(position) {
        const current = this.metricAt(position, 'current');
        const previous = this.metricAt(position, 'previous');
        const previousPrevious = this.metricAt(position, 'previousPrevious');
        const c = this.lightSpeedUnitsPerMyr;
        const dt = this.deltaMyr;
        const dx = this.cellSizeUnits;
        const r0i0j = Array.from({ length: 3 }, () => new Float64Array(3));
        const timeScale = c * dt;

        const secondSpatialDerivative = (i, j) => {
            if (i === j) {
                const plus = [...position];
                const minus = [...position];
                plus[i] += dx;
                minus[i] -= dx;
                return (
                    this.metricAt(plus)[0][0]
                    - 2 * current[0][0]
                    + this.metricAt(minus)[0][0]
                ) / (dx * dx);
            }
            const pp = [...position];
            const pm = [...position];
            const mp = [...position];
            const mm = [...position];
            pp[i] += dx; pp[j] += dx;
            pm[i] += dx; pm[j] -= dx;
            mp[i] -= dx; mp[j] += dx;
            mm[i] -= dx; mm[j] -= dx;
            return (
                this.metricAt(pp)[0][0]
                - this.metricAt(pm)[0][0]
                - this.metricAt(mp)[0][0]
                + this.metricAt(mm)[0][0]
            ) / (4 * dx * dx);
        };

        const mixedTimeSpaceDerivative = (i, j) => {
            const plus = [...position];
            const minus = [...position];
            plus[i] += dx;
            minus[i] -= dx;
            const plusCurrent = this.metricAt(plus, 'current')[0][j + 1];
            const plusPrevious = this.metricAt(plus, 'previous')[0][j + 1];
            const minusCurrent = this.metricAt(minus, 'current')[0][j + 1];
            const minusPrevious = this.metricAt(minus, 'previous')[0][j + 1];
            const derivativePlus = (plusCurrent - plusPrevious) / timeScale;
            const derivativeMinus = (minusCurrent - minusPrevious) / timeScale;
            return (derivativePlus - derivativeMinus) / (2 * dx);
        };

        for (let i = 0; i < 3; i++) {
            for (let j = 0; j < 3; j++) {
                const timeDerivative = (
                    current[i + 1][j + 1]
                    - 2 * previous[i + 1][j + 1]
                    + previousPrevious[i + 1][j + 1]
                ) / (timeScale * timeScale);
                r0i0j[i][j] = 0.5 * (
                    mixedTimeSpaceDerivative(i, j)
                    + mixedTimeSpaceDerivative(j, i)
                    - timeDerivative
                    - secondSpatialDerivative(i, j)
                );
            }
        }
        return r0i0j;
    }

    lorenzGaugeResidualAt(position) {
        if (!this.cpuMetricMirrorCurrent) {
            throw new Error('CPU metric fields are unavailable; use the GPU metric textures.');
        }
        const c = this.lightSpeedUnitsPerMyr;
        const residual = new Float64Array(4);
        for (let nu = 0; nu < 4; nu++) {
            const timeComponent = symmetricComponentIndex(0, nu);
            const current = this._sampleComponent(position, timeComponent, this.current);
            const previous = this._sampleComponent(position, timeComponent, this.previous);
            let divergence = -(current - previous) / (this.deltaMyr * c);
            for (let axis = 0; axis < 3; axis++) {
                const plus = [...position];
                const minus = [...position];
                plus[axis] += this.cellSizeUnits;
                minus[axis] -= this.cellSizeUnits;
                const component = symmetricComponentIndex(axis + 1, nu);
                divergence += (
                    this._sampleComponent(plus, component, this.current)
                    - this._sampleComponent(minus, component, this.current)
                ) / (2 * this.cellSizeUnits);
            }
            residual[nu] = divergence;
        }
        return residual;
    }

    geodesicAcceleration(position, velocity) {
        if (!velocity || velocity.length !== 3 || velocity.some((value) => !Number.isFinite(value))) {
            throw new RangeError('Velocity must contain three finite coordinates.');
        }
        const c = this.lightSpeedUnitsPerMyr;
        const speedSq = velocity.reduce((sum, value) => sum + value * value, 0);
        if (speedSq >= c * c) throw new RangeError('Massive test particle speed must be below c.');

        const derivative = Array.from({ length: 4 }, () => createMetricMatrix());
        const currentMetric = this.metricAt(position, 'current');
        const previousMetric = this.metricAt(position, 'previous');
        for (let mu = 0; mu < 4; mu++) {
            for (let nu = 0; nu < 4; nu++) {
                derivative[0][mu][nu] = (currentMetric[mu][nu] - previousMetric[mu][nu])
                    / (this.deltaMyr * c);
            }
        }
        for (let axis = 0; axis < 3; axis++) {
            const plus = [...position];
            const minus = [...position];
            plus[axis] += this.cellSizeUnits;
            minus[axis] -= this.cellSizeUnits;
            const metricPlus = this.metricAt(plus);
            const metricMinus = this.metricAt(minus);
            for (let mu = 0; mu < 4; mu++) {
                for (let nu = 0; nu < 4; nu++) {
                    derivative[axis + 1][mu][nu] = (metricPlus[mu][nu] - metricMinus[mu][nu])
                        / (2 * this.cellSizeUnits);
                }
            }
        }

        const inverseMetric = invertMetric(currentMetric);
        const christoffel = Array.from({ length: 4 }, () =>
            Array.from({ length: 4 }, () => new Float64Array(4)));
        for (let mu = 0; mu < 4; mu++) {
            for (let alpha = 0; alpha < 4; alpha++) {
                for (let beta = alpha; beta < 4; beta++) {
                    let value = 0;
                    for (let nu = 0; nu < 4; nu++) {
                        value += 0.5 * inverseMetric[mu][nu] * (
                            derivative[alpha][nu][beta]
                            + derivative[beta][nu][alpha]
                            - derivative[nu][alpha][beta]
                        );
                    }
                    christoffel[mu][alpha][beta] = value;
                    christoffel[mu][beta][alpha] = value;
                }
            }
        }

        const coordinateVelocity = [c, ...velocity];
        const contraction = new Float64Array(4);
        for (let mu = 0; mu < 4; mu++) {
            for (let alpha = 0; alpha < 4; alpha++) {
                for (let beta = 0; beta < 4; beta++) {
                    contraction[mu] += christoffel[mu][alpha][beta]
                        * coordinateVelocity[alpha] * coordinateVelocity[beta];
                }
            }
        }
        return [
            -contraction[1] + velocity[0] * contraction[0] / c,
            -contraction[2] + velocity[1] * contraction[0] / c,
            -contraction[3] + velocity[2] * contraction[0] / c
        ];
    }

    step() {
        const { size, cellSizeUnits, deltaMyr, lightSpeedUnitsPerMyr: c } = this;
        const cSq = c * c;
        const courantSq = this.courantNumber * this.courantNumber;
        const sourceFactor = 16 * Math.PI * this.gravitationalConstant / cSq;
        const inverseCellSq = 1 / (cellSizeUnits * cellSizeUnits);
        for (const field of this.next) field.fill(0);

        for (let z = 0; z < size; z++) {
            for (let y = 0; y < size; y++) {
                for (let x = 0; x < size; x++) {
                    const index = this._index(x, y, z);
                    const edgeDistance = Math.min(x, y, z, size - 1 - x, size - 1 - y, size - 1 - z);
                    const spongeFraction = this.boundaryLayers === 0
                        ? 0
                        : Math.max(0, (this.boundaryLayers - edgeDistance) / this.boundaryLayers);
                    const dampingHalfStep = 0.5 * this.spongeStrength * spongeFraction * spongeFraction;
                    const denominator = 1 + dampingHalfStep;
                    const xm = this._index(Math.max(0, x - 1), y, z);
                    const xp = this._index(Math.min(size - 1, x + 1), y, z);
                    const ym = this._index(x, Math.max(0, y - 1), z);
                    const yp = this._index(x, Math.min(size - 1, y + 1), z);
                    const zm = this._index(x, y, Math.max(0, z - 1));
                    const zp = this._index(x, y, Math.min(size - 1, z + 1));

                    for (let component = 0; component < COMPONENT_PAIRS.length; component++) {
                        const current = this.current[component];
                        const previous = this.previous[component];
                        const laplacian = (
                            current[xm] + current[xp] + current[ym]
                            + current[yp] + current[zm] + current[zp] - 6 * current[index]
                        ) * inverseCellSq;
                        const source = this.stressEnergy[component][index];
                        this.next[component][index] = (
                            2 * current[index]
                            - (1 - dampingHalfStep) * previous[index]
                            + courantSq * laplacian
                            + sourceFactor * source * deltaMyr * deltaMyr
                        ) / denominator;
                    }
                }
            }
        }

        for (let component = 0; component < COMPONENT_PAIRS.length; component++) {
            this.previousPrevious[component].set(this.previous[component]);
        }
        const oldPrevious = this.previous;
        this.previous = this.current;
        this.current = this.next;
        this.next = oldPrevious;
        this.stepCount++;
        this.timeMyr += deltaMyr;
        return this.timeMyr;
    }
}

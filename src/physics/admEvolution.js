import {
    ADM_SYMMETRIC_COMPONENTS,
    evaluateAdmConstraints,
    getAdmTensorValue
} from './admConstraints.js';

const STRIDES = (size) => [1, size, size * size];
export const MAX_ADM_EVOLUTION_CFL = 0.1;

function assertFinite(values, label) {
    for (let index = 0; index < values.length; index++) {
        if (!Number.isFinite(values[index])) {
            throw new RangeError(`${label} must contain only finite values at index ${index}.`);
        }
    }
}

function lapseFirstDerivative(lapse, cell, axis, strides, spacing) {
    const offset = strides[axis];
    return (lapse[cell + offset] - lapse[cell - offset]) / (2 * spacing);
}

function lapseSecondDerivative(lapse, cell, first, second, strides, spacing) {
    const firstOffset = strides[first];
    const secondOffset = strides[second];
    if (first === second) {
        return (
            lapse[cell + firstOffset] - 2 * lapse[cell] + lapse[cell - firstOffset]
        ) / (spacing * spacing);
    }
    return (
        lapse[cell + firstOffset + secondOffset]
        - lapse[cell + firstOffset - secondOffset]
        - lapse[cell - firstOffset + secondOffset]
        + lapse[cell - firstOffset - secondOffset]
    ) / (4 * spacing * spacing);
}

/**
 * Semi-discrete vacuum ADM right-hand side with prescribed positive lapse and
 * zero shift. This is a fixed-gauge reference, not a stable general evolution.
 */
export function evaluateAdmVacuumRhs({
    gridSize,
    cellSpacing,
    metric,
    extrinsicCurvature,
    lapse
}) {
    const cellCount = gridSize ** 3;
    if (!lapse || lapse.length !== cellCount) {
        throw new RangeError('Fixed-gauge ADM lapse must contain one value per grid cell.');
    }
    assertFinite(lapse, 'Fixed-gauge ADM lapse');
    for (let cell = 0; cell < cellCount; cell++) {
        if (lapse[cell] <= 0) {
            throw new RangeError(`Fixed-gauge ADM lapse must be positive at cell ${cell}.`);
        }
    }

    const constraints = evaluateAdmConstraints({
        gridSize,
        cellSpacing,
        metric,
        extrinsicCurvature
    });
    const { inverseMetric, christoffel, traceExtrinsic, spatialRicciTensor } =
        constraints.geometry;
    const strides = STRIDES(gridSize);
    const metricDerivative = new Float64Array(metric.length);
    const extrinsicCurvatureDerivative = new Float64Array(extrinsicCurvature.length);
    const lapseDerivative = new Float64Array(cellCount);
    metricDerivative.fill(Number.NaN);
    extrinsicCurvatureDerivative.fill(Number.NaN);
    lapseDerivative.fill(Number.NaN);
    let maximumMetricDerivative = 0;
    let maximumExtrinsicCurvatureDerivative = 0;

    for (let cell = 0; cell < cellCount; cell++) {
        if (!constraints.validMask[cell]) continue;
        const inverseOffset = cell * 9;
        const geometryOffset = cell * 27;
        const tensorOffset = cell * 6;
        const lapseGradient = new Float64Array(3);
        for (let axis = 0; axis < 3; axis++) {
            lapseGradient[axis] = lapseFirstDerivative(
                lapse, cell, axis, strides, cellSpacing
            );
        }
        lapseDerivative[cell] = -2 * lapse[cell] * traceExtrinsic[cell];

        for (let component = 0; component < ADM_SYMMETRIC_COMPONENTS.length; component++) {
            const [first, second] = ADM_SYMMETRIC_COMPONENTS[component];
            const kValue = extrinsicCurvature[tensorOffset + component];
            const metricRate = -2 * lapse[cell] * kValue;
            let hessian = lapseSecondDerivative(
                lapse, cell, first, second, strides, cellSpacing
            );
            for (let upper = 0; upper < 3; upper++) {
                hessian -= christoffel[
                    geometryOffset + upper * 9 + first * 3 + second
                ] * lapseGradient[upper];
            }

            let quadraticExtrinsic = 0;
            for (let k = 0; k < 3; k++) {
                for (let l = 0; l < 3; l++) {
                    quadraticExtrinsic += getAdmTensorValue(
                        extrinsicCurvature, cell, first, k
                    ) * inverseMetric[inverseOffset + k * 3 + l]
                        * getAdmTensorValue(extrinsicCurvature, cell, l, second);
                }
            }
            const ricci = spatialRicciTensor[tensorOffset + component];
            const curvatureRate = -hessian + lapse[cell] * (
                ricci
                + traceExtrinsic[cell] * kValue
                - 2 * quadraticExtrinsic
            );
            metricDerivative[tensorOffset + component] = metricRate;
            extrinsicCurvatureDerivative[tensorOffset + component] = curvatureRate;
            maximumMetricDerivative = Math.max(maximumMetricDerivative, Math.abs(metricRate));
            maximumExtrinsicCurvatureDerivative = Math.max(
                maximumExtrinsicCurvatureDerivative,
                Math.abs(curvatureRate)
            );
        }
    }

    return {
        metricDerivative,
        extrinsicCurvatureDerivative,
        lapseDerivative,
        validMask: constraints.validMask,
        maximumMetricDerivative,
        maximumExtrinsicCurvatureDerivative
    };
}

function addScaledRates(state, rhs, scale, evolveLapse = false) {
    const metric = state.metric.slice();
    const extrinsicCurvature = state.extrinsicCurvature.slice();
    const lapse = evolveLapse ? state.lapse.slice() : state.lapse;
    for (let cell = 0; cell < rhs.validMask.length; cell++) {
        if (!rhs.validMask[cell]) continue;
        const offset = cell * 6;
        for (let component = 0; component < ADM_SYMMETRIC_COMPONENTS.length; component++) {
            metric[offset + component] += scale * rhs.metricDerivative[offset + component];
            extrinsicCurvature[offset + component] +=
                scale * rhs.extrinsicCurvatureDerivative[offset + component];
        }
        if (evolveLapse) lapse[cell] += scale * rhs.lapseDerivative[cell];
    }
    return { ...state, metric, extrinsicCurvature, lapse };
}

function combineRk4Rates(state, rates, deltaTime, evolveLapse = false) {
    const metric = state.metric.slice();
    const extrinsicCurvature = state.extrinsicCurvature.slice();
    const lapse = evolveLapse ? state.lapse.slice() : state.lapse;
    const validMask = rates[0].validMask;
    for (let cell = 0; cell < validMask.length; cell++) {
        if (!validMask[cell]) continue;
        const offset = cell * 6;
        for (let component = 0; component < ADM_SYMMETRIC_COMPONENTS.length; component++) {
            let metricRate = 0;
            let curvatureRate = 0;
            for (let stage = 0; stage < 4; stage++) {
                const weight = stage === 0 || stage === 3 ? 1 : 2;
                metricRate += weight
                    * rates[stage].metricDerivative[offset + component];
                curvatureRate += weight
                    * rates[stage].extrinsicCurvatureDerivative[offset + component];
            }
            metric[offset + component] += deltaTime * metricRate / 6;
            extrinsicCurvature[offset + component] += deltaTime * curvatureRate / 6;
        }
        if (evolveLapse) {
            let lapseRate = 0;
            for (let stage = 0; stage < 4; stage++) {
                const weight = stage === 0 || stage === 3 ? 1 : 2;
                lapseRate += weight * rates[stage].lapseDerivative[cell];
            }
            lapse[cell] += deltaTime * lapseRate / 6;
        }
    }
    return { ...state, metric, extrinsicCurvature, lapse };
}

function validateTimeStep(state, deltaTime) {
    if (!Number.isFinite(deltaTime) || deltaTime <= 0) {
        throw new RangeError(`ADM time step must be finite and positive: ${deltaTime}.`);
    }
    if (!Number.isFinite(state?.cellSpacing) || state.cellSpacing <= 0
        || deltaTime > MAX_ADM_EVOLUTION_CFL * state.cellSpacing) {
        throw new RangeError(
            `ADM time step must not exceed CFL ${MAX_ADM_EVOLUTION_CFL}.`
        );
    }
}

function rungeKutta4Step(state, deltaTime, evolveLapse) {
    validateTimeStep(state, deltaTime);

    const k1 = evaluateAdmVacuumRhs(state);
    const stage2 = addScaledRates(state, k1, deltaTime * 0.5, evolveLapse);
    const k2 = evaluateAdmVacuumRhs(stage2);
    const stage3 = addScaledRates(state, k2, deltaTime * 0.5, evolveLapse);
    const k3 = evaluateAdmVacuumRhs(stage3);
    const stage4 = addScaledRates(state, k3, deltaTime, evolveLapse);
    const k4 = evaluateAdmVacuumRhs(stage4);
    return combineRk4Rates(state, [k1, k2, k3, k4], deltaTime, evolveLapse);
}

export function stepFixedGaugeAdmVacuum(state, deltaTime) {
    return rungeKutta4Step(state, deltaTime, false);
}

export function stepOnePlusLogAdmVacuum(state, deltaTime) {
    if (!state?.lapse) {
        throw new RangeError('1+log ADM evolution requires an initial lapse field.');
    }
    return rungeKutta4Step(state, deltaTime, true);
}

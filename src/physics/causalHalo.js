import { EINASTO_ALPHA, HALO_PARTICLE_FRACTION, HALO_RS_FACTOR } from '../config/constants.js';
import { einastoMassFraction } from './halo.js';

const PROFILE_STEPS = 512;
const EDDINGTON_ENERGY_STEPS = 1024;
const EDDINGTON_INTEGRATION_STEPS = 64;
const SPEED_CDF_STEPS = 96;
const MIN_HALO_PARTICLES_PER_GALAXY = 8;

function einastoDensity(radius, scaleRadius, alpha) {
    if (radius < 0) throw new RangeError(`Halo radius cannot be negative: ${radius}`);
    return Math.exp(-(2 / alpha) * (Math.pow(radius / scaleRadius, alpha) - 1));
}

function interpolate(values, step, radius, maximum) {
    const position = Math.max(0, Math.min(values.length - 1, radius / maximum * step));
    const lower = Math.floor(position);
    const upper = Math.min(lower + 1, values.length - 1);
    const fraction = position - lower;
    return values[lower] + (values[upper] - values[lower]) * fraction;
}

export function createCausalEinastoProfile(outerRadius, {
    scaleRadius = outerRadius * 0.2,
    alpha = EINASTO_ALPHA,
    steps = PROFILE_STEPS
} = {}) {
    if (!Number.isFinite(outerRadius) || outerRadius <= 0) {
        throw new RangeError(`Halo extent must be finite and positive: ${outerRadius}`);
    }
    if (!Number.isFinite(scaleRadius) || scaleRadius <= 0) {
        throw new RangeError(`Halo scale radius must be finite and positive: ${scaleRadius}`);
    }
    if (!Number.isFinite(alpha) || alpha <= 0 || !Number.isInteger(steps) || steps < 16) {
        throw new RangeError('Einasto halo alpha must be positive and profile steps must be an integer >= 16.');
    }

    const radiusStep = outerRadius / steps;
    const density = new Float64Array(steps + 1);
    const baseDensity = new Float64Array(steps + 1);
    const cumulativeMass = new Float64Array(steps + 1);
    let baseIntegral = 0;
    let taperedIntegral = 0;

    for (let index = 0; index <= steps; index++) {
        const radius = radiusStep * index;
        const base = einastoDensity(radius, scaleRadius, alpha);
        const edge = Math.max(0, 1 - (radius / outerRadius) ** 2);
        const tapered = base * edge * edge;
        baseDensity[index] = base;
        density[index] = tapered;
        const shell = radius * radius;
        if (index > 0) {
            const previousRadius = radiusStep * (index - 1);
            const previousShell = previousRadius * previousRadius;
            const previousBase = baseDensity[index - 1] * previousShell;
            const previousTapered = density[index - 1] * previousShell;
            baseIntegral += radiusStep * (previousBase + base * shell) * 0.5;
            taperedIntegral += radiusStep * (previousTapered + tapered * shell) * 0.5;
            cumulativeMass[index] = cumulativeMass[index - 1]
                + radiusStep * (previousTapered + tapered * shell) * 0.5;
        }
    }

    if (!(baseIntegral > 0) || !(taperedIntegral > 0)) {
        throw new Error('Einasto halo profile has no finite mass inside the field boundary.');
    }
    const analyticMassFraction = einastoMassFraction(outerRadius, scaleRadius, alpha);
    const representedMassFraction = analyticMassFraction * taperedIntegral / baseIntegral;
    for (let index = 1; index <= steps; index++) {
        cumulativeMass[index] /= taperedIntegral;
    }

    return {
        alpha,
        scaleRadius,
        outerRadius,
        steps,
        radiusStep,
        density,
        cumulativeMass,
        representedMassFraction,
        densityAt(radius) {
            return interpolate(density, steps, radius, outerRadius);
        },
        massFractionWithin(radius) {
            return representedMassFraction * interpolate(cumulativeMass, steps, radius, outerRadius);
        }
    };
}

export function sampleCausalHaloRadius(profile, random = Math.random) {
    const target = random();
    if (!Number.isFinite(target) || target < 0 || target >= 1) {
        throw new RangeError(`Random sample must be in [0, 1): ${target}`);
    }
    let low = 0;
    let high = profile.steps;
    while (low < high) {
        const middle = Math.floor((low + high) / 2);
        if (profile.cumulativeMass[middle] < target) low = middle + 1;
        else high = middle;
    }
    return profile.radiusStep * low;
}

export function createCausalEddingtonSampler(profile, {
    gravitationalConstant,
    haloMass,
    centralMass,
    stellarMass,
    diskScaleLength,
    softening,
    lightSpeed
}) {
    if (![gravitationalConstant, haloMass, centralMass, stellarMass, diskScaleLength, softening, lightSpeed]
        .every(Number.isFinite)
        || gravitationalConstant < 0 || haloMass < 0 || centralMass < 0
        || stellarMass < 0 || diskScaleLength <= 0 || softening < 0 || lightSpeed <= 0) {
        throw new RangeError('Invalid mass, gravity, softening, or disk scale for the Eddington sampler.');
    }

    const { steps, outerRadius, radiusStep } = profile;
    const acceleration = new Float64Array(steps + 1);
    const relativePotential = new Float64Array(steps + 1);
    for (let index = 0; index <= steps; index++) {
        const radius = radiusStep * index;
        if (radius === 0) {
            acceleration[index] = gravitationalConstant * stellarMass / (2 * diskScaleLength ** 2);
            continue;
        }
        const diskFraction = 1 - (1 + radius / diskScaleLength)
            * Math.exp(-radius / diskScaleLength);
        const enclosedMass = haloMass * profile.massFractionWithin(radius) + stellarMass * diskFraction;
        const centralAcceleration = centralMass * radius / (radius * radius + softening * softening) ** 1.5;
        acceleration[index] = gravitationalConstant
            * (enclosedMass / (radius * radius) + centralAcceleration);
    }

    relativePotential[steps] = 0;
    for (let index = steps - 1; index >= 0; index--) {
        relativePotential[index] = relativePotential[index + 1]
            + 0.5 * radiusStep * (acceleration[index] + acceleration[index + 1]);
    }
    const maximumPotential = relativePotential[0];
    if (!(maximumPotential > 0) || Math.sqrt(2 * maximumPotential) >= lightSpeed) {
        throw new RangeError('The truncated halo escape speed must remain below the speed of light.');
    }

    const densityAtPotential = (potential) => {
        if (potential <= 0) return 0;
        if (potential >= maximumPotential) return profile.density[0];
        let low = 0;
        let high = steps;
        while (low < high) {
            const middle = Math.floor((low + high) / 2);
            if (relativePotential[middle] > potential) low = middle + 1;
            else high = middle;
        }
        const lower = Math.max(0, low - 1);
        const upper = Math.min(steps, low);
        const width = relativePotential[upper] - relativePotential[lower];
        const fraction = width === 0 ? 0
            : (potential - relativePotential[lower]) / width;
        return profile.density[lower]
            + fraction * (profile.density[upper] - profile.density[lower]);
    };

    const energyStep = maximumPotential / (EDDINGTON_ENERGY_STEPS - 1);
    const energy = new Float64Array(EDDINGTON_ENERGY_STEPS);
    const density = new Float64Array(EDDINGTON_ENERGY_STEPS);
    const secondDerivative = new Float64Array(EDDINGTON_ENERGY_STEPS);
    for (let index = 0; index < EDDINGTON_ENERGY_STEPS; index++) {
        energy[index] = index * energyStep;
        density[index] = densityAtPotential(energy[index]);
    }
    for (let index = 1; index < EDDINGTON_ENERGY_STEPS - 1; index++) {
        secondDerivative[index] = (
            density[index + 1] - 2 * density[index] + density[index - 1]
        ) / (energyStep * energyStep);
    }
    secondDerivative[0] = secondDerivative[1];
    secondDerivative[EDDINGTON_ENERGY_STEPS - 1] = secondDerivative[EDDINGTON_ENERGY_STEPS - 2];

    const interpolateEnergyField = (field, value) => {
        const coordinate = Math.max(0, Math.min(EDDINGTON_ENERGY_STEPS - 1, value / energyStep));
        const lower = Math.floor(coordinate);
        const upper = Math.min(lower + 1, EDDINGTON_ENERGY_STEPS - 1);
        const fraction = coordinate - lower;
        return field[lower] + fraction * (field[upper] - field[lower]);
    };

    const distribution = new Float64Array(EDDINGTON_ENERGY_STEPS);
    let maximumDistribution = 0;
    for (let index = 1; index < EDDINGTON_ENERGY_STEPS; index++) {
        const bindingEnergy = energy[index];
        const maximumU = Math.sqrt(bindingEnergy);
        const uStep = maximumU / EDDINGTON_INTEGRATION_STEPS;
        let integral = interpolateEnergyField(secondDerivative, bindingEnergy)
            + interpolateEnergyField(secondDerivative, 0);
        for (let sample = 1; sample < EDDINGTON_INTEGRATION_STEPS; sample++) {
            const u = sample * uStep;
            integral += (sample % 2 === 0 ? 2 : 4)
                * interpolateEnergyField(secondDerivative, bindingEnergy - u * u);
        }
        integral *= 2 * uStep / 3;
        distribution[index] = integral / (Math.sqrt(8) * Math.PI ** 2);
        maximumDistribution = Math.max(maximumDistribution, distribution[index]);
    }

    let minimumRawDistribution = 0;
    for (let index = 1; index < distribution.length; index++) {
        minimumRawDistribution = Math.min(minimumRawDistribution, distribution[index]);
    }
    if (minimumRawDistribution < -Math.max(maximumDistribution, 1e-30) * 1e-5) {
        throw new RangeError(
            `Isotropic Eddington inversion produced a negative distribution function: ${minimumRawDistribution}.`
        );
    }
    let minimumDistribution = Infinity;
    for (let index = 0; index < distribution.length; index++) {
        distribution[index] = Math.max(0, distribution[index]);
        minimumDistribution = Math.min(minimumDistribution, distribution[index]);
    }

    const densityFromDistribution = (potential) => {
        if (!(potential > 0)) return 0;
        const maximumSpeed = Math.sqrt(2 * potential);
        const speedStep = maximumSpeed / EDDINGTON_INTEGRATION_STEPS;
        let integral = 0;
        for (let sample = 0; sample <= EDDINGTON_INTEGRATION_STEPS; sample++) {
            const speed = sample * speedStep;
            const bindingEnergy = potential - 0.5 * speed * speed;
            const value = interpolateEnergyField(distribution, bindingEnergy) * speed * speed;
            integral += (sample === 0 || sample === EDDINGTON_INTEGRATION_STEPS
                ? 1
                : sample % 2 === 0 ? 2 : 4) * value;
        }
        return 4 * Math.PI * speedStep * integral / 3;
    };

    let maximumDensityRelativeError = 0;
    for (let sample = 1; sample <= 24; sample++) {
        const radius = outerRadius * sample / 32;
        const radiusIndex = Math.min(steps, Math.round(radius / radiusStep));
        const referenceDensity = profile.density[radiusIndex];
        if (referenceDensity < profile.density[0] * 1e-7) continue;
        const potential = interpolate(relativePotential, steps, radius, outerRadius);
        const recoveredDensity = densityFromDistribution(potential);
        maximumDensityRelativeError = Math.max(
            maximumDensityRelativeError,
            Math.abs(recoveredDensity - referenceDensity) / referenceDensity
        );
    }
    if (maximumDensityRelativeError > 0.08) {
        throw new RangeError(
            `Eddington distribution failed density recovery: relative error ${maximumDensityRelativeError}.`
        );
    }

    return {
        distribution,
        energy,
        maximumPotential,
        maximumDensityRelativeError,
        minimumDistribution,
        minimumRawDistribution,
        potentialAt(radius) {
            return interpolate(relativePotential, steps, radius, outerRadius);
        }
    };
}

export function sampleEddingtonSpeed(sampler, radius, random = Math.random) {
    const targetSample = random();
    if (!Number.isFinite(targetSample) || targetSample < 0 || targetSample >= 1) {
        throw new RangeError(`Random sample must be in [0, 1): ${targetSample}`);
    }
    const potential = sampler.potentialAt(radius);
    const maximumSpeed = Math.sqrt(2 * potential);
    const speedStep = maximumSpeed / SPEED_CDF_STEPS;
    const speeds = new Float64Array(SPEED_CDF_STEPS + 1);
    const probabilities = new Float64Array(SPEED_CDF_STEPS + 1);
    const cumulative = new Float64Array(SPEED_CDF_STEPS + 1);
    for (let index = 0; index <= SPEED_CDF_STEPS; index++) {
        const speed = speedStep * index;
        const bindingEnergy = potential - 0.5 * speed * speed;
        const distribution = interpolate(
            sampler.distribution,
            sampler.distribution.length - 1,
            bindingEnergy,
            sampler.maximumPotential
        );
        speeds[index] = speed;
        probabilities[index] = speed * speed * distribution;
        if (index > 0) {
            cumulative[index] = cumulative[index - 1]
                + 0.5 * speedStep * (probabilities[index - 1] + probabilities[index]);
        }
    }
    const total = cumulative[SPEED_CDF_STEPS];
    if (!(total > 0)) throw new Error('Eddington speed distribution has zero probability at the sampled radius.');

    const target = targetSample * total;
    let low = 0;
    let high = SPEED_CDF_STEPS;
    while (low < high) {
        const middle = Math.floor((low + high) / 2);
        if (cumulative[middle] < target) low = middle + 1;
        else high = middle;
    }
    const lower = Math.max(0, low - 1);
    const intervalMass = cumulative[low] - cumulative[lower];
    const fraction = intervalMass > 0 ? (target - cumulative[lower]) / intervalMass : 0;
    return speeds[lower] + fraction * (speeds[low] - speeds[lower]);
}

function randomUnitVector() {
    const z = Math.random() * 2 - 1;
    const angle = Math.random() * Math.PI * 2;
    const planar = Math.sqrt(Math.max(0, 1 - z * z));
    return [planar * Math.cos(angle), z, planar * Math.sin(angle)];
}

export function seedCausalEinastoHalo({
    positionData,
    velocityData,
    masses,
    startIndex,
    center,
    galaxyIndex,
    haloParticleCount,
    diskParticleCount,
    controller,
    profile,
    gravitationalConstant,
    lightSpeed
}) {
    if (haloParticleCount === 0) return { nextIndex: startIndex, particleMass: 0 };
    const haloMass = controller.haloMassFactor * diskParticleCount;
    const representedHaloMass = haloMass * profile.representedMassFraction;
    const particleMass = representedHaloMass / haloParticleCount;
    const diskScaleLength = controller.radius / (2 * Math.max(controller.middleVelocity, 0.25));
    const sampler = createCausalEddingtonSampler(profile, {
        gravitationalConstant,
        haloMass,
        centralMass: controller.blackHoleForce,
        stellarMass: diskParticleCount,
        diskScaleLength,
        softening: controller.softening,
        lightSpeed
    });

    for (let haloIndex = 0; haloIndex < haloParticleCount; haloIndex++) {
        const index = startIndex + haloIndex;
        const radius = sampleCausalHaloRadius(profile);
        const direction = randomUnitVector();
        const speed = sampleEddingtonSpeed(sampler, radius);
        if (!(speed < lightSpeed)) {
            throw new RangeError('Eddington halo particle speed must remain below the speed of light.');
        }
        const velocityDirection = randomUnitVector();
        const velocity = velocityDirection.map((component) => component * speed);
        const positionOffset = index * 4;
        const velocityOffset = index * 3;

        positionData[positionOffset] = center[0] + radius * direction[0];
        positionData[positionOffset + 1] = center[1] + radius * direction[1];
        positionData[positionOffset + 2] = center[2] + radius * direction[2];
        positionData[positionOffset + 3] = 3 + galaxyIndex;
        velocityData[velocityOffset] = velocity[0];
        velocityData[velocityOffset + 1] = velocity[1];
        velocityData[velocityOffset + 2] = velocity[2];
        masses[index] = particleMass;
    }

    return {
        nextIndex: startIndex + haloParticleCount,
        particleMass,
        maximumDensityRelativeError: sampler.maximumDensityRelativeError,
        minimumDistribution: sampler.minimumDistribution,
        minimumRawDistribution: sampler.minimumRawDistribution
    };
}

export const CAUSAL_HALO_PARTICLE_FRACTION = HALO_PARTICLE_FRACTION;
export const MIN_CAUSAL_HALO_PARTICLES_PER_GALAXY = MIN_HALO_PARTICLES_PER_GALAXY;
export const CAUSAL_HALO_SCALE_RADIUS_FACTOR = HALO_RS_FACTOR;

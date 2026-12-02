import {
    CAUSAL_GAS_ADIABATIC_INDEX,
    CAUSAL_GAS_DEFAULT_FRACTION,
    CAUSAL_GAS_INITIAL_SOUND_SPEED_FRACTION,
    CAUSAL_GAS_SMOOTHING_LENGTH_FACTOR,
    HALO_RMAX_FACTOR,
    SIMULATION_TYPE
} from '../config/constants.js';
import { lightSpeedUnitsPerMyr, simulationMyrPerPhysicsStep } from '../config/units.js';
import { seedGalaxy, seedGalaxyCollision } from '../physics/seed.js';
import { createParticleMetadataData, createParticleStateData } from './particleMetadata.js';
import {
    CAUSAL_HALO_PARTICLE_FRACTION,
    MIN_CAUSAL_HALO_PARTICLES_PER_GALAXY,
    CAUSAL_HALO_SCALE_RADIUS_FACTOR,
    createCausalEinastoProfile,
    seedCausalEinastoHalo
} from '../physics/causalHalo.js';
import { LinearizedGravityGrid } from '../physics/linearizedGravity.js';

export const MAX_CAUSAL_PARTICLES = 512;
const FIELD_GRID_SIZE = 7;
const MAX_HISTORY_COURANT = 0.4;
const MAX_SUBSTEPS_PER_FRAME = 128;

/**
 * Causal reference for one galaxy or two-galaxy encounters, with collisionless
 * stars/halos and optional ideal-gas SPH particles. It manages stress-energy
 * history and GPU source/particle backends. The CPU reference is collisionless;
 * the optional SPH gas path requires the GPU backend.
 */
export class CausalGravitySimulation {
    constructor(controller, {
        gridSize,
        maxSubsteps = MAX_SUBSTEPS_PER_FRAME,
        metricBackend = null
    } = {}) {
        const simulationType = Number(controller.typeOfSimulation);
        if (simulationType !== SIMULATION_TYPE.GALAXY
            && simulationType !== SIMULATION_TYPE.GALAXY_COLLISION) {
            throw new RangeError('Causal reference mode supports galaxy and collision modes only.');
        }
        if (!Number.isInteger(controller.numberOfStars)
            || controller.numberOfStars < 4
            || controller.numberOfStars > MAX_CAUSAL_PARTICLES) {
            throw new RangeError(`Causal reference mode requires 4-${MAX_CAUSAL_PARTICLES} particles.`);
        }
        const textureSize = Math.ceil(Math.sqrt(controller.numberOfStars));
        if (!Number.isInteger(maxSubsteps) || maxSubsteps < 1) {
            throw new RangeError(`Invalid maximum causal substep count: ${maxSubsteps}`);
        }
        const fieldGridSize = gridSize === undefined
            ? simulationType === SIMULATION_TYPE.GALAXY_COLLISION ? 9 : FIELD_GRID_SIZE
            : gridSize;

        this.controller = controller;
        this.simulationType = simulationType;
        this.particleCount = controller.numberOfStars;
        this.textureSize = textureSize;
        const particleCapacity = textureSize * textureSize;
        this.maxSubsteps = maxSubsteps;
        this.lightSpeed = lightSpeedUnitsPerMyr(simulationType);
        this.positionData = new Float32Array(particleCapacity * 4);
        this.velocityData = new Float32Array(particleCapacity * 4);
        this.velocities = new Float64Array(this.particleCount * 3);
        this.masses = new Float64Array(this.particleCount);

        const initialStepMyr = simulationMyrPerPhysicsStep(controller.timeStep, simulationType);
        if (!(initialStepMyr > 0)) throw new RangeError('Causal reference time step must be positive.');
        const galaxyCount = simulationType === SIMULATION_TYPE.GALAXY_COLLISION ? 2 : 1;
        const haloParticlesPerGalaxy = controller.haloMassFactor > 0
            ? Math.floor(Math.floor(this.particleCount * CAUSAL_HALO_PARTICLE_FRACTION) / galaxyCount)
            : 0;
        this.haloParticleCountPerGalaxy = haloParticlesPerGalaxy
            >= MIN_CAUSAL_HALO_PARTICLES_PER_GALAXY ? haloParticlesPerGalaxy : 0;
        this.darkMatterParticleCount = this.haloParticleCountPerGalaxy * galaxyCount;
        const domainRadius = simulationType === SIMULATION_TYPE.GALAXY_COLLISION
            ? controller.radius * 5.5
            : controller.radius * 2;
        this.outerRadius = Math.max(domainRadius, controller.softening * 8);
        const expectedCenterExtent = simulationType === SIMULATION_TYPE.GALAXY_COLLISION
            ? controller.radius * 3
            : 0;
        this.haloOuterRadius = 0;
        this.haloMassFraction = 0;
        this.haloParticleMasses = [];
        this.haloDistributionDiagnostics = [];
        this.haloProfile = null;
        this.gasEnabled = Boolean(controller.causalGasEnabled);
        this.gasAdiabaticIndex = CAUSAL_GAS_ADIABATIC_INDEX;
        if (this.gasEnabled && (!Number.isFinite(controller.gasFraction)
            || controller.gasFraction < 0 || controller.gasFraction > 1)) {
            throw new RangeError(`Causal gas fraction must lie in [0, 1]: ${controller.gasFraction}`);
        }
        if (this.darkMatterParticleCount > 0) {
            this.haloOuterRadius = Math.min(
                controller.radius * HALO_RMAX_FACTOR,
                (this.outerRadius - expectedCenterExtent) * 0.8
            );
            if (!(this.haloOuterRadius > 0)) {
                throw new RangeError('Causal field has no room for the configured dynamic halo.');
            }
            this.haloProfile = createCausalEinastoProfile(this.haloOuterRadius, {
                scaleRadius: controller.radius * CAUSAL_HALO_SCALE_RADIUS_FACTOR
            });
            this.haloMassFraction = this.haloProfile.representedMassFraction;
        }
        const baryonParticleCount = this.particleCount - this.darkMatterParticleCount;
        const seededPosition = { image: { data: new Float32Array(baryonParticleCount * 4) } };
        const seededVelocity = { image: { data: new Float32Array(baryonParticleCount * 4) } };
        const seedController = {
            ...controller,
            gasFraction: this.gasEnabled ? controller.gasFraction : 0,
            haloMassFactor: this.darkMatterParticleCount > 0 ? controller.haloMassFactor : 0,
            interactionRate: 1,
            velocityDispersion: controller.velocityDispersion ?? 0,
            causalHaloProfile: this.haloProfile
        };
        if (simulationType === SIMULATION_TYPE.GALAXY_COLLISION) {
            seedGalaxyCollision(seededPosition, seededVelocity, seedController);
        } else {
            seedGalaxy(seededPosition, seededVelocity, seedController);
        }

        const centerCountA = simulationType === SIMULATION_TYPE.GALAXY_COLLISION
            ? Math.ceil(baryonParticleCount / 2)
            : baryonParticleCount;
        const baryonCounts = simulationType === SIMULATION_TYPE.GALAXY_COLLISION
            ? [centerCountA, baryonParticleCount - centerCountA]
            : [baryonParticleCount];
        const centers = [];
        const gasInternalEnergies = new Float64Array(baryonParticleCount);
        let maximumGasInternalEnergy = 0;
        this.gasParticleCount = 0;
        for (let i = 0; i < baryonParticleCount; i++) {
            const offset = i * 4;
            const velocityOffset = i * 3;
            this.positionData.set(seededPosition.image.data.subarray(offset, offset + 4), offset);
            this.velocities[velocityOffset] = seededVelocity.image.data[offset] / (30 * initialStepMyr);
            this.velocities[velocityOffset + 1] = seededVelocity.image.data[offset + 1] / (30 * initialStepMyr);
            this.velocities[velocityOffset + 2] = seededVelocity.image.data[offset + 2] / (30 * initialStepMyr);
            this.velocityData[offset] = this.velocities[velocityOffset];
            this.velocityData[offset + 1] = this.velocities[velocityOffset + 1];
            this.velocityData[offset + 2] = this.velocities[velocityOffset + 2];
            this.masses[i] = this.positionData[offset + 3] === 2
                ? controller.blackHoleForce
                : 1;
            if (this.positionData[offset + 3] > 0.5 && this.positionData[offset + 3] < 1.5) {
                this.gasParticleCount++;
                const speed = Math.hypot(
                    this.velocities[velocityOffset],
                    this.velocities[velocityOffset + 1],
                    this.velocities[velocityOffset + 2]
                );
                const soundSpeed = CAUSAL_GAS_INITIAL_SOUND_SPEED_FRACTION * speed;
                const specificEnergy = soundSpeed * soundSpeed
                    / (CAUSAL_GAS_ADIABATIC_INDEX * (CAUSAL_GAS_ADIABATIC_INDEX - 1));
                gasInternalEnergies[i] = specificEnergy;
                maximumGasInternalEnergy = Math.max(maximumGasInternalEnergy, specificEnergy);
            }
            if (this.positionData[offset + 3] === 2) {
                centers.push([
                    this.positionData[offset],
                    this.positionData[offset + 1],
                    this.positionData[offset + 2]
                ]);
            }
        }
        if (centers.length !== galaxyCount) {
            throw new Error(`Causal initial conditions require ${galaxyCount} galaxy centers; found ${centers.length}.`);
        }
        this.gasEnergyScale = this.gasParticleCount > 0
            ? Math.max(maximumGasInternalEnergy * 1e4, 1e-12)
            : 1;
        this.gasSmoothingLength = Math.max(
            controller.radius * CAUSAL_GAS_SMOOTHING_LENGTH_FACTOR,
            controller.softening
        );
        for (let particle = 0; particle < baryonParticleCount; particle++) {
            const offset = particle * 4;
            if (this.positionData[offset + 3] > 0.5 && this.positionData[offset + 3] < 1.5) {
                this.positionData[offset + 3] = 1 + gasInternalEnergies[particle] / this.gasEnergyScale;
            }
        }

        if (this.darkMatterParticleCount > 0) {
            for (let galaxy = 0; galaxy < galaxyCount; galaxy++) {
                const diskParticleCount = baryonCounts[galaxy] - 1;
                const startIndex = baryonParticleCount + galaxy * this.haloParticleCountPerGalaxy;
                const seededHalo = seedCausalEinastoHalo({
                    positionData: this.positionData,
                    velocityData: this.velocities,
                    masses: this.masses,
                    startIndex,
                    center: centers[galaxy],
                    galaxyIndex: galaxy,
                    haloParticleCount: this.haloParticleCountPerGalaxy,
                    diskParticleCount,
                    controller,
                    profile: this.haloProfile,
                    gravitationalConstant: this._effectiveGravitationalConstant(initialStepMyr),
                    lightSpeed: this.lightSpeed
                });
                this.haloParticleMasses.push(seededHalo.particleMass);
                this.haloDistributionDiagnostics.push({
                    maximumDensityRelativeError: seededHalo.maximumDensityRelativeError,
                    minimumDistribution: seededHalo.minimumDistribution,
                    minimumRawDistribution: seededHalo.minimumRawDistribution
                });
            }
            for (let i = baryonParticleCount; i < this.particleCount; i++) {
                const offset = i * 4;
                const velocityOffset = i * 3;
                this.positionData[offset + 3] = 3 + Math.floor(
                    (i - baryonParticleCount) / this.haloParticleCountPerGalaxy
                );
                this.velocityData[offset] = this.velocities[velocityOffset];
                this.velocityData[offset + 1] = this.velocities[velocityOffset + 1];
                this.velocityData[offset + 2] = this.velocities[velocityOffset + 2];
            }
        }

        this.particleMetadataData = createParticleMetadataData(
            this.positionData,
            controller.blackHoleForce
        );
        this.particleStateData = createParticleStateData(this.positionData);
        for (let particle = this.particleCount; particle < particleCapacity; particle++) {
            this.particleMetadataData[particle * 4 + 3] = 0;
        }
        for (let particle = 0; particle < this.particleCount; particle++) {
            const offset = particle * 4;
            this.particleMetadataData[offset + 1] = this.masses[particle];
            if (this.gasEnabled && this.positionData[offset + 3] > 0.5
                && this.positionData[offset + 3] < 1.5) {
                this.particleStateData[offset + 1] = Math.max(
                    (this.positionData[offset + 3] - 1) * this.gasEnergyScale,
                    0
                ) * this.masses[particle];
            }
        }

        this.cellSizeUnits = 2 * this.outerRadius / (fieldGridSize - 1);
        this.grid = new LinearizedGravityGrid({
            size: fieldGridSize,
            cellSizeUnits: this.cellSizeUnits,
            deltaMyr: Math.min(initialStepMyr, MAX_HISTORY_COURANT * this.cellSizeUnits / this.lightSpeed),
            lightSpeedUnitsPerMyr: this.lightSpeed,
            gravitationalConstant: this._effectiveGravitationalConstant(initialStepMyr),
            origin: [-this.outerRadius, -this.outerRadius, -this.outerRadius],
            boundaryLayers: 0
        });
        this.grid.softeningUnits = Math.max(controller.softening, 1e-6);
        this.metricBackend = metricBackend;
        this.particleBackend = null;
        this.cpuParticleStateCurrent = true;
        this.simulatedMyr = 0;
        this.radiatedEnergy = 0;
        this.lastStepMyr = 0;
        this.lastSubstepCount = 0;
        this.lastMetricMaximum = 0;
        this._recordSource(0, true);
    }

    _effectiveGravitationalConstant(physicsStepMyr) {
        const { gravity, timeStep } = this.controller;
        return gravity * timeStep / (30 * physicsStepMyr * physicsStepMyr);
    }

    _particles() {
        if (!this.cpuParticleStateCurrent) {
            throw new Error('CPU particle state is stale; use the GPU particle textures or restart the simulation.');
        }
        const particles = new Array(this.particleCount);
        for (let i = 0; i < this.particleCount; i++) {
            const offset = i * 4;
            const velocityOffset = i * 3;
            particles[i] = {
                mass: this.masses[i],
                position: [
                    this.positionData[offset],
                    this.positionData[offset + 1],
                    this.positionData[offset + 2]
                ],
                velocity: [
                    this.velocities[velocityOffset],
                    this.velocities[velocityOffset + 1],
                    this.velocities[velocityOffset + 2]
                ]
            };
        }
        return particles;
    }

    _recordSource(timeMyr, staticPast = false) {
        if (this.particleBackend) {
            if (!this.metricBackend) {
                throw new Error('GPU source deposition requires a GPU metric history backend.');
            }
            const sourceTextures = this.particleBackend.depositStressEnergy(this.grid, this);
            this.metricBackend.recordSourceSnapshot(timeMyr, sourceTextures, { staticPast });
            this.grid.staticPrehistory = this.metricBackend.staticPrehistory;
            return;
        }
        this.grid.depositParticles(this._particles());
        this.grid.recordStressEnergySnapshot(timeMyr, this.grid.stressEnergy, { staticPast });
    }

    resetSourceHistoryFromParticleBackend() {
        if (!this.particleBackend || !this.metricBackend) {
            throw new Error('GPU particle and metric backends are required to reset source history.');
        }
        this.grid.clearStressEnergyHistory();
        this.metricBackend.clearHistory();
        this._recordSource(0, true);
    }

    syncController(controller) {
        if (Number(controller.typeOfSimulation) !== this.simulationType
            || controller.numberOfStars !== this.particleCount) {
            throw new RangeError('Changing causal simulation type or particle count requires a restart.');
        }
        this.controller = controller;
        this.grid.softeningUnits = Math.max(controller.softening, 1e-6);
    }

    setMetricBackend(metricBackend) {
        this.metricBackend = metricBackend;
    }

    setParticleBackend(particleBackend) {
        if (!particleBackend && this.particleBackend && !this.cpuParticleStateCurrent) {
            throw new Error('Cannot switch to CPU particles after GPU-only particle updates; restart the simulation.');
        }
        this.particleBackend = particleBackend;
    }

    recordRadiatedEnergy(energy) {
        if (!Number.isFinite(energy) || energy < 0) {
            throw new RangeError(`Escaped radiated energy must be finite and non-negative: ${energy}`);
        }
        this.radiatedEnergy += energy;
    }

    dispose() {
        this.metricBackend?.dispose();
        this.particleBackend?.dispose();
    }

    step() {
        const totalStepMyr = simulationMyrPerPhysicsStep(this.controller.timeStep, this.simulationType);
        if (totalStepMyr === 0) {
            this.lastStepMyr = 0;
            this.lastSubstepCount = 0;
            return false;
        }
        if (this.gasEnabled && !this.particleBackend) {
            throw new Error('Conservative causal gas SPH requires the GPU particle backend.');
        }
        if (!(totalStepMyr > 0)) throw new RangeError('Causal reference time step must be positive.');
        if (Boolean(this.metricBackend) !== Boolean(this.particleBackend)) {
            throw new Error('GPU metric and particle backends must be configured together.');
        }
        const maxStepMyr = MAX_HISTORY_COURANT * this.cellSizeUnits / this.lightSpeed;
        const substeps = Math.max(1, Math.ceil(totalStepMyr / maxStepMyr));
        if (substeps > this.maxSubsteps) {
            throw new RangeError(
                `Causal reference needs ${substeps} substeps per frame; limit is ${this.maxSubsteps}. Lower the simulation speed.`
            );
        }

        const deltaMyr = totalStepMyr / substeps;
        this.grid.deltaMyr = deltaMyr;
        this.grid.courantNumber = this.lightSpeed * deltaMyr / this.cellSizeUnits;
        this.grid.gravitationalConstant = this._effectiveGravitationalConstant(totalStepMyr);
        this.lastStepMyr = totalStepMyr;
        this.lastSubstepCount = substeps;

        for (let substep = 0; substep < substeps; substep++) {
            const nextTime = this.simulatedMyr + deltaMyr;
            if (this.metricBackend) {
                this.metricBackend.evaluate(nextTime, this.grid);
                this.lastMetricMaximum = null;
            } else {
                this.grid.evaluateRetardedMetric(nextTime, {
                    softeningUnits: this.controller.softening
                });
                this.lastMetricMaximum = 0;
                for (const component of this.grid.current) {
                    for (let cell = 0; cell < component.length; cell++) {
                        this.lastMetricMaximum = Math.max(this.lastMetricMaximum, Math.abs(component[cell]));
                    }
                }
            }

            if (this.particleBackend) {
                this.particleBackend.step(deltaMyr, this.metricBackend, this.controller);
                this.cpuParticleStateCurrent = false;
            } else {
                for (let i = 0; i < this.particleCount; i++) {
                    const offset = i * 4;
                    const velocityOffset = i * 3;
                    const position = [
                        this.positionData[offset],
                        this.positionData[offset + 1],
                        this.positionData[offset + 2]
                    ];
                    const velocity = [
                        this.velocities[velocityOffset],
                        this.velocities[velocityOffset + 1],
                        this.velocities[velocityOffset + 2]
                    ];
                    const acceleration = this.grid.geodesicAcceleration(position, velocity);
                    for (let axis = 0; axis < 3; axis++) {
                        velocity[axis] += acceleration[axis] * deltaMyr;
                        position[axis] += velocity[axis] * deltaMyr;
                        this.velocities[velocityOffset + axis] = velocity[axis];
                        this.positionData[offset + axis] = position[axis];
                    }
                    this.velocityData[offset + 3] = Math.min(
                        Math.hypot(...acceleration),
                        this.controller.maxAccelerationColor
                    );
                }
            }

            this.simulatedMyr = nextTime;
            const domainDiagonal = Math.sqrt(3) * 2 * this.outerRadius;
            const historyCutoff = this.simulatedMyr - domainDiagonal / this.lightSpeed - 2 * deltaMyr;
            if (this.metricBackend) {
                this.metricBackend.pruneHistoryBefore(historyCutoff);
            } else {
                this.grid.pruneStressEnergyHistoryBefore(historyCutoff);
            }
            this._recordSource(this.simulatedMyr);
        }
        return true;
    }
}

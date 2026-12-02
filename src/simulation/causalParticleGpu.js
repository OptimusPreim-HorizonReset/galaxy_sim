import * as THREE from 'three';
import { GPUComputationRenderer } from 'three/examples/jsm/misc/GPUComputationRenderer.js';
import causalPositionShader from '../shaders/causalPosition.glsl?raw';
import causalGasDensityShader from '../shaders/causalGasDensity.glsl?raw';
import causalMomentAuditShader from '../shaders/causalMomentAudit.glsl?raw';
import causalSourceGroupShader from '../shaders/causalSourceGroup.glsl?raw';
import causalVelocityShader from '../shaders/causalVelocity.glsl?raw';
import { disposeGpuComputation } from './gpuComputationCleanup.js';
import { createParticleMetadataTexture } from './particleMetadata.js';

const SOURCE_AUDIT_INTERVAL = 64;

/**
 * GPGPU source deposition and weak-field geodesic integration for the causal
 * reference. Particle state and deposited stress-energy remain GPU-resident.
 */
export class CausalParticleGPU {
    constructor(renderer, simulation) {
        this.renderer = renderer;
        this.simulation = simulation;
        this.textureSize = simulation.textureSize;
        this.particleMetadataTexture = createParticleMetadataTexture(
            simulation.particleMetadataData,
            this.textureSize
        );
        this.gpuCompute = new GPUComputationRenderer(this.textureSize, this.textureSize, renderer);

        const positionInitial = this.gpuCompute.createTexture();
        positionInitial.image.data.set(simulation.positionData);
        const velocityInitial = this.gpuCompute.createTexture();
        for (let i = 0; i < simulation.particleCount; i++) {
            const offset = i * 4;
            const velocityOffset = i * 3;
            velocityInitial.image.data[offset] = simulation.velocities[velocityOffset];
            velocityInitial.image.data[offset + 1] = simulation.velocities[velocityOffset + 1];
            velocityInitial.image.data[offset + 2] = simulation.velocities[velocityOffset + 2];
            velocityInitial.image.data[offset + 3] = 0;
        }

        this.velocityVariable = this.gpuCompute.addVariable(
            'textureVelocity',
            causalVelocityShader,
            velocityInitial
        );
        this.positionVariable = this.gpuCompute.addVariable(
            'texturePosition',
            causalPositionShader,
            positionInitial
        );
        this.velocityVariable.material.extensions.shaderTextureLOD = true;
        this.positionVariable.material.extensions.shaderTextureLOD = true;
        this.gpuCompute.setVariableDependencies(this.velocityVariable, [
            this.positionVariable,
            this.velocityVariable
        ]);
        this.gpuCompute.setVariableDependencies(this.positionVariable, [
            this.positionVariable,
            this.velocityVariable
        ]);

        const uniforms = this.velocityVariable.material.uniforms;
        uniforms.uMetricNow0 = { value: null };
        uniforms.uMetricNow1 = { value: null };
        uniforms.uMetricNow2 = { value: null };
        uniforms.uMetricPrevious0 = { value: null };
        uniforms.uMetricPrevious1 = { value: null };
        uniforms.uMetricPrevious2 = { value: null };
        uniforms.uDeltaMyr = { value: 0 };
        uniforms.uLightSpeed = { value: simulation.lightSpeed };
        uniforms.uGridSize = { value: simulation.grid.size };
        uniforms.uGridCellSize = { value: simulation.grid.cellSizeUnits };
        uniforms.uMaxAccelerationColor = { value: simulation.controller.maxAccelerationColor };
        uniforms.uGasDensity = { value: null };
        uniforms.uGasEnabled = { value: simulation.gasEnabled ? 1 : 0 };
        uniforms.uGasEnergyScale = { value: simulation.gasEnergyScale };
        uniforms.uGasAdiabaticIndex = { value: simulation.gasAdiabaticIndex };
        uniforms.uGasSmoothingLength = { value: simulation.gasSmoothingLength };
        uniforms.uGridOrigin = { value: new THREE.Vector3(...simulation.grid.origin) };
        uniforms.uParticleMetadata = { value: this.particleMetadataTexture };
        uniforms.uParticleCount = { value: simulation.particleCount };
        Object.assign(this.positionVariable.material.uniforms, {
            uDeltaMyr: { value: 0 },
            uGasEnabled: { value: simulation.gasEnabled ? 1 : 0 },
            uGasEnergyScale: { value: simulation.gasEnergyScale },
            uParticleMetadata: { value: this.particleMetadataTexture },
            uParticleCount: { value: simulation.particleCount }
        });

        const error = this.gpuCompute.init();
        if (error !== null) {
            this.dispose();
            throw new Error(`Failed to initialize causal particle GPU solver: ${error}`);
        }

        const grid = simulation.grid;
        this.gasDensityGpu = new GPUComputationRenderer(this.textureSize, this.textureSize, renderer);
        const gasDensityInitial = this.gasDensityGpu.createTexture();
        this.gasDensityVariable = this.gasDensityGpu.addVariable(
            'textureGasDensity',
            causalGasDensityShader,
            gasDensityInitial
        );
        this.gasDensityVariable.material.extensions.shaderTextureLOD = true;
        this.gasDensityGpu.setVariableDependencies(this.gasDensityVariable, []);
        Object.assign(this.gasDensityVariable.material.uniforms, {
            uParticlePosition: { value: null },
            uParticleCount: { value: simulation.particleCount },
            uParticleTextureSize: { value: simulation.textureSize },
            uSmoothingLength: { value: simulation.gasSmoothingLength },
            uParticleMetadata: { value: this.particleMetadataTexture }
        });
        const gasDensityError = this.gasDensityGpu.init();
        if (gasDensityError !== null) {
            this.dispose();
            throw new Error(`Failed to initialize causal SPH density solver: ${gasDensityError}`);
        }

        this.sourceGpu = new GPUComputationRenderer(grid.size, grid.size * grid.size, renderer);
        this.sourceVariables = [];
        for (let group = 0; group < 3; group++) {
            const initial = this.sourceGpu.createTexture();
            const variable = this.sourceGpu.addVariable(
                `causalStressEnergy${group}`,
                causalSourceGroupShader,
                initial
            );
            variable.material.extensions.shaderTextureLOD = true;
            this.sourceGpu.setVariableDependencies(variable, []);
            Object.assign(variable.material.uniforms, {
                uParticlePosition: { value: null },
                uParticleVelocity: { value: null },
                uParticleCount: { value: simulation.particleCount },
                uParticleTextureSize: { value: simulation.textureSize },
                uGridSize: { value: grid.size },
                uGridCellSize: { value: grid.cellSizeUnits },
                uCellVolume: { value: grid.cellSizeUnits ** 3 },
                uLightSpeed: { value: simulation.lightSpeed },
                uCentralMass: { value: simulation.masses[0] },
                uHaloMassA: { value: simulation.haloParticleMasses[0] ?? 0 },
                uHaloMassB: { value: simulation.haloParticleMasses[1] ?? 0 },
                uGasEnabled: { value: simulation.gasEnabled ? 1 : 0 },
                uGasEnergyScale: { value: simulation.gasEnergyScale },
                uGasAdiabaticIndex: { value: simulation.gasAdiabaticIndex },
                uParticleMetadata: { value: this.particleMetadataTexture },
                uSourceGroup: { value: group },
                uGridOrigin: { value: new THREE.Vector3(...grid.origin) }
            });
            this.sourceVariables.push(variable);
        }
        const sourceError = this.sourceGpu.init();
        if (sourceError !== null) {
            this.dispose();
            throw new Error(`Failed to initialize GPU stress-energy deposition: ${sourceError}`);
        }

        this.auditGpu = new GPUComputationRenderer(1, 1, renderer);
        const auditInitial = this.auditGpu.createTexture();
        this.auditVariable = this.auditGpu.addVariable(
            'causalMomentAudit',
            causalMomentAuditShader.replace('const int MAX_SOURCE_CELLS = 343;', `const int MAX_SOURCE_CELLS = ${grid.cellCount};`),
            auditInitial
        );
        this.auditVariable.material.extensions.shaderTextureLOD = true;
        this.auditGpu.setVariableDependencies(this.auditVariable, []);
        Object.assign(this.auditVariable.material.uniforms, {
            uSource0: { value: null },
            uParticlePosition: { value: null },
            uParticleVelocity: { value: null },
            uParticleCount: { value: simulation.particleCount },
            uParticleTextureSize: { value: simulation.textureSize },
            uGridSize: { value: grid.size },
            uCellCount: { value: grid.cellCount },
            uCellVolume: { value: grid.cellSizeUnits ** 3 },
            uLightSpeed: { value: simulation.lightSpeed },
            uCentralMass: { value: simulation.masses[0] },
            uHaloMassA: { value: simulation.haloParticleMasses[0] ?? 0 },
            uHaloMassB: { value: simulation.haloParticleMasses[1] ?? 0 },
            uGasEnabled: { value: simulation.gasEnabled ? 1 : 0 },
            uGasEnergyScale: { value: simulation.gasEnergyScale },
            uGasAdiabaticIndex: { value: simulation.gasAdiabaticIndex },
            uParticleMetadata: { value: this.particleMetadataTexture }
        });
        const auditError = this.auditGpu.init();
        if (auditError !== null) {
            this.dispose();
            throw new Error(`Failed to initialize GPU stress-energy conservation audit: ${auditError}`);
        }
        this.auditStepCount = 0;
        this.auditReadback = new Float32Array(4);
    }

    get positionTexture() {
        return this.gpuCompute.getCurrentRenderTarget(this.positionVariable).texture;
    }

    get velocityTexture() {
        return this.gpuCompute.getCurrentRenderTarget(this.velocityVariable).texture;
    }

    get gasDensityTexture() {
        return this.gasDensityGpu.getCurrentRenderTarget(this.gasDensityVariable).texture;
    }

    get gasDensityTarget() {
        return this.gasDensityGpu.getCurrentRenderTarget(this.gasDensityVariable);
    }

    step(deltaMyr, metricBackend, controller) {
        this.syncParticleCount();
        const currentIndex = this.gpuCompute.currentTextureIndex;
        const nextIndex = currentIndex === 0 ? 1 : 0;
        const positionCurrent = this.positionVariable.renderTargets[currentIndex];
        const velocityCurrent = this.velocityVariable.renderTargets[currentIndex];
        const positionNext = this.positionVariable.renderTargets[nextIndex];
        const velocityNext = this.velocityVariable.renderTargets[nextIndex];
        const metricCurrent = metricBackend.metricTextures('current');
        const metricPrevious = metricBackend.metricTextures('previous');
        const velocityUniforms = this.velocityVariable.material.uniforms;

        velocityUniforms.texturePosition.value = positionCurrent.texture;
        velocityUniforms.textureVelocity.value = velocityCurrent.texture;
        velocityUniforms.uMetricNow0.value = metricCurrent[0];
        velocityUniforms.uMetricNow1.value = metricCurrent[1];
        velocityUniforms.uMetricNow2.value = metricCurrent[2];
        velocityUniforms.uMetricPrevious0.value = metricPrevious[0];
        velocityUniforms.uMetricPrevious1.value = metricPrevious[1];
        velocityUniforms.uMetricPrevious2.value = metricPrevious[2];
        velocityUniforms.uDeltaMyr.value = deltaMyr;
        velocityUniforms.uMaxAccelerationColor.value = controller.maxAccelerationColor;
        velocityUniforms.uGasDensity.value = this.gasDensityTexture;
        velocityUniforms.uParticleMetadata.value = this.particleMetadataTexture;
        this.gpuCompute.doRenderTarget(this.velocityVariable.material, velocityNext);

        const positionUniforms = this.positionVariable.material.uniforms;
        positionUniforms.texturePosition.value = positionCurrent.texture;
        positionUniforms.textureVelocity.value = velocityNext.texture;
        positionUniforms.uParticleMetadata.value = this.particleMetadataTexture;
        positionUniforms.uDeltaMyr.value = deltaMyr;
        this.gpuCompute.doRenderTarget(this.positionVariable.material, positionNext);
        this.gpuCompute.currentTextureIndex = nextIndex;
    }

    depositStressEnergy(grid, simulation) {
        this.syncParticleCount();
        this.particleMetadataTexture.needsUpdate = true;
        const particlePosition = this.positionTexture;
        const particleVelocity = this.velocityTexture;
        const gasDensityUniforms = this.gasDensityVariable.material.uniforms;
        gasDensityUniforms.uParticlePosition.value = particlePosition;
        this.gasDensityGpu.compute();
        for (const variable of this.sourceVariables) {
            variable.material.uniforms.uParticlePosition.value = particlePosition;
            variable.material.uniforms.uParticleVelocity.value = particleVelocity;
            variable.material.uniforms.uParticleMetadata.value = this.particleMetadataTexture;
            variable.material.uniforms.uCentralMass.value = simulation.masses[0];
            variable.material.uniforms.uHaloMassA.value = simulation.haloParticleMasses[0] ?? 0;
            variable.material.uniforms.uHaloMassB.value = simulation.haloParticleMasses[1] ?? 0;
            variable.material.uniforms.uGridCellSize.value = grid.cellSizeUnits;
            variable.material.uniforms.uCellVolume.value = grid.cellSizeUnits ** 3;
            variable.material.uniforms.uGridOrigin.value.set(...grid.origin);
        }
        this.sourceGpu.compute();

        const auditUniforms = this.auditVariable.material.uniforms;
        auditUniforms.uSource0.value = this.sourceGpu
            .getCurrentRenderTarget(this.sourceVariables[0]).texture;
        auditUniforms.uParticlePosition.value = this.positionTexture;
        auditUniforms.uParticleVelocity.value = this.velocityTexture;
        auditUniforms.uParticleMetadata.value = this.particleMetadataTexture;
        auditUniforms.uCellVolume.value = grid.cellSizeUnits ** 3;
        auditUniforms.uCentralMass.value = simulation.masses[0];
        auditUniforms.uHaloMassA.value = simulation.haloParticleMasses[0] ?? 0;
        auditUniforms.uHaloMassB.value = simulation.haloParticleMasses[1] ?? 0;
        this.auditGpu.compute();
        this.auditStepCount++;
        if (this.auditStepCount === 1 || this.auditStepCount % SOURCE_AUDIT_INTERVAL === 0) {
            this.renderer.readRenderTargetPixels(
                this.auditGpu.getCurrentRenderTarget(this.auditVariable),
                0,
                0,
                1,
                1,
                this.auditReadback
            );
            for (let component = 0; component < this.auditReadback.length; component++) {
                const error = this.auditReadback[component];
                if (!Number.isFinite(error) || Math.abs(error) > 1e-3) {
                    throw new Error(`GPU stress-energy conservation audit failed on component ${component}: ${error}`);
                }
            }
        }
        return this.sourceVariables.map((variable) =>
            this.sourceGpu.getCurrentRenderTarget(variable).texture);
    }

    syncParticleCount() {
        const particleCount = this.simulation.particleCount;
        this.velocityVariable.material.uniforms.uParticleCount.value = particleCount;
        this.positionVariable.material.uniforms.uParticleCount.value = particleCount;
        this.gasDensityVariable.material.uniforms.uParticleCount.value = particleCount;
        for (const variable of this.sourceVariables) {
            variable.material.uniforms.uParticleCount.value = particleCount;
        }
        this.auditVariable.material.uniforms.uParticleCount.value = particleCount;
    }

    dispose() {
        disposeGpuComputation(this.gpuCompute);
        disposeGpuComputation(this.gasDensityGpu);
        disposeGpuComputation(this.sourceGpu);
        disposeGpuComputation(this.auditGpu);
        this.particleMetadataTexture.dispose();
    }
}

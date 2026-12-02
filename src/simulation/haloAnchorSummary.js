import { GPUComputationRenderer } from 'three/examples/jsm/misc/GPUComputationRenderer.js';
import { disposeGpuComputation } from './gpuComputationCleanup.js';

const HALO_ANCHOR_SUMMARY_SHADER = `
uniform sampler2D uParticlePosition;
uniform float uParticleTextureSize;
uniform float uMergeRadius;

void main() {
    vec2 uv0 = vec2(0.5, 0.5) / uParticleTextureSize;
    vec2 uv1 = vec2(1.5, 0.5) / uParticleTextureSize;
    vec3 centerA = texture2D(uParticlePosition, uv0).xyz;
    vec3 centerB = texture2D(uParticlePosition, uv1).xyz;
    float merged = distance(centerA, centerB) < uMergeRadius ? 1.0 : 0.0;
    gl_FragColor = vec4(0.5 * (centerA + centerB), merged);
}
`;

export class HaloAnchorSummary {
    constructor(renderer) {
        this.gpuCompute = new GPUComputationRenderer(1, 1, renderer);
        const initial = this.gpuCompute.createTexture();
        this.variable = this.gpuCompute.addVariable(
            'haloAnchorSummary',
            HALO_ANCHOR_SUMMARY_SHADER,
            initial
        );
        this.gpuCompute.setVariableDependencies(this.variable, []);
        Object.assign(this.variable.material.uniforms, {
            uParticlePosition: { value: null },
            uParticleTextureSize: { value: 1 },
            uMergeRadius: { value: 0 }
        });
        const error = this.gpuCompute.init();
        if (error !== null) {
            this.dispose();
            throw new Error(`Failed to initialize the halo-anchor reduction: ${error}`);
        }
    }

    compute(positionTexture, textureSize, mergeRadius) {
        const uniforms = this.variable.material.uniforms;
        uniforms.uParticlePosition.value = positionTexture;
        uniforms.uParticleTextureSize.value = textureSize;
        uniforms.uMergeRadius.value = mergeRadius;
        this.gpuCompute.compute();
        return this.gpuCompute.getCurrentRenderTarget(this.variable);
    }

    dispose() {
        disposeGpuComputation(this.gpuCompute);
    }
}

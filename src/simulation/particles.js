import * as THREE from 'three';
import fragmentShader from '../shaders/fragment.glsl?raw';
import vertexShader from '../shaders/vertex.glsl?raw';
import { SIMULATION_TYPE } from '../config/constants.js';

/**
 * The rendered particle system (THREE.Points).
 *
 * The vertex shader reads position/velocity from the GPGPU textures, not from
 * the `position` attribute: the geometry's position buffer is unused
 * placeholder data. The UV coordinates are used as particle IDs to sample the
 * textures.
 */

export function getCameraConstant(camera) {
    return window.innerHeight / (Math.tan(THREE.MathUtils.DEG2RAD * 0.5 * camera.fov) / camera.zoom);
}

export function resizeParticleGeometry(geometry, particleCount, textureSize) {
    if (!Number.isInteger(particleCount) || particleCount < 1
        || !Number.isInteger(textureSize) || textureSize < 1
        || particleCount > textureSize * textureSize) {
        throw new RangeError('Particle geometry count exceeds its square texture capacity.');
    }
    const positions = new Float32Array(particleCount * 3);
    const uvs = new Float32Array(particleCount * 2);
    for (let particle = 0; particle < particleCount; particle++) {
        const column = particle % textureSize;
        const row = Math.floor(particle / textureSize);
        uvs[particle * 2] = (column + 0.5) / textureSize;
        uvs[particle * 2 + 1] = (row + 0.5) / textureSize;
    }
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geometry.setDrawRange(0, particleCount);
}

/**
 * Create the particle geometry, shader material and render uniforms.
 *
 * @returns {{particles, geometry, material, uniforms}}
 */
export function createParticles(controller, camera, computation = null) {
    const particleCount = computation?.particleCount ?? controller.numberOfStars;
    const textureSize = computation?.textureSize ?? Math.round(Math.sqrt(particleCount));
    const geometry = new THREE.BufferGeometry();
    resizeParticleGeometry(geometry, particleCount, textureSize);

    const uniforms = {
        'texturePosition': { value: null },
        'textureVelocity': { value: null },
        'uParticleMetadata': { value: null },
        'uCausalGasDensity': { value: null },
        'uCausalGas': { value: 0.0 },
        'uCausalGasSmoothingLength': { value: 1.0 },
        'uElementParticles': { value: 0.0 },
        'cameraConstant': { value: getCameraConstant(camera) },
        'particlesCount': { value: particleCount },
        'uMaxAccelerationColor': { value: controller.maxAccelerationColor },
        'uLuminosity': { value: controller.luminosity },
        'uHideDarkMatter': { value: controller.hideDarkMatter },
        'uGasMode': { value: 1.0 },
        // Universe mode uses galaxy-specific culling and full sub-pixel
        // emission; fluid particle size still comes from controller.particleSize.
        'uAccSplat': { value: controller.typeOfSimulation === SIMULATION_TYPE.UNIVERSE ? 1.0 : 0.0 },
        'uParticleSize': { value: controller.particleSize },
        'uGasBrightness': { value: controller.gasBrightness },
        'uGasDensityScale': { value: controller.gasDensityScale },
        'uRenderPass': { value: 0.0 },
        'uGasFluidRadius': { value: controller.gasFluidRadius },
        'uGasFluidRadiusMax': { value: controller.gasFluidRadiusMax },
        'uGasNeighborTarget': { value: controller.gasFluidNeighbors },
        'uGasFluidOn': { value: 0.0 },
        'uStarFluid': { value: 0.0 },
        'uStarLowColor': { value: new THREE.Color(controller.starLowColor) },
        'uStarHighColor': { value: new THREE.Color(controller.starHighColor) },
        'uGasDiffuseColor': { value: new THREE.Color(controller.gasDiffuseColor) },
        'uGasDenseColor': { value: new THREE.Color(controller.gasDenseColor) }
    };

    const material = new THREE.ShaderMaterial({
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        vertexColors: true,
        uniforms: uniforms,
        vertexShader: vertexShader,
        fragmentShader: fragmentShader
    });

    const particles = new THREE.Points(geometry, material);
    particles.frustumCulled = false;
    particles.matrixAutoUpdate = false;
    particles.updateMatrix();

    return { particles, geometry, material, uniforms };
}

import * as THREE from 'three';

export const PARTICLE_STATE_FLAG = Object.freeze({
    VARIABLE_MASS: 1
});

export function createParticleMetadataData(positionData, blackHoleMass) {
    if (!positionData || positionData.length % 4 !== 0) {
        throw new RangeError('Particle position data must contain complete RGBA records.');
    }
    if (!Number.isFinite(blackHoleMass) || blackHoleMass < 0) {
        throw new RangeError(`Black-hole mass must be finite and non-negative: ${blackHoleMass}`);
    }

    const metadata = new Float32Array(positionData.length);
    for (let particle = 0; particle < positionData.length / 4; particle++) {
        const offset = particle * 4;
        const role = positionData[offset + 3];
        metadata[offset] = role > 1.5 ? 0 : role > 0.5 ? 1 : 0;
        metadata[offset + 1] = role > 1.5 ? blackHoleMass : 1;
        metadata[offset + 2] = 0;
        metadata[offset + 3] = 1;
    }
    return metadata;
}

export function createParticleStateData(positionData) {
    if (!positionData || positionData.length % 4 !== 0) {
        throw new RangeError('Particle position data must contain complete RGBA records.');
    }

    return new Float32Array(positionData.length);
}

export function createParticleMetadataTexture(metadata, textureSize) {
    if (!metadata || !Number.isInteger(textureSize) || textureSize < 1
        || metadata.length !== textureSize * textureSize * 4) {
        throw new RangeError('Particle metadata texture dimensions do not match its RGBA data.');
    }
    const texture = new THREE.DataTexture(
        metadata,
        textureSize,
        textureSize,
        THREE.RGBAFormat,
        THREE.FloatType
    );
    texture.minFilter = THREE.NearestFilter;
    texture.magFilter = THREE.NearestFilter;
    texture.generateMipmaps = false;
    texture.needsUpdate = true;
    return texture;
}

export function createParticleStateTexture(state, textureSize) {
    if (!state || !Number.isInteger(textureSize) || textureSize < 1
        || state.length !== textureSize * textureSize * 4) {
        throw new RangeError('Particle state texture dimensions do not match its RGBA data.');
    }
    const texture = new THREE.DataTexture(
        state,
        textureSize,
        textureSize,
        THREE.RGBAFormat,
        THREE.FloatType
    );
    texture.minFilter = THREE.NearestFilter;
    texture.magFilter = THREE.NearestFilter;
    texture.generateMipmaps = false;
    texture.needsUpdate = true;
    return texture;
}

export function setParticleElementMetadata(
    metadata,
    index,
    element,
    birthTimeMyr = 0,
    particleMass = element?.relativeMass
) {
    if (!metadata || !Number.isInteger(index) || index < 0 || (index + 1) * 4 > metadata.length) {
        throw new RangeError(`Invalid particle metadata index: ${index}`);
    }
    if (!element || !Number.isInteger(element.atomicNumber)
        || !Number.isFinite(element.relativeMass) || element.relativeMass <= 0
        || !Number.isFinite(birthTimeMyr)
        || !Number.isFinite(particleMass) || particleMass <= 0) {
        throw new RangeError('Invalid element metadata for a spawned particle.');
    }
    const offset = index * 4;
    metadata[offset] = element.atomicNumber;
    metadata[offset + 1] = particleMass;
    metadata[offset + 2] = birthTimeMyr;
    metadata[offset + 3] = 1;
}

export function getElementPairMultiplier(speciesA, speciesB, enabled = true) {
    return enabled && speciesA > 0 && speciesA === speciesB ? 1.5 : 1;
}

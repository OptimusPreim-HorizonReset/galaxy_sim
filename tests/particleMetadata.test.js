import assert from 'node:assert/strict';
import test from 'node:test';
import { getElementByAtomicNumber } from '../src/config/elementalSpecies.js';
import {
    createParticleMetadataData,
    createParticleStateData,
    getElementPairMultiplier,
    setParticleElementMetadata
} from '../src/simulation/particleMetadata.js';

test('particle metadata distinguishes gas, ordinary particles and black holes', () => {
    const positions = new Float32Array([
        0, 0, 0, 2,
        1, 0, 0, 1,
        2, 0, 0, 0
    ]);
    const metadata = createParticleMetadataData(positions, 12);

    assert.deepEqual([...metadata], [
        0, 12, 0, 1,
        1, 1, 0, 1,
        0, 1, 0, 1
    ]);
});

test('element assignment stores atomic number and relative mass in the sidecar', () => {
    const metadata = createParticleMetadataData(new Float32Array(16), 1);
    const oxygen = getElementByAtomicNumber(8);
    setParticleElementMetadata(metadata, 2, oxygen, 15.5);
    const offset = 2 * 4;

    assert.equal(metadata[offset], 8);
    assert.ok(Math.abs(metadata[offset + 1] - oxygen.relativeMass) < 1e-6);
    assert.equal(metadata[offset + 2], 15.5);
    assert.equal(metadata[offset + 3], 1);
    assert.throws(() => setParticleElementMetadata(metadata, 4, oxygen), /Invalid particle metadata index/);
});

test('particle state sidecar starts neutral for ordinary, gas, and black-hole records', () => {
    const positions = new Float32Array([
        0, 0, 0, 2,
        1, 0, 0, 1,
        2, 0, 0, 0
    ]);

    assert.deepEqual([...createParticleStateData(positions)], new Array(12).fill(0));
});

test('same-element force boost includes hydrogen gas and excludes untyped particles', () => {
    assert.equal(getElementPairMultiplier(8, 8), 1.5);
    assert.equal(getElementPairMultiplier(1, 1), 1.5);
    assert.equal(getElementPairMultiplier(8, 26), 1);
    assert.equal(getElementPairMultiplier(0, 0), 1);
    assert.equal(getElementPairMultiplier(8, 8, false), 1);
});

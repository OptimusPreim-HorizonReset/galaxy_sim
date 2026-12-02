import assert from 'node:assert/strict';
import test from 'node:test';
import {
    ELEMENTAL_SPECIES,
    getElementByAtomicNumber,
    getElementSpawnProfile,
    MAX_DIRECT_GAS_ATOMIC_NUMBER,
    selectElementSpecies
} from '../src/config/elementalSpecies.js';

test('element table covers helium through oganesson in atomic-number order', () => {
    assert.equal(ELEMENTAL_SPECIES.length, 117);
    assert.equal(ELEMENTAL_SPECIES[0].symbol, 'He');
    assert.equal(ELEMENTAL_SPECIES[116].symbol, 'Og');
    for (let index = 0; index < ELEMENTAL_SPECIES.length; index++) {
        const element = ELEMENTAL_SPECIES[index];
        assert.equal(element.atomicNumber, index + 2);
        assert.ok(Math.abs(element.catalogueAngle - 2 * Math.PI * index / 117) < 1e-12);
        assert.ok(element.atomicMass > 0);
        assert.ok(element.period >= 1 && element.period <= 7);
        assert.ok(element.group >= 1 && element.group <= 18);
        assert.ok(element.spawnWeight > 0);
    }
    assert.ok(Math.abs(ELEMENTAL_SPECIES.reduce((sum, item) => sum + item.spawnWeight, 0) - 1) < 1e-12);
});

test('element selection uses normalized probabilities and supports deterministic boundaries', () => {
    assert.equal(selectElementSpecies(() => 0).symbol, 'He');
    assert.equal(selectElementSpecies(() => 0.999999999).symbol, 'Og');
    assert.equal(
        selectElementSpecies(() => 0.999999999, MAX_DIRECT_GAS_ATOMIC_NUMBER).atomicNumber,
        MAX_DIRECT_GAS_ATOMIC_NUMBER
    );
    assert.throws(() => selectElementSpecies(() => 1), /\[0, 1\)/);
    assert.throws(() => selectElementSpecies(() => 0, 119), /Maximum selectable atomic number/);
});

test('spawn profile anchors helium and keeps uranium rare and compact', () => {
    const helium = getElementSpawnProfile(2, 110);
    const uraniumLowAnchor = getElementSpawnProfile(92, 100);
    const uraniumHighAnchor = getElementSpawnProfile(92, 120);
    const oganesson = getElementSpawnProfile(118, 110);

    assert.equal(helium.count, 110);
    assert.equal(helium.relativeMass, 1);
    assert.equal(helium.radiusFactor, 1);
    assert.ok(uraniumLowAnchor.count >= 2 && uraniumLowAnchor.count <= 5);
    assert.ok(uraniumHighAnchor.count >= 2 && uraniumHighAnchor.count <= 5);
    assert.ok(uraniumLowAnchor.relativeMass > helium.relativeMass);
    assert.ok(uraniumLowAnchor.radiusFactor < helium.radiusFactor);
    const wrapAngle = oganesson.catalogueAngle + 2 * Math.PI / ELEMENTAL_SPECIES.length;
    assert.ok(Math.abs(wrapAngle - 2 * Math.PI) < 1e-12);
    assert.ok(oganesson.orientation[0] > 0.99);
    assert.ok(oganesson.catalogueAngle > uraniumLowAnchor.catalogueAngle);
});

test('element profile rejects invalid atomic numbers and helium anchor counts', () => {
    assert.throws(() => getElementByAtomicNumber(1), /in \[2, 118\]/);
    assert.throws(() => getElementSpawnProfile(2, 99), /in \[100, 120\]/);
});

import assert from 'node:assert/strict';
import test from 'node:test';
import { QUALITY, SIMULATION_TYPE } from '../src/config/constants.js';
import {
    createPreset
} from '../src/config/presets.js';
import {
    lightCourantNumber,
    lightSpeedUnitsPerMyr,
    lightTravelTimeMyr,
    simulationMyrPerPhysicsStep
} from '../src/config/units.js';

test('light speed uses the galaxy and universe world-unit scales', () => {
    assert.ok(Math.abs(lightSpeedUnitsPerMyr(SIMULATION_TYPE.GALAXY) - 1_000_000 / 489.2) < 1e-12);
    assert.equal(lightSpeedUnitsPerMyr(SIMULATION_TYPE.UNIVERSE), 0.1);
    assert.equal(lightSpeedUnitsPerMyr(SIMULATION_TYPE.GALAXY_COLLISION), lightSpeedUnitsPerMyr(SIMULATION_TYPE.GALAXY));
});

test('preset physics steps map to the documented simulated time', () => {
    const normalGalaxy = createPreset(SIMULATION_TYPE.GALAXY, QUALITY.NORMAL);
    const normalCollision = createPreset(SIMULATION_TYPE.GALAXY_COLLISION, QUALITY.NORMAL);
    const normalUniverse = createPreset(SIMULATION_TYPE.UNIVERSE, QUALITY.NORMAL);

    assert.ok(Math.abs(simulationMyrPerPhysicsStep(normalGalaxy.timeStep, SIMULATION_TYPE.GALAXY) - 1) < 1e-12);
    assert.ok(Math.abs(simulationMyrPerPhysicsStep(normalCollision.timeStep, SIMULATION_TYPE.GALAXY_COLLISION) - 2) < 1e-12);
    assert.ok(Math.abs(simulationMyrPerPhysicsStep(normalUniverse.timeStep, SIMULATION_TYPE.UNIVERSE) - 5) < 1e-12);
});

test('galaxy diameter light-crossing time matches the preset calibration', () => {
    const normalGalaxy = createPreset(SIMULATION_TYPE.GALAXY, QUALITY.NORMAL);
    const experimentalGalaxy = createPreset(SIMULATION_TYPE.GALAXY, QUALITY.EXPERIMENTAL);

    assert.ok(Math.abs(lightTravelTimeMyr(normalGalaxy.radius * 2, SIMULATION_TYPE.GALAXY) - 0.04) < 1e-12);
    assert.ok(Math.abs(lightTravelTimeMyr(experimentalGalaxy.radius * 2, SIMULATION_TYPE.GALAXY) - 0.09784) < 1e-12);
});

test('Courant number reports resolved and invalid field steps', () => {
    assert.equal(lightCourantNumber(5, 1, SIMULATION_TYPE.UNIVERSE), 0.5);
    assert.throws(() => lightCourantNumber(1, 0, SIMULATION_TYPE.GALAXY), RangeError);
    assert.throws(() => lightTravelTimeMyr(-1, SIMULATION_TYPE.GALAXY), RangeError);
});

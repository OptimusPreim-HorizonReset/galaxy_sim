import assert from 'node:assert/strict';
import test from 'node:test';
import { FlrwBackground, PLANCK2018_FLAT_LCDM } from '../src/physics/flrwBackground.js';

const SECONDS_PER_MEGAYEAR = 3.15576e13;
const KILOMETERS_PER_MEGAPARSEC = 3.0856775814913673e19;

test('flat Planck 2018 reference has the expected present expansion rate', () => {
    const background = new FlrwBackground();
    const state = background.snapshot();

    assert.equal(PLANCK2018_FLAT_LCDM.h0KmPerSecMpc, 67.4);
    assert.equal(PLANCK2018_FLAT_LCDM.omegaMatter, 0.315);
    assert.equal(state.scaleFactor, 1);
    assert.equal(state.redshift, 0);
    assert.ok(Math.abs(
        state.hubbleRatePerMyr
        - 67.4 * SECONDS_PER_MEGAYEAR / KILOMETERS_PER_MEGAPARSEC
    ) < 1e-15);
    assert.ok(state.accelerationRatePerMyrSquared > 0);
});

test('matter-only scale-factor integration matches the analytic solution', () => {
    const background = new FlrwBackground({
        h0KmPerSecMpc: 70,
        omegaMatter: 1,
        omegaLambda: 0,
        scaleFactor: 0.1
    });
    const h0PerMyr = 70 * SECONDS_PER_MEGAYEAR / KILOMETERS_PER_MEGAPARSEC;
    const deltaMyr = 1000;
    const expected = (0.1 ** 1.5 + 1.5 * h0PerMyr * deltaMyr) ** (2 / 3);

    const state = background.advance(deltaMyr);

    assert.ok(Math.abs(state.scaleFactor - expected) < 1e-10);
    assert.ok(state.redshift < 9);
    assert.ok(background.advance(0).scaleFactor === state.scaleFactor);
});

test('FLRW rejects invalid time steps, scale factors and non-closed density parameters', () => {
    const background = new FlrwBackground();

    assert.throws(() => background.advance(-1), RangeError);
    assert.throws(() => background.hubbleRateAt(0), RangeError);
    assert.throws(() => new FlrwBackground({ omegaMatter: 0.4 }), /must sum to 1/);
});

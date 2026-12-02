const KILOMETERS_PER_MEGAPARSEC = 3.0856775814913673e19;
const SECONDS_PER_MEGAYEAR = 3.15576e13;
const MAX_INTEGRATION_STEPS = 1_000_000;
const MAX_LOG_SCALE_STEP = 0.01;

export const PLANCK2018_FLAT_LCDM = Object.freeze({
    h0KmPerSecMpc: 67.4,
    omegaRadiation: 0,
    omegaMatter: 0.315,
    omegaCurvature: 0,
    omegaLambda: 0.685
});

export class FlrwBackground {
    constructor({
        h0KmPerSecMpc = PLANCK2018_FLAT_LCDM.h0KmPerSecMpc,
        omegaRadiation = PLANCK2018_FLAT_LCDM.omegaRadiation,
        omegaMatter = PLANCK2018_FLAT_LCDM.omegaMatter,
        omegaCurvature = PLANCK2018_FLAT_LCDM.omegaCurvature,
        omegaLambda = PLANCK2018_FLAT_LCDM.omegaLambda,
        scaleFactor = 1
    } = {}) {
        const parameters = [
            h0KmPerSecMpc,
            omegaRadiation,
            omegaMatter,
            omegaCurvature,
            omegaLambda,
            scaleFactor
        ];
        if (!parameters.every(Number.isFinite)
            || h0KmPerSecMpc <= 0
            || omegaRadiation < 0
            || omegaMatter < 0
            || omegaLambda < 0
            || scaleFactor <= 0) {
            throw new RangeError('FLRW parameters must be finite with positive H0 and scale factor.');
        }
        const densitySum = omegaRadiation + omegaMatter + omegaCurvature + omegaLambda;
        if (Math.abs(densitySum - 1) > 1e-6) {
            throw new RangeError(`FLRW density parameters must sum to 1: ${densitySum}.`);
        }

        this.h0KmPerSecMpc = h0KmPerSecMpc;
        this.h0PerMyr = h0KmPerSecMpc * SECONDS_PER_MEGAYEAR / KILOMETERS_PER_MEGAPARSEC;
        this.omegaRadiation = omegaRadiation;
        this.omegaMatter = omegaMatter;
        this.omegaCurvature = omegaCurvature;
        this.omegaLambda = omegaLambda;
        this.scaleFactor = scaleFactor;
    }

    hubbleRateAt(scaleFactor) {
        if (!Number.isFinite(scaleFactor) || scaleFactor <= 0) {
            throw new RangeError(`FLRW scale factor must be finite and positive: ${scaleFactor}.`);
        }
        const inverseA = 1 / scaleFactor;
        const expansionSquared = this.omegaRadiation * inverseA ** 4
            + this.omegaMatter * inverseA ** 3
            + this.omegaCurvature * inverseA ** 2
            + this.omegaLambda;
        if (!(expansionSquared > 0) || !Number.isFinite(expansionSquared)) {
            throw new RangeError(`FLRW expansion rate is not real at scale factor ${scaleFactor}.`);
        }
        return this.h0PerMyr * Math.sqrt(expansionSquared);
    }

    accelerationRateAt(scaleFactor) {
        if (!Number.isFinite(scaleFactor) || scaleFactor <= 0) {
            throw new RangeError(`FLRW scale factor must be finite and positive: ${scaleFactor}.`);
        }
        const inverseA = 1 / scaleFactor;
        return this.h0PerMyr ** 2 * (
            this.omegaLambda
            - 0.5 * this.omegaMatter * inverseA ** 3
            - this.omegaRadiation * inverseA ** 4
        );
    }

    advance(deltaMyr) {
        if (!Number.isFinite(deltaMyr) || deltaMyr < 0) {
            throw new RangeError(`FLRW time step must be finite and non-negative: ${deltaMyr}.`);
        }
        let remainingMyr = deltaMyr;
        let integrationSteps = 0;
        while (remainingMyr > 0) {
            if (integrationSteps >= MAX_INTEGRATION_STEPS) {
                throw new RangeError('FLRW integration exceeded its adaptive-step limit.');
            }
            const rate = this.hubbleRateAt(this.scaleFactor);
            const stepMyr = Math.min(remainingMyr, MAX_LOG_SCALE_STEP / rate);
            const nextScaleFactor = this.rungeKutta4(this.scaleFactor, stepMyr);
            if (!Number.isFinite(nextScaleFactor) || nextScaleFactor <= 0) {
                throw new RangeError('FLRW integration produced an invalid scale factor.');
            }
            this.scaleFactor = nextScaleFactor;
            remainingMyr = Math.max(0, remainingMyr - stepMyr);
            integrationSteps++;
        }
        return this.snapshot();
    }

    snapshot() {
        return {
            scaleFactor: this.scaleFactor,
            redshift: 1 / this.scaleFactor - 1,
            hubbleRatePerMyr: this.hubbleRateAt(this.scaleFactor),
            accelerationRatePerMyrSquared: this.accelerationRateAt(this.scaleFactor)
        };
    }

    rungeKutta4(scaleFactor, deltaMyr) {
        const derivative = (value) => value * this.hubbleRateAt(value);
        const k1 = derivative(scaleFactor);
        const k2 = derivative(scaleFactor + 0.5 * deltaMyr * k1);
        const k3 = derivative(scaleFactor + 0.5 * deltaMyr * k2);
        const k4 = derivative(scaleFactor + deltaMyr * k3);
        return scaleFactor + deltaMyr * (k1 + 2 * k2 + 2 * k3 + k4) / 6;
    }
}

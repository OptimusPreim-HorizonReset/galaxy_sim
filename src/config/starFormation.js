import { SIMULATION_TYPE } from './constants.js';

export const DEFAULT_UNIVERSE_GAS_FRACTION = 0.15;

export function applyStarFormationDefaults(controller) {
    const isUniverse = Number(controller.typeOfSimulation) === SIMULATION_TYPE.UNIVERSE;

    if (controller.starFormationEnabled === undefined) controller.starFormationEnabled = true;
    if (controller.starFormationDensityThreshold === undefined) {
        controller.starFormationDensityThreshold = isUniverse
            ? Math.max(1, Math.round(controller.gasFluidNeighbors * 0.5))
            : Math.max(2, Math.round(controller.gasFluidNeighbors * 0.1));
    }
    if (controller.starFormationHoldMyr === undefined) {
        controller.starFormationHoldMyr = isUniverse ? 150 : 15;
    }
    if (controller.starFormationEfficiency === undefined) controller.starFormationEfficiency = 0.6;
    if (controller.fusionPressure === undefined) controller.fusionPressure = controller.gasPressure * 0.05;
    if (controller.fusionFeedbackDurationMyr === undefined) {
        controller.fusionFeedbackDurationMyr = isUniverse ? 150 : 30;
    }

    if (isUniverse && controller.starFormationEnabled && controller.gasFraction <= 0) {
        controller.gasFraction = DEFAULT_UNIVERSE_GAS_FRACTION;
    }
}

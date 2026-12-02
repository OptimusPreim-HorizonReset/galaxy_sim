import { SIMULATION_TYPE } from './constants.js';

export const DEFAULT_UNIVERSE_GAS_FRACTION = 0.15;

export function applyStarFormationDefaults(controller) {
    const isUniverse = Number(controller.typeOfSimulation) === SIMULATION_TYPE.UNIVERSE;

    if (controller.starFormationEnabled === undefined) controller.starFormationEnabled = true;
    if (controller.elementalStarSpawningEnabled === undefined) {
        controller.elementalStarSpawningEnabled = true;
    }
    if (controller.elementalPairForceEnabled === undefined) controller.elementalPairForceEnabled = true;
    if (controller.elementalFusionEnabled === undefined) controller.elementalFusionEnabled = true;
    if (controller.gasMergersEnabled === undefined) controller.gasMergersEnabled = true;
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
    if (controller.gasMergeSmoothingLength === undefined) {
        controller.gasMergeSmoothingLength = Math.max(
            controller.softening ?? 0,
            (controller.stickyRadius ?? 0) * 0.5,
            1e-4
        );
    }
    if (controller.gasMergePersistenceMyr === undefined) controller.gasMergePersistenceMyr = 250;
    if (controller.gasMergeIoUThreshold === undefined) controller.gasMergeIoUThreshold = 0.5;
    if (controller.gasMergeHysteresisFraction === undefined) {
        controller.gasMergeHysteresisFraction = 0.2;
    }
    if (controller.smbhFormationDensityMultiplier === undefined) {
        controller.smbhFormationDensityMultiplier = 2;
    }
    if (controller.smbhFormationHoldMyr === undefined) {
        controller.smbhFormationHoldMyr = Math.max(controller.starFormationHoldMyr * 2, 30);
    }
    if (controller.elementFusionRatePerMyr === undefined) {
        controller.elementFusionRatePerMyr = 5e-5;
    }
    if (controller.elementFusionMinimumAgeMyr === undefined) {
        controller.elementFusionMinimumAgeMyr = 100;
    }
    if (controller.elementFusionRadius === undefined) {
        controller.elementFusionRadius = Math.max(
            (controller.softening ?? 0) * 0.05,
            (controller.stickyRadius ?? 0) * 0.12,
            1e-4
        );
    }

    if (isUniverse && controller.starFormationEnabled && controller.gasFraction <= 0) {
        controller.gasFraction = DEFAULT_UNIVERSE_GAS_FRACTION;
    }
}

export function disposeGpuComputation(gpuCompute) {
    if (!gpuCompute) return;
    for (const variable of gpuCompute.variables) {
        variable.material.dispose();
        variable.initialValueTexture.dispose();
        for (const renderTarget of variable.renderTargets) renderTarget.dispose();
    }
}

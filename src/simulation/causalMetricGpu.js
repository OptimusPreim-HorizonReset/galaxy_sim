import * as THREE from 'three';
import { GPUComputationRenderer } from 'three/examples/jsm/misc/GPUComputationRenderer.js';
import { disposeGpuComputation } from './gpuComputationCleanup.js';

const HISTORY_GROUPS = 3;
const MAX_HISTORY_SEARCH_STEPS = 16;

function createHistoryTimeTexture(capacity) {
    const texture = new THREE.DataTexture(
        new Float32Array(capacity * 4),
        capacity,
        1,
        THREE.RGBAFormat,
        THREE.FloatType
    );
    texture.minFilter = THREE.NearestFilter;
    texture.magFilter = THREE.NearestFilter;
    texture.generateMipmaps = false;
    texture.needsUpdate = true;
    return texture;
}

function createHistoryCopyShader(variableName) {
    return `
uniform sampler2D uSourceFrame;
uniform float uWriteSlot;
uniform float uCellsPerPlane;

void main() {
    float row = floor(gl_FragCoord.y);
    float frame = floor(row / uCellsPerPlane);
    if (frame == uWriteSlot) {
        float sourceRow = row - frame * uCellsPerPlane;
        vec2 sourceUv = vec2(
            gl_FragCoord.x / resolution.x,
            (sourceRow + 0.5) / uCellsPerPlane
        );
        gl_FragColor = texture2DLodEXT(uSourceFrame, sourceUv, 0.0);
    } else {
        vec2 historyUv = gl_FragCoord.xy / resolution.xy;
        gl_FragColor = texture2DLodEXT(${variableName}, historyUv, 0.0);
    }
}
`;
}

function createMetricShader(gridSize, cellCount) {
    return `
uniform sampler2D uSourceHistory;
uniform sampler2D uHistoryTimes;
uniform float uGridSize;
uniform float uGridCellsPerPlane;
uniform float uGridCellCount;
uniform float uHistoryCapacity;
uniform float uHistoryCount;
uniform float uCurrentTime;
uniform float uLightSpeed;
uniform float uCellSize;
uniform float uCellVolume;
uniform float uSoftening;
uniform float uMetricScale;
uniform float uStaticPast;
uniform vec3 uOrigin;

const int MAX_SOURCE_CELLS = ${cellCount};
const int MAX_HISTORY_SEARCH = ${MAX_HISTORY_SEARCH_STEPS};

float historyTime(int frame) {
    float u = (float(frame) + 0.5) / uHistoryCapacity;
    return texture2DLodEXT(uHistoryTimes, vec2(u, 0.5), 0.0).r;
}

float historySlot(int frame) {
    float u = (float(frame) + 0.5) / uHistoryCapacity;
    return texture2DLodEXT(uHistoryTimes, vec2(u, 0.5), 0.0).g;
}

vec4 sourceValue(int frame, int sourceId) {
    float sourceRow = floor(float(sourceId) / uGridSize);
    float sourceX = float(sourceId) - sourceRow * uGridSize;
    float physicalFrame = historySlot(frame);
    float v = (physicalFrame * uGridCellsPerPlane + sourceRow + 0.5)
        / (uGridCellsPerPlane * uHistoryCapacity);
    return texture2DLodEXT(uSourceHistory, vec2((sourceX + 0.5) / uGridSize, v), 0.0);
}

void main() {
    float targetX = floor(gl_FragCoord.x);
    float targetRow = floor(gl_FragCoord.y);
    float targetZ = floor(targetRow / uGridSize);
    float targetY = targetRow - targetZ * uGridSize;
    vec3 target = uOrigin + vec3(targetX, targetY, targetZ) * uCellSize;
    vec4 sum = vec4(0.0);
    float firstTime = historyTime(0);
    int lastFrame = int(uHistoryCount) - 1;
    float lastTime = historyTime(lastFrame);

    for (int sourceId = 0; sourceId < MAX_SOURCE_CELLS; sourceId++) {
        if (float(sourceId) >= uGridCellCount) break;

        float sourceRow = floor(float(sourceId) / uGridSize);
        float sourceX = float(sourceId) - sourceRow * uGridSize;
        float sourceZ = floor(sourceRow / uGridSize);
        float sourceY = sourceRow - sourceZ * uGridSize;
        vec3 source = uOrigin + vec3(sourceX, sourceY, sourceZ) * uCellSize;
        vec3 displacement = target - source;
        float distanceSq = dot(displacement, displacement);
        float distance = sqrt(distanceSq);
        float retardedTime = uCurrentTime - distance / uLightSpeed;

        int lowerFrame = 0;
        int upperFrame = 0;
        float interpolation = 0.0;
        if (retardedTime < firstTime) {
            if (uStaticPast < 0.5) continue;
        } else if (retardedTime >= lastTime) {
            lowerFrame = lastFrame;
            upperFrame = lastFrame;
        } else {
            int low = 0;
            int high = lastFrame;
            for (int searchStep = 0; searchStep < MAX_HISTORY_SEARCH; searchStep++) {
                if (low >= high) break;
                int middle = (low + high) / 2;
                if (historyTime(middle) < retardedTime) low = middle + 1;
                else high = middle;
            }
            upperFrame = low;
            if (historyTime(upperFrame) <= retardedTime || upperFrame == 0) {
                lowerFrame = upperFrame;
            } else {
                lowerFrame = upperFrame - 1;
                float lowerTime = historyTime(lowerFrame);
                float upperTime = historyTime(upperFrame);
                interpolation = (retardedTime - lowerTime) / (upperTime - lowerTime);
            }
        }

        vec4 lowerValue = sourceValue(lowerFrame, sourceId);
        vec4 upperValue = sourceValue(upperFrame, sourceId);
        vec4 retardedValue = mix(lowerValue, upperValue, interpolation);
        float kernel = uMetricScale / sqrt(distanceSq + uSoftening * uSoftening);
        sum += retardedValue * kernel;
    }

    gl_FragColor = vec4(sum.rgb, sum.a);
}
`;
}

/**
 * GPU evaluator for the retarded linearized metric on a small Cartesian grid.
 * Stress-energy snapshots are appended directly from GPU source textures into
 * a GPU ring; the CPU retains only times and physical ring-slot metadata.
 */
export class RetardedMetricFieldGPU {
    constructor(renderer, grid, { historyCapacity = 256 } = {}) {
        if (!renderer.capabilities.isWebGL2) {
            throw new Error('Retarded metric GPU evaluation requires WebGL2.');
        }
        if (!Number.isInteger(historyCapacity) || historyCapacity < 2) {
            throw new RangeError(`History capacity must be an integer >= 2: ${historyCapacity}`);
        }
        const gridCellsPerPlane = grid.size * grid.size;
        const historyHeight = gridCellsPerPlane * historyCapacity;
        if (historyHeight > renderer.capabilities.maxTextureSize) {
            throw new RangeError(
                `Causal history texture height ${historyHeight} exceeds the GPU limit ${renderer.capabilities.maxTextureSize}.`
            );
        }

        this.renderer = renderer;
        this.grid = grid;
        this.historyCapacity = historyCapacity;
        this.historyTimes = createHistoryTimeTexture(historyCapacity);
        this.gridCellsPerPlane = grid.size * grid.size;
        this.historyGpu = new GPUComputationRenderer(
            grid.size,
            this.gridCellsPerPlane * historyCapacity,
            renderer
        );
        this.historyVariables = [];
        this.historyRecords = [];
        this.nextHistorySlot = 0;
        this.historyCount = 0;
        this.oldestTime = 0;
        this.staticPrehistory = false;
        this.metricProbe = new Float32Array(4);
        this.outputValidated = false;

        for (let group = 0; group < HISTORY_GROUPS; group++) {
            const initial = this.historyGpu.createTexture();
            const variableName = `causalHistory${group}`;
            const variable = this.historyGpu.addVariable(
                variableName,
                createHistoryCopyShader(variableName),
                initial
            );
            variable.material.extensions.shaderTextureLOD = true;
            this.historyGpu.setVariableDependencies(variable, [variable]);
            Object.assign(variable.material.uniforms, {
                uSourceFrame: { value: null },
                uWriteSlot: { value: 0 },
                uCellsPerPlane: { value: this.gridCellsPerPlane }
            });
            this.historyVariables.push(variable);
        }

        const historyError = this.historyGpu.init();
        if (historyError !== null) {
            this.dispose();
            throw new Error(`Failed to initialize causal source history GPU ring: ${historyError}`);
        }

        this.gpuCompute = new GPUComputationRenderer(grid.size, gridCellsPerPlane, renderer);
        this.variables = [];

        for (let group = 0; group < HISTORY_GROUPS; group++) {
            const initial = this.gpuCompute.createTexture();
            const variable = this.gpuCompute.addVariable(
                `causalMetric${group}`,
                createMetricShader(grid.size, grid.cellCount),
                initial
            );
            variable.material.extensions.shaderTextureLOD = true;
            this.gpuCompute.setVariableDependencies(variable, []);
            Object.assign(variable.material.uniforms, {
                uSourceHistory: {
                    value: this.historyGpu.getCurrentRenderTarget(this.historyVariables[group]).texture
                },
                uHistoryTimes: { value: this.historyTimes },
                uGridSize: { value: grid.size },
                uGridCellsPerPlane: { value: gridCellsPerPlane },
                uGridCellCount: { value: grid.cellCount },
                uHistoryCapacity: { value: historyCapacity },
                uHistoryCount: { value: 1 },
                uCurrentTime: { value: 0 },
                uLightSpeed: { value: grid.lightSpeedUnitsPerMyr },
                uCellSize: { value: grid.cellSizeUnits },
                uCellVolume: { value: grid.cellSizeUnits ** 3 },
                uSoftening: { value: grid.cellSizeUnits * 0.1 },
                uMetricScale: { value: 4 * grid.gravitationalConstant
                    * grid.cellSizeUnits ** 3 / grid.lightSpeedUnitsPerMyr ** 4 },
                uStaticPast: { value: 0 },
                uOrigin: { value: new THREE.Vector3(...grid.origin) }
            });
            this.variables.push(variable);
        }

        const error = this.gpuCompute.init();
        if (error !== null) {
            this.dispose();
            throw new Error(`Failed to initialize causal metric GPU solver: ${error}`);
        }
    }

    _updateHistoryMetadata() {
        this.historyCount = this.historyRecords.length;
        this.oldestTime = this.historyCount > 0 ? this.historyRecords[0].timeMyr : 0;
        const timeData = this.historyTimes.image.data;
        timeData.fill(0);
        for (let frame = 0; frame < this.historyCount; frame++) {
            const record = this.historyRecords[frame];
            const offset = frame * 4;
            timeData[offset] = record.timeMyr - this.oldestTime;
            timeData[offset + 1] = record.slot;
        }
        this.historyTimes.needsUpdate = true;
    }

    recordSourceSnapshot(timeMyr, sourceTextures, { staticPast = false } = {}) {
        if (!Number.isFinite(timeMyr)) throw new RangeError(`Snapshot time must be finite: ${timeMyr}`);
        if (!Array.isArray(sourceTextures) || sourceTextures.length !== HISTORY_GROUPS
            || sourceTextures.some((texture) => !texture || !texture.isTexture)) {
            throw new RangeError(`GPU source snapshot must contain ${HISTORY_GROUPS} textures.`);
        }
        const previous = this.historyRecords[this.historyRecords.length - 1];
        if (previous && timeMyr <= previous.timeMyr) {
            throw new RangeError('Stress-energy snapshots must have strictly increasing times.');
        }
        if (staticPast && previous) {
            throw new RangeError('Static prehistory can only be declared on the first source snapshot.');
        }
        if (this.historyRecords.length >= this.historyCapacity) {
            throw new RangeError('Causal GPU history is full; prune it before recording another source.');
        }

        const usedSlots = new Set(this.historyRecords.map((record) => record.slot));
        let slot = -1;
        for (let offset = 0; offset < this.historyCapacity; offset++) {
            const candidate = (this.nextHistorySlot + offset) % this.historyCapacity;
            if (!usedSlots.has(candidate)) {
                slot = candidate;
                break;
            }
        }
        if (slot < 0) throw new Error('No free GPU history slot is available for a source snapshot.');

        for (let group = 0; group < HISTORY_GROUPS; group++) {
            const uniforms = this.historyVariables[group].material.uniforms;
            uniforms.uSourceFrame.value = sourceTextures[group];
            uniforms.uWriteSlot.value = slot;
        }
        this.historyGpu.compute();
        this.historyRecords.push({ timeMyr, slot });
        if (this.historyRecords.length === 1) this.staticPrehistory = staticPast;
        this.grid.staticPrehistory = this.staticPrehistory;
        this.nextHistorySlot = (slot + 1) % this.historyCapacity;
        this._updateHistoryMetadata();
    }

    pruneHistoryBefore(timeMyr) {
        if (!Number.isFinite(timeMyr)) throw new RangeError(`History cutoff must be finite: ${timeMyr}`);
        let removed = false;
        while (this.historyRecords.length > 2 && this.historyRecords[1].timeMyr < timeMyr) {
            this.historyRecords.shift();
            removed = true;
        }
        if (removed) this.staticPrehistory = false;
        this.grid.staticPrehistory = this.staticPrehistory;
        this._updateHistoryMetadata();
    }

    clearHistory() {
        this.historyRecords.length = 0;
        this.nextHistorySlot = 0;
        this.staticPrehistory = false;
        this.grid.staticPrehistory = false;
        this._updateHistoryMetadata();
    }

    evaluate(timeMyr, grid = this.grid) {
        if (this.historyCount === 0) throw new Error('No stress-energy history is available for the GPU solver.');
        const latestHistory = this.historyRecords[this.historyCount - 1];
        if (timeMyr < latestHistory.timeMyr) {
            throw new RangeError('Retarded metric time cannot precede the latest source snapshot.');
        }
        for (let group = 0; group < this.variables.length; group++) {
            const variable = this.variables[group];
            const uniforms = variable.material.uniforms;
            uniforms.uSourceHistory.value = this.historyGpu
                .getCurrentRenderTarget(this.historyVariables[group]).texture;
            uniforms.uHistoryCount.value = this.historyCount;
            uniforms.uCurrentTime.value = timeMyr - this.oldestTime;
            uniforms.uLightSpeed.value = grid.lightSpeedUnitsPerMyr;
            uniforms.uCellSize.value = grid.cellSizeUnits;
            uniforms.uCellVolume.value = grid.cellSizeUnits ** 3;
            uniforms.uSoftening.value = grid.softeningUnits ?? grid.cellSizeUnits * 0.1;
            uniforms.uMetricScale.value = 4 * grid.gravitationalConstant
                * grid.cellSizeUnits ** 3 / grid.lightSpeedUnitsPerMyr ** 4;
            uniforms.uStaticPast.value = this.staticPrehistory ? 1 : 0;
            uniforms.uOrigin.value.set(...grid.origin);
        }
        this.gpuCompute.compute();
        if (!this.outputValidated) {
            if (grid.gravitationalConstant > 0 && this.staticPrehistory) {
                const center = Math.floor(grid.size / 2);
                this.renderer.readRenderTargetPixels(
                    this.gpuCompute.getCurrentRenderTarget(this.variables[0]),
                    center,
                    center + center * grid.size,
                    1,
                    1,
                    this.metricProbe
                );
                if (!Number.isFinite(this.metricProbe[0]) || this.metricProbe[0] === 0) {
                    throw new Error('GPU causal metric field returned zero for a non-empty source.');
                }
            }
            this.outputValidated = true;
        }
        grid.recordRetardedMetricEvaluation(timeMyr, latestHistory.timeMyr);
        return this.metricTextures('current');
    }

    metricTextures(level = 'current') {
        if (level !== 'current' && level !== 'previous') {
            throw new RangeError(`Unknown metric texture time level: ${level}`);
        }
        return this.variables.map((variable) => (level === 'current'
            ? this.gpuCompute.getCurrentRenderTarget(variable)
            : this.gpuCompute.getAlternateRenderTarget(variable)).texture);
    }

    dispose() {
        disposeGpuComputation(this.gpuCompute);
        disposeGpuComputation(this.historyGpu);
        this.historyTimes?.dispose();
    }
}

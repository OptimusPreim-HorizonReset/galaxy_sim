uniform sampler2D uMetricNow0;
uniform sampler2D uMetricNow1;
uniform sampler2D uMetricNow2;
uniform sampler2D uMetricPrevious0;
uniform sampler2D uMetricPrevious1;
uniform sampler2D uMetricPrevious2;
uniform sampler2D uGasDensity;
uniform sampler2D uParticleMetadata;
uniform float uParticleCount;
uniform float uDeltaMyr;
uniform float uLightSpeed;
uniform float uGridSize;
uniform float uGridCellSize;
uniform float uMaxAccelerationColor;
uniform float uGasEnabled;
uniform float uGasEnergyScale;
uniform float uGasAdiabaticIndex;
uniform float uGasSmoothingLength;
uniform vec3 uGridOrigin;

const int MAX_PARTICLES = 512;
const float PI = 3.14159265358979323846;

float cubicSplineGradient(float distance) {
    float q = distance / uGasSmoothingLength;
    if (q >= 2.0 || distance <= 1e-8) return 0.0;
    float derivative = q < 1.0
        ? -3.0 * q + 2.25 * q * q
        : -0.75 * (2.0 - q) * (2.0 - q);
    return derivative / (PI * pow(uGasSmoothingLength, 4.0));
}

vec4 trilinearGrid(sampler2D field, vec3 position) {
    vec3 gridPosition = (position - uGridOrigin) / uGridCellSize;
    float maxIndex = uGridSize - 1.0;
    if (any(lessThan(gridPosition, vec3(0.0))) || any(greaterThan(gridPosition, vec3(maxIndex)))) {
        return vec4(0.0);
    }

    vec3 low = floor(gridPosition);
    vec3 high = min(low + 1.0, vec3(maxIndex));
    vec3 fraction = gridPosition - low;
    vec4 value = vec4(0.0);
    for (int zSide = 0; zSide < 2; zSide++) {
        for (int ySide = 0; ySide < 2; ySide++) {
            for (int xSide = 0; xSide < 2; xSide++) {
                float x = xSide == 0 ? low.x : high.x;
                float y = ySide == 0 ? low.y : high.y;
                float z = zSide == 0 ? low.z : high.z;
                float wx = xSide == 0 ? 1.0 - fraction.x : fraction.x;
                float wy = ySide == 0 ? 1.0 - fraction.y : fraction.y;
                float wz = zSide == 0 ? 1.0 - fraction.z : fraction.z;
                float row = y + uGridSize * z;
                vec2 uv = vec2((x + 0.5) / uGridSize, (row + 0.5) / (uGridSize * uGridSize));
                value += texture2DLodEXT(field, uv, 0.0) * (wx * wy * wz);
            }
        }
    }
    return value;
}

void metricGroups(vec3 position, bool previous, out vec4 group0, out vec4 group1, out vec4 group2) {
    if (previous) {
        group0 = trilinearGrid(uMetricPrevious0, position);
        group1 = trilinearGrid(uMetricPrevious1, position);
        group2 = trilinearGrid(uMetricPrevious2, position);
    } else {
        group0 = trilinearGrid(uMetricNow0, position);
        group1 = trilinearGrid(uMetricNow1, position);
        group2 = trilinearGrid(uMetricNow2, position);
    }
}

float traceReversedComponent(vec4 group0, vec4 group1, vec4 group2, int mu, int nu) {
    if (mu > nu) {
        int swapIndex = mu;
        mu = nu;
        nu = swapIndex;
    }
    if (mu == 0 && nu == 0) return group0.r;
    if (mu == 0 && nu == 1) return group0.g;
    if (mu == 0 && nu == 2) return group0.b;
    if (mu == 0 && nu == 3) return group0.a;
    if (mu == 1 && nu == 1) return group1.r;
    if (mu == 1 && nu == 2) return group1.g;
    if (mu == 1 && nu == 3) return group1.b;
    if (mu == 2 && nu == 2) return group1.a;
    if (mu == 2 && nu == 3) return group2.r;
    return group2.g;
}

float metricPerturbation(vec3 position, bool previous, int mu, int nu) {
    vec4 group0;
    vec4 group1;
    vec4 group2;
    metricGroups(position, previous, group0, group1, group2);
    float trace = -group0.r + group1.r + group1.a + group2.g;
    float eta = mu == nu ? (mu == 0 ? -1.0 : 1.0) : 0.0;
    return traceReversedComponent(group0, group1, group2, mu, nu) - 0.5 * eta * trace;
}

float metricDerivative(int coordinate, int mu, int nu, vec3 position) {
    float result = 0.0;
    if (coordinate == 0) {
        result = (metricPerturbation(position, false, mu, nu)
            - metricPerturbation(position, true, mu, nu)) / (uLightSpeed * uDeltaMyr);
    } else {
        vec3 offset = vec3(0.0);
        if (coordinate == 1) offset.x = uGridCellSize;
        else if (coordinate == 2) offset.y = uGridCellSize;
        else offset.z = uGridCellSize;
        result = (metricPerturbation(position + offset, false, mu, nu)
            - metricPerturbation(position - offset, false, mu, nu)) / (2.0 * uGridCellSize);
    }
    return result;
}

float linearizedChristoffel(int upper, int alpha, int beta, vec3 position) {
    float signature = upper == 0 ? -1.0 : 1.0;
    return 0.5 * signature * (
        metricDerivative(alpha, upper, beta, position)
        + metricDerivative(beta, upper, alpha, position)
        - metricDerivative(upper, alpha, beta, position)
    );
}

void main() {
    vec2 uv = gl_FragCoord.xy / resolution.xy;
    vec4 position = texture2DLodEXT(texturePosition, uv, 0.0);
    vec4 velocity = texture2DLodEXT(textureVelocity, uv, 0.0);
    vec4 particleMetadata = texture2DLodEXT(uParticleMetadata, uv, 0.0);
    float particleId = floor(gl_FragCoord.y) * resolution.x + floor(gl_FragCoord.x);
    if (particleId >= uParticleCount || particleMetadata.a < 0.5) {
        gl_FragColor = velocity;
        return;
    }
    float coordinateVelocity[4];
    coordinateVelocity[0] = uLightSpeed;
    coordinateVelocity[1] = velocity.x;
    coordinateVelocity[2] = velocity.y;
    coordinateVelocity[3] = velocity.z;

    float contraction[4];
    for (int upper = 0; upper < 4; upper++) {
        contraction[upper] = 0.0;
        for (int alpha = 0; alpha < 4; alpha++) {
            for (int beta = 0; beta < 4; beta++) {
                contraction[upper] += linearizedChristoffel(
                    upper, alpha, beta, position.xyz
                ) * coordinateVelocity[alpha] * coordinateVelocity[beta];
            }
        }
    }

    vec3 acceleration = vec3(
        -contraction[1] + velocity.x * contraction[0] / uLightSpeed,
        -contraction[2] + velocity.y * contraction[0] / uLightSpeed,
        -contraction[3] + velocity.z * contraction[0] / uLightSpeed
    );
    float internalEnergyRate = 0.0;
    bool isGas = uGasEnabled > 0.5 && position.w > 0.5 && position.w < 1.5;
    if (isGas) {
        float density = max(texture2DLodEXT(uGasDensity, uv, 0.0).r, 1e-12);
        float specificEnergy = max((position.w - 1.0) * uGasEnergyScale, 0.0);
        float pressureFactor = (uGasAdiabaticIndex - 1.0) * specificEnergy / density;
        float soundSpeed = sqrt(max(
            uGasAdiabaticIndex * (uGasAdiabaticIndex - 1.0) * specificEnergy,
            0.0
        ));
        float particleRow = floor(gl_FragCoord.y);
        float particleColumn = floor(gl_FragCoord.x);
        particleId = particleRow * resolution.x + particleColumn;

        for (int neighborId = 0; neighborId < MAX_PARTICLES; neighborId++) {
            if (float(neighborId) >= resolution.x * resolution.y) break;
            if (float(neighborId) == particleId) continue;
            float neighborRow = floor(float(neighborId) / resolution.x);
            float neighborColumn = float(neighborId) - neighborRow * resolution.x;
            vec2 neighborUv = (vec2(neighborColumn, neighborRow) + 0.5) / resolution.xy;
            vec4 neighborPosition = texture2DLodEXT(texturePosition, neighborUv, 0.0);
            if (texture2DLodEXT(uParticleMetadata, neighborUv, 0.0).a < 0.5) continue;
            if (neighborPosition.w <= 0.5 || neighborPosition.w >= 1.5) continue;
            vec3 neighborVelocity = texture2DLodEXT(textureVelocity, neighborUv, 0.0).xyz;
            float neighborDensity = max(texture2DLodEXT(uGasDensity, neighborUv, 0.0).r, 1e-12);
            float neighborEnergy = max((neighborPosition.w - 1.0) * uGasEnergyScale, 0.0);
            float neighborPressureFactor = (uGasAdiabaticIndex - 1.0)
                * neighborEnergy / neighborDensity;
            float neighborSoundSpeed = sqrt(max(
                uGasAdiabaticIndex * (uGasAdiabaticIndex - 1.0) * neighborEnergy,
                0.0
            ));

            vec3 separation = position.xyz - neighborPosition.xyz;
            float distance = length(separation);
            float gradient = cubicSplineGradient(distance);
            if (gradient == 0.0) continue;
            vec3 kernelGradient = gradient * separation / distance;
            vec3 relativeVelocity = velocity.xyz - neighborVelocity;
            float velocityGradient = dot(relativeVelocity, kernelGradient);
            float viscosity = 0.0;
            float approach = dot(relativeVelocity, separation);
            if (approach < 0.0) {
                float mu = uGasSmoothingLength * approach
                    / (dot(separation, separation) + 0.01 * uGasSmoothingLength * uGasSmoothingLength);
                float meanSoundSpeed = 0.5 * (soundSpeed + neighborSoundSpeed);
                float meanDensity = 0.5 * (density + neighborDensity);
                viscosity = (-meanSoundSpeed * mu + 2.0 * mu * mu) / meanDensity;
            }

            acceleration -= (pressureFactor + neighborPressureFactor + viscosity) * kernelGradient;
            internalEnergyRate += pressureFactor * velocityGradient
                + 0.5 * viscosity * velocityGradient;
        }
    }

    vec3 updatedVelocity = velocity.xyz + acceleration * uDeltaMyr;
    float accelerationColor = min(length(acceleration), max(uMaxAccelerationColor, 1e-8));
    gl_FragColor = vec4(updatedVelocity, isGas ? internalEnergyRate : accelerationColor);
}

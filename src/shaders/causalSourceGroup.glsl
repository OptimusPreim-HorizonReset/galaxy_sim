uniform sampler2D uParticlePosition;
uniform sampler2D uParticleVelocity;
uniform sampler2D uParticleMetadata;
uniform float uParticleCount;
uniform float uParticleTextureSize;
uniform float uGridSize;
uniform float uGridCellSize;
uniform float uCellVolume;
uniform float uLightSpeed;
uniform float uCentralMass;
uniform float uHaloMassA;
uniform float uHaloMassB;
uniform float uGasEnabled;
uniform float uGasEnergyScale;
uniform float uGasAdiabaticIndex;
uniform float uSourceGroup;
uniform vec3 uGridOrigin;

const int MAX_PARTICLES = 512;

void main() {
    float targetX = floor(gl_FragCoord.x);
    float targetRow = floor(gl_FragCoord.y);
    float targetZ = floor(targetRow / uGridSize);
    float targetY = targetRow - targetZ * uGridSize;
    vec3 targetCell = vec3(targetX, targetY, targetZ);
    vec4 sum = vec4(0.0);

    for (int particleId = 0; particleId < MAX_PARTICLES; particleId++) {
        if (float(particleId) >= uParticleCount) break;
        float particleY = floor(float(particleId) / uParticleTextureSize);
        float particleX = float(particleId) - particleY * uParticleTextureSize;
        vec2 particleUv = (vec2(particleX, particleY) + 0.5) / uParticleTextureSize;
        vec4 position = texture2DLodEXT(uParticlePosition, particleUv, 0.0);
        vec4 metadata = texture2DLodEXT(uParticleMetadata, particleUv, 0.0);
        if (metadata.a < 0.5) continue;
        vec3 velocity = texture2DLodEXT(uParticleVelocity, particleUv, 0.0).xyz;
        vec3 gridPosition = (position.xyz - uGridOrigin) / uGridCellSize;
        if (any(lessThan(gridPosition, vec3(0.0)))
            || any(greaterThan(gridPosition, vec3(uGridSize - 1.0)))) continue;

        vec3 low = floor(gridPosition);
        vec3 high = min(low + 1.0, vec3(uGridSize - 1.0));
        vec3 fraction = gridPosition - low;
        float wx = 0.0;
        float wy = 0.0;
        float wz = 0.0;
        if (targetCell.x == low.x) wx = 1.0 - fraction.x;
        else if (targetCell.x == high.x && high.x > low.x) wx = fraction.x;
        else continue;
        if (targetCell.y == low.y) wy = 1.0 - fraction.y;
        else if (targetCell.y == high.y && high.y > low.y) wy = fraction.y;
        else continue;
        if (targetCell.z == low.z) wz = 1.0 - fraction.z;
        else if (targetCell.z == high.z && high.z > low.z) wz = fraction.z;
        else continue;

        float weight = wx * wy * wz;
        if (weight <= 0.0) continue;
        float mass = metadata.g;
        bool isGas = uGasEnabled > 0.5 && position.w > 0.5 && position.w < 1.5;
        float specificEnergy = isGas
            ? max((position.w - 1.0) * uGasEnergyScale, 0.0)
            : 0.0;
        float pressurePerMass = isGas
            ? (uGasAdiabaticIndex - 1.0) * specificEnergy
            : 0.0;
        float momentumScale = 1.0 + (specificEnergy + pressurePerMass)
            / (uLightSpeed * uLightSpeed);
        vec4 source;
        if (uSourceGroup < 0.5) {
            source = vec4(
                mass * (uLightSpeed * uLightSpeed + specificEnergy),
                -mass * uLightSpeed * velocity.x * momentumScale,
                -mass * uLightSpeed * velocity.y * momentumScale,
                -mass * uLightSpeed * velocity.z * momentumScale
            );
        } else if (uSourceGroup < 1.5) {
            source = vec4(
                mass * (velocity.x * velocity.x + pressurePerMass),
                mass * velocity.x * velocity.y,
                mass * velocity.x * velocity.z,
                mass * (velocity.y * velocity.y + pressurePerMass)
            );
        } else {
            source = vec4(
                mass * velocity.y * velocity.z,
                mass * (velocity.z * velocity.z + pressurePerMass),
                0.0,
                0.0
            );
        }
        sum += source * (weight / uCellVolume);
    }

    gl_FragColor = sum;
}

uniform sampler2D uSource0;
uniform sampler2D uParticlePosition;
uniform sampler2D uParticleVelocity;
uniform sampler2D uParticleMetadata;
uniform float uParticleCount;
uniform float uParticleTextureSize;
uniform float uGridSize;
uniform float uCellCount;
uniform float uCellVolume;
uniform float uLightSpeed;
uniform float uCentralMass;
uniform float uHaloMassA;
uniform float uHaloMassB;
uniform float uGasEnabled;
uniform float uGasEnergyScale;
uniform float uGasAdiabaticIndex;

const int MAX_PARTICLES = 512;
const int MAX_SOURCE_CELLS = 343;

void main() {
    float depositedMass = 0.0;
    vec3 depositedMomentum = vec3(0.0);
    for (int cell = 0; cell < MAX_SOURCE_CELLS; cell++) {
        if (float(cell) >= uCellCount) break;
        float row = floor(float(cell) / uGridSize);
        float x = float(cell) - row * uGridSize;
        vec2 uv = vec2(
            (x + 0.5) / uGridSize,
            (row + 0.5) / (uGridSize * uGridSize)
        );
        vec4 source = texture2DLodEXT(uSource0, uv, 0.0);
        depositedMass += source.r * uCellVolume / (uLightSpeed * uLightSpeed);
        depositedMomentum -= source.gba * uCellVolume / uLightSpeed;
    }

    float expectedMass = 0.0;
    vec3 expectedMomentum = vec3(0.0);
    for (int particle = 0; particle < MAX_PARTICLES; particle++) {
        if (float(particle) >= uParticleCount) break;
        float y = floor(float(particle) / uParticleTextureSize);
        float x = float(particle) - y * uParticleTextureSize;
        vec2 uv = (vec2(x, y) + 0.5) / uParticleTextureSize;
        vec4 position = texture2DLodEXT(uParticlePosition, uv, 0.0);
        vec4 metadata = texture2DLodEXT(uParticleMetadata, uv, 0.0);
        if (metadata.a < 0.5) continue;
        vec3 velocity = texture2DLodEXT(uParticleVelocity, uv, 0.0).xyz;
        float mass = metadata.g;
        bool isGas = uGasEnabled > 0.5 && position.w > 0.5 && position.w < 1.5;
        float specificEnergy = isGas
            ? max((position.w - 1.0) * uGasEnergyScale, 0.0)
            : 0.0;
        float pressurePerMass = isGas
            ? (uGasAdiabaticIndex - 1.0) * specificEnergy
            : 0.0;
        float energyMassFactor = 1.0 + specificEnergy / (uLightSpeed * uLightSpeed);
        float momentumFactor = 1.0 + (specificEnergy + pressurePerMass)
            / (uLightSpeed * uLightSpeed);
        expectedMass += mass * energyMassFactor;
        expectedMomentum += mass * velocity * momentumFactor;
    }

    vec3 momentumScale = max(vec3(1.0), abs(expectedMomentum));
    gl_FragColor = vec4(
        (depositedMass - expectedMass) / max(1.0, expectedMass),
        (depositedMomentum - expectedMomentum) / momentumScale
    );
}

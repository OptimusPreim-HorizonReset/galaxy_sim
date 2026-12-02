uniform sampler2D uParticlePosition;
uniform sampler2D uParticleMetadata;
uniform float uParticleCount;
uniform float uParticleTextureSize;
uniform float uSmoothingLength;

const int MAX_PARTICLES = 512;
const float PI = 3.14159265358979323846;

float cubicSplineKernel(float distance) {
    float q = distance / uSmoothingLength;
    if (q >= 2.0) return 0.0;
    float shape = q < 1.0
        ? 1.0 - 1.5 * q * q + 0.75 * q * q * q
        : 0.25 * pow(2.0 - q, 3.0);
    return shape / (PI * uSmoothingLength * uSmoothingLength * uSmoothingLength);
}

void main() {
    vec2 uv = gl_FragCoord.xy / resolution.xy;
    vec4 target = texture2DLodEXT(uParticlePosition, uv, 0.0);
    if (target.w <= 0.5 || target.w >= 1.5
        || texture2DLodEXT(uParticleMetadata, uv, 0.0).a < 0.5) {
        gl_FragColor = vec4(0.0);
        return;
    }

    float density = 0.0;
    for (int particleId = 0; particleId < MAX_PARTICLES; particleId++) {
        if (float(particleId) >= uParticleCount) break;
        float row = floor(float(particleId) / uParticleTextureSize);
        float column = float(particleId) - row * uParticleTextureSize;
        vec2 particleUv = (vec2(column, row) + 0.5) / uParticleTextureSize;
        vec4 source = texture2DLodEXT(uParticlePosition, particleUv, 0.0);
        if (texture2DLodEXT(uParticleMetadata, particleUv, 0.0).a < 0.5) continue;
        if (source.w <= 0.5 || source.w >= 1.5) continue;
        density += cubicSplineKernel(length(target.xyz - source.xyz));
    }
    gl_FragColor = vec4(density, 0.0, 0.0, 0.0);
}

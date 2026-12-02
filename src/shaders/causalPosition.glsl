uniform float uDeltaMyr;
uniform float uGasEnabled;
uniform float uGasEnergyScale;
uniform sampler2D uParticleMetadata;
uniform float uParticleCount;

void main() {
    vec2 uv = gl_FragCoord.xy / resolution.xy;
    vec4 position = texture2DLodEXT(texturePosition, uv, 0.0);
    vec4 metadata = texture2DLodEXT(uParticleMetadata, uv, 0.0);
    float particleId = floor(gl_FragCoord.y) * resolution.x + floor(gl_FragCoord.x);
    if (particleId >= uParticleCount || metadata.a < 0.5) {
        gl_FragColor = position;
        return;
    }
    vec3 velocity = texture2DLodEXT(textureVelocity, uv, 0.0).xyz;
    position.xyz += velocity * uDeltaMyr;
    if (uGasEnabled > 0.5 && position.w > 0.5 && position.w < 1.5) {
        float specificEnergy = max((position.w - 1.0) * uGasEnergyScale
            + texture2DLodEXT(textureVelocity, uv, 0.0).w * uDeltaMyr, 0.0);
        position.w = 1.0 + specificEnergy / uGasEnergyScale;
    }
    gl_FragColor = position;
}

#define delta ( 1.0 / 30.0 )

uniform float uFusionAgeStep;
uniform float uFusionDurationMyr;

void main() {

    vec2 uv = gl_FragCoord.xy / resolution.xy;

    vec4 tmpPos = texture2D( texturePosition, uv );
    vec3 pos = tmpPos.xyz;

    vec4 tmpVel = texture2D( textureVelocity, uv );
    vec3 vel = tmpVel.xyz;

    // Dynamics
    if (pos.x != 0.0 && pos.y != 0.0 && pos.z != 0.0){
        pos += vel * delta;
    }

    float role = tmpPos.w;
    if ( role > 0.1 && role < 0.5 ) {
        float strength = clamp( ( role - 0.1 ) / 0.39
            - uFusionAgeStep / max( uFusionDurationMyr, 1e-4 ), 0.0, 1.0 );
        role = strength > 0.0 ? 0.1 + 0.39 * strength : 0.0;
    }

    // Output the positions and particle role.
    gl_FragColor = vec4( pos, role );
}

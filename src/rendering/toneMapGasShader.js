export const ToneMapAndGasShader = {
    uniforms: {
        'tDiffuse': { value: null },
        'tGas': { value: null },
        'uIntensity': { value: 1.0 },
        'uGasEnabled': { value: 0.0 }
    },
    vertexShader: /* glsl */`
        varying vec2 vUv;
        void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
        }`,
    fragmentShader: /* glsl */`
        uniform sampler2D tDiffuse;
        uniform sampler2D tGas;
        uniform float uIntensity;
        uniform float uGasEnabled;
        varying vec2 vUv;
        void main() {
            vec4 color = texture2D( tDiffuse, vUv );
            float lum = dot( color.rgb, vec3( 0.2126, 0.7152, 0.0722 ) );
            vec3 outputColor = color.rgb / ( 1.0 + lum );
            if ( uGasEnabled > 0.5 ) {
                vec3 gas = texture2D( tGas, vUv ).rgb * uIntensity;
                float gasLum = dot( gas, vec3( 0.2126, 0.7152, 0.0722 ) );
                outputColor += gas / ( 1.0 + gasLum );
            }
            gl_FragColor = vec4( outputColor, color.a );
        }`
};

import * as THREE from 'three';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer';
import { ClearPass } from 'three/examples/jsm/postprocessing/ClearPass';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass';
import { SavePass } from 'three/examples/jsm/postprocessing/SavePass';
import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass';
import { BlendShader } from 'three/examples/jsm/shaders/BlendShader';
import { CopyShader } from 'three/examples/jsm/shaders/CopyShader';
import { ToneMapAndGasShader } from './toneMapGasShader.js';

/**
 * Post-processing pipeline: RenderPass/ClearPass -> ToneMapAndGasComposite ->
 * UnrealBloomPass -> BlendPass (motion blur) -> SavePass -> CopyShader output.
 *
 * The composer accumulates into a half-float (HDR) target: the additive star
 * blending can stack far above 1.0 without clipping per channel, and the tone
 * map pass then compresses the result into displayable range while preserving
 * hue (same Reinhard-on-luminance as the gas composite). Without this, a few
 * overlapping light-colored particles saturate all three channels to pure
 * white and the hue is lost.
 *
 * Motion blur works by blending the current frame with the previous frame's
 * saved render target. The motion blur passes are created once and shared
 * across simulation restarts.
 */

const renderTargetParameters = {
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    stencilBuffer: false
};

// Holds the previous frame for the motion blur blend
const savePass = new SavePass(
    new THREE.WebGLRenderTarget(
        window.innerWidth,
        window.innerHeight,
        renderTargetParameters
    )
);

// Blends the current frame with the saved previous frame
const blendPass = new ShaderPass(BlendShader, 'tDiffuse1');
blendPass.uniforms['tDiffuse2'].value = savePass.renderTarget.texture;
blendPass.uniforms['mixRatio'].value = 0.5;

// Copies the blended result to the screen
const outputPass = new ShaderPass(CopyShader);
outputPass.renderToScreen = true;

const motionBlurState = new WeakMap();

/**
 * Build the effect composer for a fresh scene/camera.
 *
 * @returns {{composer, bloomPass, gasCompositePass, renderScenePass, clearPass}}
 */
export function createComposer(renderer, scene, camera, bloomStrength) {
    const renderScene = new RenderPass(scene, camera);
    const clearScene = new ClearPass(new THREE.Color(0x000000), 0);
    clearScene.enabled = false;

    const bloomPass = new UnrealBloomPass(
        new THREE.Vector2(window.innerWidth, window.innerHeight),
        0,
        0,
        0
    );
    bloomPass.strength = bloomStrength;

    const gasCompositePass = new ShaderPass(ToneMapAndGasShader);

    // Half-float target so the additive star accumulation keeps its dynamic
    // range until the tone map pass (the default composer target is 8-bit and
    // clips every channel at 1.0). Sized like the default composer target.
    const size = renderer.getDrawingBufferSize(new THREE.Vector2());
    const hdrTarget = new THREE.WebGLRenderTarget(size.width, size.height, {
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        format: THREE.RGBAFormat,
        type: THREE.HalfFloatType,
        stencilBuffer: false
    });

    const composer = new EffectComposer(renderer, hdrTarget);
    composer.addPass(renderScene);
    composer.addPass(clearScene);
    composer.addPass(gasCompositePass);
    composer.addPass(bloomPass);
    composer.addPass(blendPass);
    composer.addPass(savePass);
    composer.addPass(outputPass);
    motionBlurState.set(composer, undefined);
    return {
        composer,
        bloomPass,
        gasCompositePass,
        renderScenePass: renderScene,
        clearPass: clearScene
    };
}

/**
 * Attach or detach the motion blur passes depending on the GUI toggle.
 * Called every frame; when disabled the composer renders bloom directly
 * to the screen.
 */
export function updateMotionBlurPasses(composer, enabled) {
    const nextState = Boolean(enabled);
    if (motionBlurState.get(composer) === nextState) return;
    composer.removePass(blendPass);
    composer.removePass(savePass);
    composer.removePass(outputPass);
    if (nextState) {
        composer.addPass(blendPass);
        composer.addPass(savePass);
        composer.addPass(outputPass);
    }
    motionBlurState.set(composer, nextState);
}

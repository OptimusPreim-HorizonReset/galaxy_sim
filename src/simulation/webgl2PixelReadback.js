import * as THREE from 'three';

export class WebGL2PixelReadback {
    constructor(renderer) {
        if (!renderer.capabilities.isWebGL2) {
            throw new Error('Asynchronous pixel readback requires WebGL2.');
        }
        this.renderer = renderer;
        this.gl = renderer.getContext();
        this.buffer = this.gl.createBuffer();
        if (!this.buffer) throw new Error('Failed to allocate a WebGL2 pixel-pack buffer.');
        this.sync = null;
        this.readType = null;
        this.byteLength = 0;
        this.pixelCount = 0;
    }

    get pending() {
        return this.sync !== null;
    }

    start(target, width, height, type) {
        if (this.sync) throw new Error('Cannot reuse a pixel-pack buffer before its read completes.');
        if (!target?.isWebGLRenderTarget
            || !Number.isInteger(width) || width < 1
            || !Number.isInteger(height) || height < 1
            || width > target.width || height > target.height) {
            throw new RangeError('Async pixel readback dimensions do not match the render target.');
        }
        if (type !== THREE.FloatType && type !== THREE.HalfFloatType) {
            throw new RangeError(`Unsupported async pixel readback type: ${type}`);
        }

        const gl = this.gl;
        const previousTarget = this.renderer.getRenderTarget();
        const previousPixelPackBuffer = gl.getParameter(gl.PIXEL_PACK_BUFFER_BINDING);
        const bytesPerChannel = type === THREE.HalfFloatType ? 2 : 4;
        this.pixelCount = width * height * 4;
        this.byteLength = this.pixelCount * bytesPerChannel;
        this.readType = type;
        try {
            this.renderer.setRenderTarget(target);
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.buffer);
            gl.bufferData(gl.PIXEL_PACK_BUFFER, this.byteLength, gl.STREAM_READ);
            gl.readPixels(
                0,
                0,
                width,
                height,
                gl.RGBA,
                type === THREE.HalfFloatType ? gl.HALF_FLOAT : gl.FLOAT,
                0
            );
            this.sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
            if (!this.sync) throw new Error('Failed to fence an asynchronous pixel readback.');
            gl.flush();
        } finally {
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, previousPixelPackBuffer);
            this.renderer.setRenderTarget(previousTarget);
        }
    }

    poll() {
        if (!this.sync) return null;
        const gl = this.gl;
        const status = gl.clientWaitSync(this.sync, 0, 0);
        if (status === gl.TIMEOUT_EXPIRED) return null;
        if (status === gl.WAIT_FAILED) {
            this.cancelPending();
            throw new Error('WebGL2 failed while waiting for an asynchronous pixel readback.');
        }

        const output = this.readType === THREE.HalfFloatType
            ? new Uint16Array(this.pixelCount)
            : new Float32Array(this.pixelCount);
        const previousPixelPackBuffer = gl.getParameter(gl.PIXEL_PACK_BUFFER_BINDING);
        try {
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.buffer);
            gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, output);
        } finally {
            gl.bindBuffer(gl.PIXEL_PACK_BUFFER, previousPixelPackBuffer);
            this.cancelPending();
        }
        return output;
    }

    cancelPending() {
        if (this.sync) this.gl.deleteSync(this.sync);
        this.sync = null;
        this.readType = null;
        this.byteLength = 0;
        this.pixelCount = 0;
    }

    dispose() {
        this.cancelPending();
        this.gl.deleteBuffer(this.buffer);
        this.buffer = null;
    }
}

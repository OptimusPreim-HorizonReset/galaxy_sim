import { scanGasMergerPairs } from './gasMergerScan.js';

self.addEventListener('message', (event) => {
    const request = event.data;
    try {
        const persistence = new Map();
        for (let offset = 0; offset < request.pairPersistence.length; offset += 4) {
            persistence.set(request.pairPersistence[offset], {
                startMyr: request.pairPersistence[offset + 1],
                first: request.pairPersistence[offset + 2],
                second: request.pairPersistence[offset + 3]
            });
        }
        const scanStart = performance.now();
        const scan = scanGasMergerPairs({
            particleCount: request.particleCount,
            positions: request.positions,
            velocities: request.velocities,
            metadata: request.metadata,
            state: request.state,
            gasDensity: request.gasDensity,
            denseTimeMyr: request.denseTimeMyr,
            gasPairPersistence: persistence,
            controller: request.controller,
            simulatedMyr: request.simulatedMyr,
            candidateLimit: request.candidateLimit
        });
        const scanMs = performance.now() - scanStart;
        const pairPersistence = new Float64Array(scan.pairTimers.size * 4);
        let pairOffset = 0;
        for (const [pair, timer] of scan.pairTimers) {
            pairPersistence[pairOffset++] = pair;
            pairPersistence[pairOffset++] = timer.startMyr;
            pairPersistence[pairOffset++] = timer.first;
            pairPersistence[pairOffset++] = timer.second;
        }
        self.postMessage({
            id: request.id,
            pairPersistence,
            candidates: scan.candidates,
            scanMs
        }, [pairPersistence.buffer]);
    } catch (error) {
        self.postMessage({
            id: request.id,
            error: {
                name: error instanceof Error ? error.name : 'Error',
                message: error instanceof Error ? error.message : String(error)
            }
        });
    }
});

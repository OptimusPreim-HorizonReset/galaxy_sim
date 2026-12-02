# Galaxy Simulation with ThreeJS and Shaders

This project is a simulation of thousands of particles that reproduce gravity to simulate galaxies. It uses ThreeJS for 3D rendering and shaders to calculate the movement of particles in real-time.

![Aperçu du projet](https://i.imgur.com/4NpWBF9.jpeg)

# Demo
Live demo here: https://galaxym.ovh

## Usage

1.  Set up the local HTTPS certificate once in PowerShell: `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup-https.ps1`
2.  Start the development server: `npm run dev`
3.  Open your browser and navigate to `https://localhost:5174/`
4.  Build for production: `npm run build`
5.  Run the test suite: `npm test`

The setup script creates a local development CA, trusts it for the current Windows user, and writes the localhost certificate under the ignored `certs/` directory. The CA private key stays in the user's local application data. This certificate is for local development only.

## Performance diagnostics

Open Settings → Advanced → **Performance diagnostics** to show rolling p50/p95 CPU timings for frame, physics submission, star-formation scan start/poll/readback, bound-gas merger scans, fluid rendering, and post-processing. When `EXT_disjoint_timer_query_webgl2` is available, the overlay also reports asynchronous GPU timings. Star-formation snapshots use WebGL2 pixel-pack buffers; when bound-gas merging is due, its exact-snapshot pair search runs in a worker while the render thread stays free. Physics resumes after that result is applied, avoiding stale-position merges. Collision-mode halo centers and merge state are reduced to one GPU pixel and read asynchronously.

The browser GPU harness also runs an isolated WebGPU pair-force parity check and a 1,024-particle all-pairs microbenchmark when a WebGPU adapter is available. This is diagnostic only; the application continues to use its existing WebGL renderer.

## Causal weak-field reference

In the Galaxy or Collision simulation, enable **Causal weak-field GR reference** under Settings → Advanced. This experimental GPU path keeps particle state, deposited stress-energy, and source history on the GPU, evaluates the retarded linearized metric on a small Cartesian grid without copying fields back to the CPU each step, and advances particles along weak-field geodesics. It includes a smoothly truncated, finite-particle Einasto dark-matter halo. An isotropic Eddington inversion computes a non-negative distribution function from the halo density and a sphericalized disk-plus-central-mass potential; the numerical sampler checks density recovery before seeding. Only halo mass represented inside the finite causal field is included, so this is not a fully equilibrated disk-halo model.

The optional **Conservative ideal-gas SPH** toggle enables nonrelativistic adiabatic gas (γ = 5/3) using a symmetric cubic-spline SPH pressure force, Monaghan artificial viscosity with viscous heating, and gas internal energy/pressure in the linearized stress-energy source. Its defaults are 25% gas, an initial sound speed of 5% of the local seeded orbital speed, and fixed smoothing length 0.2 times the disk radius. Causal star-formation scans asynchronously read the dedicated SPH density texture; they do not treat the velocity texture's energy-rate channel as density. The GPU harness checks 32 gas-only steps with relative energy drift below 0.003%, momentum drift below 1e-7, and pressure-stress trace error below 1e-7 in its test setup.

When causal gas is enabled, persistent gas events can also spawn synthetic element clusters (He–Fe). Causal gas-to-element conversion preserves parent mass and linear momentum. Parent thermal energy and relative kinetic energy not retained in daughter bulk motion are recorded in `radiatedEnergy` as energy escaping the model; no stellar energy is coupled back into gas, and photons are not transported. Heavier products form only through rare, close, gravitationally bound element-particle fusion events. Fusion daughters inherit the parents' mass-weighted bulk flow and share their mass; their pairwise launch dispersion is capped at 10% of the local softened escape speed and limited to 1% of the cluster radius per position-integration step, while remaining below the 80% parent-pair escape-speed ceiling. The GPU harness checks that daughter clusters remain compact and co-moving for 30 integration steps. This test feature grows the particle texture up to 512 particles, records particle masses in a sidecar texture, and preserves the retarded source history during growth. Same-element attraction and Newtonian fusion feedback are intentionally not applied by the causal solver. This remains a low-resolution idealized model: continuous radiative cooling, chemistry, magnetic fields, and full stellar evolution are not included; it is not relativistic hydrodynamics. Collision mode seeds two moving disks and uses a coarser 9³ field; its GPU history capacity is bounded by the device texture limit. The CPU retains source times and ring-slot metadata; one-pixel startup probes and a compact mass/momentum audit every 64 source deposits remain. CPU particle and metric-field mirrors are unavailable after GPU-only updates. Both modes use a slowed simulation rate. Self-consistent cosmological expansion and nonlinear gravity are not included. Newtonian gravity remains the default. This is a weak-field research prototype, not full numerical relativity or a production-scale solver.

## FLRW background reference

`src/physics/flrwBackground.js` integrates the homogeneous FLRW scale-factor equation \(\dot a=aH(a)\) with matter, radiation, curvature, and cosmological-constant terms. Its default flat late-time ΛCDM parameters use the Planck 2018 base-ΛCDM values \(H_0=67.4\) km/s/Mpc and \(\Omega_m=0.315\), with radiation omitted and \(\Omega_\Lambda=0.685\) by flatness ([Planck Collaboration 2018](https://authors.library.caltech.edu/records/74pef-jas67)). The reference integrator is not coupled to Universe-mode particle forces: that solver uses physical coordinates and direct pairwise Newtonian gravity, so a coupled model still needs a defined comoving/physical-coordinate convention and a consistent subtraction of the homogeneous matter field.

## Nonlinear GR constraint groundwork

`src/physics/admConstraints.js` evaluates the 3+1 ADM Hamiltonian and momentum constraints on a uniform Cartesian grid using centered finite differences, with optional geometrized energy and momentum sources. `src/physics/admInitialData.js` supplies analytic time-symmetric Schwarzschild initial data on an exterior isotropic-coordinate patch. `src/physics/conformalConstraintSolver.js` solves the nonlinear Hamiltonian constraint \(\Delta\psi=-2\pi\rho\psi^5\) for conformally-flat, time-symmetric data (\(K_{ij}=0\)), with geometrized energy density and fixed \(\psi=1\) outer boundary. `src/physics/admEvolution.js` adds explicit RK4 vacuum ADM steps with zero shift: either prescribed positive lapse or a 1+log lapse, a fixed two-cell boundary buffer, and a strict \(\Delta t\le0.1\,\Delta x\) bound. Minkowski remains stationary in both modes; the static Schwarzschild slice remains stationary with its analytic prescribed lapse to the finite-difference residual. This is an experimental small-grid reference stepper, not a production solver; it lacks shift evolution, general matter evolution, robust boundary conditions, and long-time stability controls. The monitor reports only the two-cell interior, excluding cells whose curvature stencil would cross the grid boundary. A general nonlinear evolution path still needs validated gauge and boundary treatment plus matter coupling.

The WebGL2 integration harness at `/tests/browser/causalGpuHarness.html` checks GPU history slot reuse, texture-copy integrity, moving-source CPU/GPU parity, the 256-particle collision mode, and conservative gas energy/momentum plus pressure-stress deposition. It also reports timer-query frame cost and an estimate of history texture memory.


## Features

-   Simulation of thousands of particles that reproduce gravity to simulate galaxies

-   Newtonian persistent gas events directly spawn synthetic He–Fe constellations in the gas glow's transition band: the shader blend is `1 - exp(-density / gasDensityScale)`, so the **Gas glow threshold** slider moves the preferred density with the visible blue-to-dense/rose transition. Candidates nearest the 0.5 blend are preferred; candidates inside the transition band beat those outside it, and galactocentric radius favors the outer condensation on color-score ties. If no candidate falls inside the band, the closest available glow mix is used. The full He–Og catalogue follows a continuous ring, while elements above iron arise only from rare, bound fusion of existing element particles. Initial constellations inherit their parent gas velocity vectors, and element differences are expressed primarily through particle spacing and mass. Fusion daughters split parent mass, form a denser cluster, and stay below 80% of the pair escape speed relative to the parent flow. Equal element IDs get a configurable 1.5× pair-force multiplier. GPU particle textures and render geometry grow within a 256 MiB estimated allocation guard, and inactive merged slots can be reused.
-   Bound gas mergers use exact SPH sphere IoU with a 0.5 entry threshold, 20% hysteresis, 250 Myr persistence, and subsonic/binding checks. A spatial hash uses the overlap-derived search radius and squared-distance rejection; the candidate scan runs in a Web Worker and adapts between every 2–4 state snapshots with active particle count, keeping the render thread responsive while the exact GPU snapshot is held. Dense remnants can become variable-mass black holes; merged particle masses, momentum, and kinetic/internal/binding energy are kept in sidecar state. These merger and elemental-spawn rules are deliberately synthetic, not a chemically or astrophysically calibrated model.
-   With elemental spawning disabled, the legacy star-formation path converts persistently compressed gas and redistributes remaining gas into nearby diffuse-gas splits. Young stars exert short-lived radial fusion feedback on nearby gas. Universe-mode events represent proto-galaxies at that mode's coarser scale.
    

-   A menu to change the settings of the simulation (like the graphics settings, the number of particles, the interaction rate...)
    

-   A camera controled with the mouse and wheel to zoom-in/zoom-out
    
-   It can simulate an entire expanding universe :
    ![Aperçu du projet](https://i.imgur.com/W1AqYoJ.png)

-   It can simulate a unique galaxy :
    ![Aperçu du projet](https://i.imgur.com/cUygkAD.png)
    

-   It can simulate the collision between two galaxies :
    ![Aperçu du projet](https://i.imgur.com/9EOj1SP.png)

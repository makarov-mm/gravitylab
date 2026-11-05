# Gravity Lab — 3D GPU N-body dynamics

![Screenshot](screenshot.png)

**Interface update:** This project uses the shared modern WinAPI interface: flat themed controls, scrollable settings and keyboard navigation. See [Modern UI](../../MODERN_UI.md). Simulation shortcuts apply when the 3D canvas has focus; focused controls use their native keys.

A native Windows laboratory for **mutual gravitation in three spatial dimensions**. OpenGL compute shaders evaluate every body–body interaction, integrate motion, construct orbit trails, and reduce conservation diagnostics. A perspective camera makes the spatial structure visible. The application uses C++23, WinAPI/WGL and OpenGL 4.3 Core, with no third-party dependencies, downloaded assets, or external shader files.

## Build and run

1. Install **Visual Studio 2026**, **Desktop development with C++**, **MSVC v145**, and a Windows SDK.
2. Open `GravityLab3D.sln` in the distribution root. Select **Release | x64**, build and run `05_GravityLab`.
3. Alternatively, run `./BuildGravity3D.ps1` from PowerShell. The executable is `bin/x64/Release/05_GravityLab.exe`. Add `-Configuration Debug` to build Debug.

The complete collection also builds this project through `PhysicsLab.sln`. The standalone solution does not reference `PhysicsCore` or any other lab. The historical `Simulation.cpp` in the collection is retained only for legacy CPU regression tests; it is not compiled into this application or included in the standalone archive.

Both configurations target x64 and use the static Microsoft C++ runtime. The tested compiler is MSVC 14.51.36231, using `/std:c++23preview` for C++23. Runtime requirements are Windows, an interactive desktop, and a graphics driver supporting **OpenGL 4.3 Core and compute shaders**. The application explicitly requests that context and reports initialization or shader errors instead of falling back to CPU simulation. Minimum window size is 1080 × 1000 physical pixels; a 1080p or larger desktop is recommended.

## Experiments

| Experiment | Initial conditions |
|---|---|
| Thick orbiting disk | One central mass of 1, stars with total mass 0.15, finite disk thickness, approximate circular velocities and vertical dispersion. The entire disk is inclined in 3D. |
| Inclined disk encounter | Two disks, each with central mass 1 and stellar mass 0.15. Their planes are inclined differently and their centers approach on an offset trajectory. Tidal structures emerge from mutual gravity. |
| Hierarchical three-body system | Masses 1, 0.7 and 0.5; an inner pair and an inclined outer orbit. Always exactly three bodies, regardless of the body-count selection. |
| Spherical star cluster | Total mass 1; truncated Plummer-like radial positions, isotropic velocities and a GPU rescaling to the selected kinetic-to-potential-energy ratio. |

The body-count selector offers **1,024, 4,096 or 8,192 bodies**, including central bodies. Every body gravitates and moves, including the massive centers. No center is pinned and stars are not massless tracer particles. All scenes use deterministic seed 1729 and start in a mass-centered frame with approximately zero total momentum.

The disks are approximate initial conditions, not exact equilibria. The cluster is not sampled from an exact distribution function. At default initial speed it starts with `K / |U| = 0.5`; the target is `0.5 × initialSpeed²`. This energy-ratio initialization is not a proof of equilibrium, and `2K + U = 0` is not the exact virial condition for a softened potential.

## Controls

| Control | Behavior |
|---|---|
| Right mouse drag | Orbit the perspective camera. |
| Mouse wheel | Zoom between distances 1 and 1,000. |
| Left mouse hold / drag | Place an external gravitational attractor at the cursor's intersection with a camera-facing plane. Release to remove the force. |
| Attractor plane depth | Offset the plane from the camera target before starting a drag. Positive depth is away from the camera. The plane stays fixed during a drag. |
| Fit view | Recenter on the current center of mass, fit the current bodies, and reset camera orientation. |
| Follow center of mass | Smoothly follow the measured center of mass; dragging temporarily suspends following. |
| Space / Pause | Pause or resume integration. Camera controls remain available. |
| R / Reset | Regenerate the experiment and clear time, trajectories and the conservation baseline. |
| N / Single step | Pause and advance exactly one integrator substep. |
| Export state CSV | Save full GPU positions, full-time velocities, masses and population IDs through the native save dialog. |
| Escape | Close the application. |

Changing the experiment, body count, softening or initial speed resets the state. Changing colors, point size, accuracy, time scale or attractor settings preserves it. Initial speed multiplies all velocities in disk and triple scenes, including disk-center motion. In the cluster it controls the energy ratio described above.

| Slider | Range |
|---|---|
| Time scale | 0.25–2.75; default 1 |
| Softening | 0.030–0.130; default 0.060 |
| Initial speed multiplier | 0.50–1.50; default 1 |
| Point size | 1–6 pixels; default 3. Massive bodies receive a larger marker. |
| Attractor mass | 0.10–3.10; default 1 |
| Attractor plane depth | −2 to +2; default 0 |

Colors show population, speed, or internal gravitational potential. These are qualitative maps, not calibrated photometry. Point sizes are display markers, not physical radii. The XZ grid and XYZ axes exert no force and do not bound the system. Glowing points and translucent trails use additive/alpha rendering without depth occlusion.

## Physical model

Normalized units use `G = 1`, constant positive point masses, and Plummer-style softening `epsilon`:

```text
r_ij  = x_j - x_i
a_i   = sum(j != i) m_j r_ij / (dot(r_ij, r_ij) + epsilon²)^(3/2)
phi_i = -sum(j != i) m_j / sqrt(dot(r_ij, r_ij) + epsilon²)
K     = sum(i) 0.5 m_i dot(v_i, v_i)
U     = sum(i) 0.5 m_i phi_i
```

Force and potential use the same softening. The self term is excluded explicitly. Bodies may pass through each other; there are no collisions, mergers, rigid surfaces, or singularities at coincidence.

Each step uses kick–drift–kick leapfrog (velocity Verlet):

```text
v_half = v_n + 0.5 h a(x_n)
x_next = x_n + h v_half
v_next = v_half + 0.5 h a(x_next)
```

Positions and velocities are full 3D vectors. Exported velocities and diagnostics refer to the same full time as positions. For a fixed timestep and autonomous internal force, this is a second-order, time-reversible symplectic integrator. Single-precision arithmetic still introduces rounding error.

A nominal simulation tick advances `timeScale / 60`. Base substeps are 4, 8 or 16; the actual count also respects a softened-encounter timescale:

```text
tau      = 0.2 sqrt(epsilon³ / maximumBodyMass)
substeps = max(ceil(timeScale × baseSubsteps), ceil(timeScale / (60 tau)))
h        = timeScale / (60 substeps)
```

This is a heuristic, not a local error estimate or an unconditional stability guarantee. Collective collapse, very long integrations or changed time settings can increase drift. Use more substeps and monitor diagnostics. The UI schedules nominal 60 Hz ticks without accumulating an unlimited backlog; slow hardware slows simulated time relative to wall time. Increasing time scale may increase work rather than make execution faster.

The cursor attractor adds `M d / (|d|² + max(epsilon, 0.12)²)^(3/2)`. It is an external source with no reaction force on a simulated body and can change energy, momentum and angular momentum. The HUD retains **EXTERNAL FORCING USED** after release until reset. Potential energy includes only internal body–body interactions; drift after external forcing is not an integrator-error measurement.

## GPU architecture

`GravityShaders.hpp` embeds GLSL 4.30 kernels and rendering shaders; `GpuApi.hpp` loads GL entry points directly through WGL. There is no GLAD, GLEW, GLFW, GLM or GUI framework.

| Stage | GPU operation |
|---|---|
| Force | Direct all-pairs `O(N²)` calculation. Workgroups of 128 load source bodies into shared-memory tiles and use compensated FP32 accumulation. Incomplete workgroups still reach every shared-memory barrier. |
| Drift and kick | Separate dispatches update positions and velocities. Storage barriers separate integration and force evaluation. |
| Initial cluster scaling | Rescale velocities using GPU-reduced kinetic and potential energy. |
| Diagnostics | Workgroup and final reductions calculate energy, linear/angular momentum, center of mass, bounds and invalid-value counts. |
| Trajectories | A GPU ring records up to 128 selected bodies across 256 ticks. A compute pass constructs chronological line segments and the attractor marker. A single step also records one sample. |
| Rendering | GPU position, velocity and acceleration buffers become vertex attributes. Computed trail vertices are rendered directly after a vertex-attribute memory barrier. |

Rendering does not require vertex-stage SSBO support beyond the OpenGL 4.3 minimum. Live CPU work consists of WinAPI events, initial-condition generation, camera matrices, dispatch orchestration and an **80-byte diagnostic readback** roughly twice per second. Initialization, reset and Fit view also read diagnostics. Ordinary integration performs no full-state CPU readback and no CPU force evaluation. Full readback is restricted to CSV export and verification. The double-precision CPU oracle runs only in `--gpu-test`.

The GPU timer reports the latest completed simulation tick, including trajectory and diagnostic compute passes but excluding drawing and CPU readback. It is asynchronous, may lag, and initially displays zero until a result is available. Reset clears it. Direct summation is intended for the supplied counts, not million-body simulations; there is no Barnes–Hut tree or fast multipole method.

## Diagnostics

The HUD displays body count, actual substeps, GPU time, rendering FPS, simulation time and normalized drift:

```text
energy drift   = |(K + U) - (K0 + U0)| / (K0 + |U0|)
momentum drift = |P - P0| / sum(i) m_i |v_i0|
angular drift  = |L - L0| / (sum(i) m_i |v_i0| × initial maximum radius)
```

Small denominator floors handle stationary initial states. Energy drift is shown as a percentage; momentum/angular drift are dimensionless. Energy uses `K0 + |U0|`, not the possibly near-zero signed total energy. Invalid values pause the application at the next status update and request reset. FP32 diagnostic sums do not have exact last-digit conservation.

## Verification

Build Release, then run `./TestGravity3D.ps1`. It creates a real OpenGL context, exercises production kernels, and writes `ValidationGravity3D/Gravity3D-tests.txt`, framebuffer captures and a sample CSV. Failure returns a nonzero exit code; the script requires a fresh `ALL PASSED` report. Test and smoke modes briefly open their own window without activating it and need a working interactive graphics session.

Coverage includes:

- Independent double-precision forces, potentials, energy and trajectories at 129 and 257 bodies, including partial workgroups.
- An analytic inclined softened binary, second-order convergence, two-period conservation and time reversal.
- One-body free flight, coincident softened bodies, self-energy exclusion and chronological trail-ring wraparound.
- GPU cluster energy-ratio scaling, deterministic resets, all four 3D scenes over 240 ticks, and 4,096/8,192 bodies at minimum softening and maximum time scale.
- External-force warnings, ray-plane placement, pointer release, native controls, color/trail rendering, camera projection, CSV export and the OpenGL error state.

`--smoke` performs a 180-frame default-scene integration/rendering check and writes `Lab05_smoke.txt` and `Lab05.bmp` in the current working directory. Checks do not exhaustively cover every possible encounter or manual save-dialog interaction. See `ValidationGravity3D/VALIDATION.md` for measured results and hardware coverage.

## Scope and references

This is an educational simulation of softened Newtonian point masses, not a calibrated astronomical prediction package. It does not model general relativity, cosmological expansion, radiation, gas, stellar evolution or collisions. Spatial motion is unbounded; camera clipping and zoom limits affect only visibility.

Reading references, not dependencies or bundled source code:

- [GPU Gems 3, Chapter 31: Fast N-Body Simulation](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda): shared-memory tiling for direct interactions. This application uses GLSL, not CUDA.
- [Khronos: Compute Shader](https://wikis.khronos.org/opengl/Compute_Shader): workgroups and synchronization.
- [Khronos: glMemoryBarrier](https://wikis.khronos.org/opengl/GLAPI/glMemoryBarrier): storage, readback and vertex-attribute visibility.

## Source map

| File | Responsibility |
|---|---|
| `Gravity3D.cpp` | GPU resource ownership, orchestration, native UI, interaction, CSV/capture and verification. |
| `GravityShaders.hpp` | Compute kernels and point/line rendering shaders. |
| `InitialConditions.hpp` | Seeded scenes, mass-centering and analytic binary test state. |
| `Math3D.hpp` | Vector/matrix types and perspective camera. |
| `GpuApi.hpp` | WGL context, explicit GL loading and shader diagnostics. |
| `05_GravityLab.vcxproj` | Visual Studio 2026 C++23 project. |

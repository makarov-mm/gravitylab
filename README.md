# Gravity Lab — 3D GPU N-body dynamics

[![license MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![C++ 23](https://img.shields.io/badge/C%2B%2B-23-00599C?logo=cplusplus&logoColor=white)
![OpenGL 4.3](https://img.shields.io/badge/OpenGL-4.3-5586A4?logo=opengl&logoColor=white)
![Windows](https://img.shields.io/badge/Windows-0078D6)

[![GitHub Sponsors](https://img.shields.io/github/sponsors/makarov-mm?style=flat&logo=github)](https://github.com/sponsors/makarov-mm)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/makarov-mm/)
[![Threads](https://img.shields.io/badge/Threads-000000?logo=threads&logoColor=white)](https://www.threads.net/@m.m.makarov)
[![Instagram](https://img.shields.io/badge/Instagram-E4405F?logo=instagram&logoColor=white)](https://www.instagram.com/m.m.makarov/)

![Screenshot](screenshot.png)

The settings column uses native Windows controls with flat themed painting, scrolling and keyboard navigation (`ModernUI.hpp`). Simulation shortcuts apply when the 3D canvas has focus; focused controls use their native keys.

A native Windows laboratory for **mutual gravitation in three spatial dimensions**. OpenGL compute shaders evaluate every body–body interaction, integrate motion, construct orbit trails, and reduce conservation diagnostics. A perspective camera makes the spatial structure visible. The application uses C++23, WinAPI/WGL and OpenGL 4.3 Core, with no third-party dependencies, downloaded assets, or external shader files.

## Build and run

1. Install **Visual Studio 2026**, **Desktop development with C++**, **MSVC v145**, and a Windows SDK.
2. Open `GravityLab.slnx`, select **Release | x64**, build and run `GravityLab`.
3. Alternatively, run `./Build.ps1` from PowerShell. The executable is `bin/x64/Release/GravityLab.exe`. Add `-Configuration Debug` to build Debug.

Both configurations target x64, use the static Microsoft C++ runtime and compile at warning level 4. The tested compiler is MSVC 14.51, using `/std:c++23preview` for C++23. Runtime requirements are Windows, an interactive desktop, and a graphics driver supporting **OpenGL 4.3 Core and compute shaders**. The application explicitly requests that context and reports initialization or shader errors instead of falling back to CPU simulation. The minimum window size is 1080 × 760 physical pixels; the default is 1360 × 1000, suitable for a 1080p or larger desktop.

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

This is a heuristic, not a local error estimate or an unconditional stability guarantee. Collective collapse, very long integrations or changed time settings can increase drift. Use more substeps and monitor diagnostics. The main loop accumulates real time and runs one tick per elapsed 1/60 s, at most one tick per rendered frame, so simulated time follows wall-clock time on any refresh rate without accumulating an unlimited backlog; slow hardware slows simulated time relative to wall time. Increasing time scale may increase work rather than make execution faster.

The cursor attractor adds `M d / (|d|² + max(epsilon, 0.12)²)^(3/2)`. It is an external source with no reaction force on a simulated body and can change energy, momentum and angular momentum. The HUD retains **EXTERNAL FORCING USED** after release until reset. Potential energy includes only internal body–body interactions; drift after external forcing is not an integrator-error measurement.

## GPU architecture

`GravityShaders.hpp` embeds GLSL 4.30 kernels and rendering shaders; `GpuApi.hpp` loads GL entry points directly through WGL. There is no GLAD, GLEW, GLFW, GLM or GUI framework.

| Stage | GPU operation |
|---|---|
| Force | Direct all-pairs `O(N²)` calculation. Workgroups of 128 load source bodies into shared-memory tiles and use compensated FP32 accumulation. Incomplete workgroups still reach every shared-memory barrier. The acceleration left by the last kick is reused at the start of the next tick; it is only re-evaluated when the cursor attractor changed. |
| Drift and kick | Separate dispatches update positions and velocities. Storage barriers separate integration and force evaluation. |
| Initial cluster scaling | Rescale velocities using GPU-reduced kinetic and potential energy. |
| Diagnostics | Workgroup and final reductions calculate energy, linear/angular momentum, center of mass, bounds and invalid-value counts. |
| Trajectories | A GPU ring records up to 128 selected bodies across 256 ticks. A compute pass constructs chronological line segments and the attractor marker. A single step also records one sample. |
| Rendering | GPU position, velocity and acceleration buffers become vertex attributes. Computed trail vertices are rendered directly after a vertex-attribute memory barrier. |

Rendering does not require vertex-stage SSBO support beyond the OpenGL 4.3 minimum. Two `std140` uniform blocks carry the parameters: `Params` (counts, trail ring state, timestep, softening, attractor and display settings; 80 bytes) and `View` (camera matrices; 128 bytes), mirrored by `gravity::Params` and `gravity::ViewParams` in `Model.hpp` and uploaded once per tick and once per frame. Live CPU work consists of WinAPI events, initial-condition generation, camera matrices, dispatch orchestration and an **80-byte diagnostic readback** roughly twice per second. Initialization, reset and Fit view also read diagnostics. Ordinary integration performs no full-state CPU readback and no CPU force evaluation. Full readback is restricted to CSV export.

The GPU timer reports the latest completed simulation tick, including trajectory and diagnostic compute passes but excluding drawing and CPU readback. It is asynchronous, may lag, and initially displays zero until a result is available. Reset clears it. Direct summation is intended for the supplied counts, not million-body simulations; there is no Barnes–Hut tree or fast multipole method.

## Diagnostics

The HUD displays body count, actual substeps, GPU time, rendering FPS, simulation time and normalized drift:

```text
energy drift   = |(K + U) - (K0 + U0)| / (K0 + |U0|)
momentum drift = |P - P0| / sum(i) m_i |v_i0|
angular drift  = |L - L0| / (sum(i) m_i |v_i0| × initial maximum radius)
```

Small denominator floors handle stationary initial states. Energy drift is shown as a percentage; momentum/angular drift are dimensionless. Energy uses `K0 + |U0|`, not the possibly near-zero signed total energy. Invalid values pause the application at the next status update and request reset. FP32 diagnostic sums do not have exact last-digit conservation.

## Scope and references

This is an educational simulation of softened Newtonian point masses, not a calibrated astronomical prediction package. It does not model general relativity, cosmological expansion, radiation, gas, stellar evolution or collisions. Spatial motion is unbounded; camera clipping and zoom limits affect only visibility.

Reading references, not dependencies or bundled source code:

- [GPU Gems 3, Chapter 31: Fast N-Body Simulation](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda): shared-memory tiling for direct interactions. This application uses GLSL, not CUDA.
- [Khronos: Compute Shader](https://wikis.khronos.org/opengl/Compute_Shader): workgroups and synchronization.
- [Khronos: glMemoryBarrier](https://wikis.khronos.org/opengl/GLAPI/glMemoryBarrier): storage, readback and vertex-attribute visibility.

## Source map

| File | Responsibility |
|---|---|
| `Main.cpp` | Entry point and the fixed-timestep main loop. |
| `App.hpp` / `App.cpp` | Native window, settings panel, camera and attractor interaction, status line and CSV dialog. |
| `Simulation.hpp` | GPU resource ownership, integration, trails, diagnostics, uniform blocks, rendering and export. |
| `Model.hpp` | Model constants, `Settings`, `Metrics`, the uniform-block structs and the body state container. |
| `GravityShaders.hpp` | GLSL chunks: compute kernels and point/line rendering shaders. |
| `InitialConditions.hpp` | Seeded scenes and mass-centering. |
| `Math3D.hpp` | Vector/matrix types and the orbiting perspective camera. |
| `GpuApi.hpp` | WGL context, the OpenGL 4.3 entry points and enumerants the lab uses, program building. |
| `ModernUI.hpp` | Flat themed painting and scrolling for the native settings controls. |
| `GravityLab.vcxproj` / `Common.props` | Visual Studio 2026 C++23 project and shared compiler settings. |
| `Build.ps1` | Command-line build script. |

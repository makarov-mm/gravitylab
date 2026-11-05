#pragma once
// Model constants and the GPU-visible records shared by the shaders, the simulation and the UI.
// The std140 structs mirror the uniform blocks in GravityShaders.hpp; the static_asserts pin
// their layout.
#include "Math3D.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gravity {
    using F4 = std::array<float, 4>;
    inline V3 xyz(const F4& p) {
        return { p[0], p[1], p[2] };
    }
    inline F4 vec4(V3 p, float w = 0) {
        return { p.x, p.y, p.z, w };
    }

    constexpr int maxBodies = 8192;
    constexpr int trackCapacity = 128;      // bodies with GPU orbit trails
    constexpr int historyLength = 256;      // trail samples per tracked body (a ring buffer)
    constexpr int markerVertices = 6;       // attractor cross: one segment per axis
    constexpr int tickRate = 60;            // nominal simulation ticks per second
    constexpr int workgroupSize = 128;      // layout(local_size_x) of every kernel
    constexpr float encounterTimescaleFactor = .2f; // substep cap: 0.2 sqrt(epsilon^3 / max mass)

    constexpr int workgroups(int invocations) {
        return (invocations + workgroupSize - 1) / workgroupSize;
    }

    enum class Scene : int { disk, encounter, threeBody, cluster };
    enum class ColorMode : int { population, speed, potential };

    struct Settings {
        int count = 4096;                 // bodies, including central masses (three-body: always 3)
        Scene scene = Scene::disk;
        int baseSubsteps = 8;             // 4, 8 or 16; the encounter timescale may raise the actual count
        ColorMode color = ColorMode::population;
        float timeScale = 1;              // simulated seconds per real second
        float softening = .06f;           // Plummer softening epsilon
        float initialSpeed = 1;           // velocity multiplier; energy ratio control for the cluster
        float pointSize = 3;              // pixels
        float attractorMass = 1;
        float depth = 0;                  // attractor plane offset along the view direction
        bool trails = true;
        bool external = false;            // the cursor attractor is active
        V3 attractor{};

        bool resetsOnChange(const Settings& other) const {
            return softening != other.softening || initialSpeed != other.initialSpeed;
        }
    };

    /// Positions (xyz, w mass) and velocities (xyz, w population id) of every body.
    struct State {
        std::vector<F4> positions, velocities;
    };

    /// 80-byte diagnostic summary produced by the GPU reductions (shaders::reduce / finalReduce).
    struct alignas(16) Metrics {
        F4 energy{};   // x: kinetic, y: internal potential, z: invalid records, w: total mass
        F4 momentum{}; // xyz: Σ m v, w: Σ m |v|
        F4 angular{};  // xyz: Σ m (x × v), w: max |x|
        F4 center{};   // xyz: Σ m x, w: max |v|
        F4 bounds{};   // x: max |a|, y: max |z|, z: min mass, w: max mass

        float kinetic() const {
            return energy[0];
        }
        float potential() const {
            return energy[1];
        }
        float invalid() const {
            return energy[2];
        }
        float mass() const {
            return energy[3];
        }
        float momentumScale() const {
            return momentum[3];
        }
        float maxRadius() const {
            return angular[3];
        }
        float maxMass() const {
            return bounds[3];
        }
    };

    /// Line vertex: trails, the attractor marker and the static reference grid.
    struct alignas(16) Line {
        F4 p{}, color{};
    };

    /// std140 mirror of shaders::paramsBlock (uniform binding 0).
    struct alignas(16) Params {
        std::int32_t count, trackCount, head, samples;
        std::int32_t showTrails, externalActive, colorMode;
        float dt;
        float softening, externalMass, initialSpeed, markerSize;
        V3 attractor;
        float pointSize;
        float maxPointSize;
        float padding[3];
    };

    /// std140 mirror of shaders::viewBlock (uniform binding 1).
    struct alignas(16) ViewParams {
        M4 view, projection;
    };

    static_assert(sizeof(Metrics) == 80 && sizeof(Line) == 32);
    static_assert(sizeof(Params) == 80 && offsetof(Params, attractor) == 48 && offsetof(Params, pointSize) == 60 &&
        offsetof(Params, maxPointSize) == 64);
    static_assert(sizeof(ViewParams) == 128);

    /// Window-space rectangle, in pixels from the bottom-left corner as OpenGL counts them.
    struct Viewport {
        int x, y, width, height;
    };
}

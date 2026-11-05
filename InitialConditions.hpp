#pragma once
// Seeded initial conditions for the four experiments, in a mass-centered, zero-momentum frame.
#include "Math3D.hpp"
#include "Model.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <random>
#include <vector>

namespace gravity {
    constexpr unsigned sceneSeed = 1729;

    /// Shifts positions and velocities so the center of mass rests at the origin.
    inline void centerState(State& state) {
        std::array<double, 3> center{}, momentum{};
        double mass = 0;
        for (size_t i = 0; i < state.positions.size(); ++i) {
            const double m = state.positions[i][3];
            mass += m;
            for (size_t k = 0; k < 3; ++k) {
                center[k] += m * state.positions[i][k];
                momentum[k] += m * state.velocities[i][k];
            }
        }
        for (size_t i = 0; i < state.positions.size(); ++i)
            for (size_t k = 0; k < 3; ++k) {
                state.positions[i][k] -= static_cast<float>(center[k] / mass);
                state.velocities[i][k] -= static_cast<float>(momentum[k] / mass);
            }
    }

    /// Deterministic uniform and normal variates from a fixed seed.
    class SceneRandom {
        std::mt19937 engine{ sceneSeed };

    public:
        double uniform() {
            return (static_cast<double>(engine()) + .5) / 4294967296.;
        }
        float normal() {
            return static_cast<float>(std::sqrt(-2 * std::log(uniform())) * std::cos(2 * std::numbers::pi * uniform()));
        }
    };

    namespace scenes {
        /// Masses 1, 0.7 and 0.5: a tight inner pair on an inclined outer orbit. Always three bodies.
        inline void threeBody(State& state, float epsilon) {
            auto add = [&](V3 p, V3 v, float mass, int group) {
                state.positions.push_back(vec4(p, mass));
                state.velocities.push_back(vec4(v, static_cast<float>(group)));
                };
            const float inner = .5f, outer = 2.2f, pairMass = 1.7f;
            const float innerOmega = std::sqrt(pairMass / std::pow(inner * inner + epsilon * epsilon, 1.5f));
            const float outerOmega = std::sqrt(2.2f / std::pow(outer * outer + epsilon * epsilon, 1.5f));
            const V3 innerDirection{ 0, .35f, std::sqrt(1 - .35f * .35f) }, outerDirection{ 0, .92f, -std::sqrt(1 - .92f * .92f) };
            const V3 center{ -.5f, 0, 0 }, drift = outerDirection * (-.5f * outerOmega);
            add(center + V3{ -inner * .7f / pairMass, 0, 0 }, drift + innerDirection * (-inner * .7f / pairMass * innerOmega), 1, 0);
            add(center + V3{ inner / pairMass, 0, 0 }, drift + innerDirection * (inner / pairMass * innerOmega), .7f, 1);
            add({ 1.7f, 0, 0 }, outerDirection * (1.7f * outerOmega), .5f, 2);
        }

        /// Truncated Plummer-like positions with isotropic velocities; the GPU then sets the energy ratio.
        inline void cluster(State& state, int count, SceneRandom& random) {
            const float scale = .55f, truncation = 2.4f;
            for (int i = 0; i < count; ++i) {
                float r;
                do {
                    r = scale / std::sqrt(static_cast<float>(std::pow(random.uniform(), -2. / 3) - 1));
                } while (r > truncation);
                const V3 direction = V3{ random.normal(), random.normal(), random.normal() }.normalized();
                const float dispersion = std::pow(1 + r * r / (scale * scale), -.25f);
                state.positions.push_back(vec4(direction * r, 1.f / static_cast<float>(count)));
                state.velocities.push_back(vec4(V3{ random.normal(), random.normal(), random.normal() } * dispersion, 2));
            }
        }

        /// One or two thick, inclined disks: a central mass of 1 plus stars of total mass 0.15 each.
        inline void disks(State& state, int count, int diskCount, float epsilon, SceneRandom& random) {
            const float innerRadius = .18f, starMass = .15f;
            auto add = [&](V3 p, V3 v, float mass, int group) {
                state.positions.push_back(vec4(p, mass));
                state.velocities.push_back(vec4(v, static_cast<float>(group)));
                };
            for (int disk = 0; disk < diskCount; ++disk) {
                const V3 center = diskCount == 1 ? V3{} : V3{ disk == 0 ? -1.3f : 1.3f, 0, disk == 0 ? -.15f : .15f };
                const V3 drift = diskCount == 1 ? V3{} : V3{ disk == 0 ? .12f : -.12f, 0, disk == 0 ? .25f : -.25f };
                add(center, drift, 1, disk);
            }
            for (int disk = 0; disk < diskCount; ++disk) {
                const int stars = (count - diskCount) / diskCount + (disk < (count - diskCount) % diskCount ? 1 : 0);
                const V3 center = xyz(state.positions[static_cast<size_t>(disk)]);
                const V3 drift = xyz(state.velocities[static_cast<size_t>(disk)]);
                const float inclination = diskCount == 1 ? -.25f : (disk == 0 ? .28f : 1.05f);
                const V3 u{ 1, 0, 0 }, v{ 0, std::sin(inclination), std::cos(inclination) }, normalAxis = u.cross(v);
                for (int i = 0; i < stars; ++i) {
                    const float phase = static_cast<float>(2 * std::numbers::pi * random.uniform());
                    const float r = innerRadius + (1 - innerRadius) * std::sqrt(static_cast<float>(random.uniform()));
                    const V3 radial = u * std::cos(phase) + v * std::sin(phase);
                    const V3 tangent = u * (-std::sin(phase)) + v * std::cos(phase);
                    // Approximately circular speed for the central mass plus the enclosed disk mass.
                    const float enclosed =
                        1 + starMass * std::clamp((r * r - innerRadius * innerRadius) / (1 - innerRadius * innerRadius), 0.f, 1.f);
                    const float speed = std::sqrt(enclosed * r * r / std::pow(r * r + epsilon * epsilon, 1.5f));
                    const float thickness = .035f * random.normal(), verticalDispersion = .015f * random.normal();
                    add(center + radial * r + normalAxis * thickness, drift + tangent * speed + normalAxis * verticalDispersion,
                        starMass / static_cast<float>(stars), disk);
                }
            }
        }
    }

    /// Builds the selected experiment. The speed multiplier applies to every scene except the cluster,
    /// whose velocities are rescaled on the GPU to the requested energy ratio.
    inline State makeState(Scene scene, int count, float epsilon, float speed) {
        State state;
        SceneRandom random;
        switch (scene) {
        case Scene::threeBody:
            scenes::threeBody(state, epsilon);
            break;
        case Scene::cluster:
            scenes::cluster(state, count, random);
            break;
        case Scene::encounter:
            scenes::disks(state, count, 2, epsilon, random);
            break;
        case Scene::disk:
        default:
            scenes::disks(state, count, 1, epsilon, random);
            break;
        }
        centerState(state);
        if (scene != Scene::cluster)
            for (auto& v : state.velocities)
                for (size_t k = 0; k < 3; ++k)
                    v[k] *= speed;
        return state;
    }
}

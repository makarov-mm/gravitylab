#pragma once
#include "Math3D.hpp"
#include <random>
#include <vector>
namespace gravity {
using F4 = std::array<float, 4>;
inline V3 xyz(const F4 &p) {
    return {p[0], p[1], p[2]};
}
inline F4 vec4(V3 p, float w = 0) {
    return {p.x, p.y, p.z, w};
}
struct State {
    std::vector<F4> positions, velocities;
};
inline void centerState(State &state) {
    std::array<double, 3> center{}, momentum{};
    double mass = 0;
    for (size_t i = 0; i < state.positions.size(); ++i) {
        double m = state.positions[i][3];
        mass += m;
        for (int k = 0; k < 3; ++k) {
            center[k] += m * state.positions[i][k];
            momentum[k] += m * state.velocities[i][k];
        }
    }
    for (size_t i = 0; i < state.positions.size(); ++i)
        for (int k = 0; k < 3; ++k) {
            state.positions[i][k] -= static_cast<float>(center[k] / mass);
            state.velocities[i][k] -= static_cast<float>(momentum[k] / mass);
        }
}
inline State binary(float epsilon) {
    State state;
    V3 direction{0, .6f, .8f};
    float omega = std::sqrt(2 / std::pow(1 + epsilon * epsilon, 1.5f));
    state.positions = {F4{-.5f, 0, 0, 1}, F4{.5f, 0, 0, 1}};
    state.velocities = {vec4(direction * (-.5f * omega), 0), vec4(direction * (.5f * omega), 1)};
    return state;
}
inline State makeState(int scene, int count, float epsilon, float speed) {
    State state;
    auto add = [&](V3 p, V3 v, float mass, int group) {
        state.positions.push_back(vec4(p, mass));
        state.velocities.push_back(vec4(v, static_cast<float>(group)));
    };
    std::mt19937 rng(1729);
    auto uniform = [&]() { return (static_cast<double>(rng()) + .5) / 4294967296.; };
    auto normal = [&]() {
        return static_cast<float>(std::sqrt(-2 * std::log(uniform())) *
                                  std::cos(2 * std::numbers::pi * uniform()));
    };
    if (scene == 2) {
        const float inner = .5f, outer = 2.2f;
        float innerOmega = std::sqrt(1.7f / std::pow(inner * inner + epsilon * epsilon, 1.5f));
        float outerOmega = std::sqrt(2.2f / std::pow(outer * outer + epsilon * epsilon, 1.5f));
        V3 innerDirection{0, .35f, std::sqrt(1 - .35f * .35f)},
            outerDirection{0, .92f, -std::sqrt(1 - .92f * .92f)};
        V3 center{-.5f, 0, 0}, drift = outerDirection * (-.5f * outerOmega);
        add(center + V3{-inner * .7f / 1.7f, 0, 0},
            drift + innerDirection * (-inner * .7f / 1.7f * innerOmega), 1, 0);
        add(center + V3{inner / 1.7f, 0, 0}, drift + innerDirection * (inner / 1.7f * innerOmega), .7f, 1);
        add({1.7f, 0, 0}, outerDirection * (1.7f * outerOmega), .5f, 2);
    } else if (scene == 3) {
        // Truncated Plummer-like positions. The GPU subsequently sets the virial ratio.
        for (int i = 0; i < count; ++i) {
            float r;
            do {
                r = .55f / std::sqrt(static_cast<float>(std::pow(uniform(), -2. / 3) - 1));
            } while (r > 2.4f);
            V3 direction{normal(), normal(), normal()};
            direction = direction.normalized();
            float dispersion = std::pow(1 + r * r / (.55f * .55f), -.25f);
            add(direction * r, V3{normal(), normal(), normal()} * dispersion, 1.f / count, 2);
        }
    } else {
        int disks = scene == 1 ? 2 : 1;
        for (int disk = 0; disk < disks; ++disk) {
            V3 center = disks == 1 ? V3{} : V3{disk == 0 ? -1.3f : 1.3f, 0, disk == 0 ? -.15f : .15f};
            V3 drift = disks == 1 ? V3{} : V3{disk == 0 ? .12f : -.12f, 0, disk == 0 ? .25f : -.25f};
            add(center, drift, 1, disk);
        }
        for (int disk = 0; disk < disks; ++disk) {
            int stars = (count - disks) / disks + (disk < (count - disks) % disks ? 1 : 0);
            V3 center = xyz(state.positions[disk]), drift = xyz(state.velocities[disk]);
            float inclination = disks == 1 ? -.25f : (disk == 0 ? .28f : 1.05f);
            V3 u{1, 0, 0}, v{0, std::sin(inclination), std::cos(inclination)}, normalAxis = u.cross(v);
            for (int i = 0; i < stars; ++i) {
                float phase = static_cast<float>(2 * std::numbers::pi * uniform());
                float r = .18f + .82f * std::sqrt(static_cast<float>(uniform()));
                V3 radial = u * std::cos(phase) + v * std::sin(phase);
                V3 tangent = u * (-std::sin(phase)) + v * std::cos(phase);
                float enclosed = 1 + .15f * std::clamp((r * r - .18f * .18f) / (1 - .18f * .18f), 0.f, 1.f);
                float velocity = std::sqrt(enclosed * r * r / std::pow(r * r + epsilon * epsilon, 1.5f));
                add(center + radial * r + normalAxis * (.035f * normal()),
                    drift + tangent * velocity + normalAxis * (.015f * normal()), .15f / stars, disk);
            }
        }
    }
    centerState(state);
    if (scene != 3)
        for (auto &v : state.velocities)
            for (int k = 0; k < 3; ++k)
                v[k] *= speed;
    return state;
}
} // namespace gravity

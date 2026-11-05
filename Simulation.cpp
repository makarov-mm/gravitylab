#include "Lab.hpp"
#include <format>
namespace physics {
namespace {
class Gravity final : public Lab {
    struct Body {
        Vec2 p, v;
        float mass;
        int group;
    };
    std::vector<Body> bodies;
    std::vector<Vec2> accelerations;
    double initialEnergy{};
    float time{};
    std::vector<std::vector<Vec2>> trails;
    void forces() {
        accelerations.assign(bodies.size(), {});
        for (size_t i = 0; i < bodies.size(); ++i)
            for (size_t j = i + 1; j < bodies.size(); ++j) {
                Vec2 d = bodies[j].p - bodies[i].p;
                float r2 = d.dot(d) + .0004f;
                Vec2 f = d * (.035f / (r2 * std::sqrt(r2)));
                accelerations[i] += f * bodies[j].mass;
                accelerations[j] += f * (-bodies[i].mass);
            }
    }
    double energy() const {
        double e = 0;
        for (size_t i = 0; i < bodies.size(); ++i) {
            e += .5 * bodies[i].mass * bodies[i].v.dot(bodies[i].v);
            for (size_t j = i + 1; j < bodies.size(); ++j) {
                Vec2 d = bodies[j].p - bodies[i].p;
                e -= .035 * bodies[i].mass * bodies[j].mass / std::sqrt(d.dot(d) + .0004f);
            }
        }
        return e;
    }

  public:
    Gravity() {
        reset();
    }
    Description describe() const override {
        return {L"05 / Gravity Lab",
                L"Mutual softened gravity with a kick-drift-kick leapfrog integrator.",
                {L"Orbiting disk", L"Colliding disks", L"Three bodies"},
                {L"Time scale", L"View zoom"},
                L"Left hold: attract bodies\nExternal force changes total energy.\nBodies can leave the "
                L"viewing area."};
    }
    void reset() override {
        bodies.clear();
        trails.clear();
        time = 0;
        std::mt19937 rng(7);
        if (mode == 2) {
            bodies = {{{.3f, .5f}, {.03f, -.12f}, 1, 0},
                      {{.7f, .5f}, {.03f, .12f}, 1, 1},
                      {{.5f, .78f}, {-.06f, 0}, .4f, 2}};
        } else {
            int disks = mode == 1 ? 2 : 1;
            for (int disk = 0; disk < disks; ++disk) {
                Vec2 center{disks == 1 ? .5f : (disk == 0 ? .28f : .72f), .5f};
                Vec2 drift{0, disks == 1 ? 0.f : (disk == 0 ? .09f : -.09f)};
                bodies.push_back({center, drift, 1, disk});
                for (int i = 0; i < 128; ++i) {
                    float a = randomUnit(rng) * 2 * pi, r = .055f + randomUnit(rng) * .18f;
                    Vec2 d{std::cos(a), std::sin(a)};
                    float speed = std::sqrt(.035f * r * r / std::pow(r * r + .0004f, 1.5f));
                    bodies.push_back({center + d * r, drift + Vec2{-d.y, d.x} * speed, .0005f, disk});
                }
            }
        }
        initialEnergy = energy();
        trails.resize(bodies.size());
    }
    void step(float dt, const Input &in) override {
        float h = dt * (.1f + parameters[0] * 1.4f) / 4;
        for (int s = 0; s < 4; ++s) {
            forces();
            for (size_t i = 0; i < bodies.size(); ++i) {
                auto &b = bodies[i];
                b.v += accelerations[i] * (h * .5f);
                if (in.left) {
                    float zoom = .6f + parameters[1] * 1.8f;
                    Vec2 world = (in.mouse - Vec2{.5f, .5f}) / zoom + Vec2{.5f, .5f};
                    Vec2 d = world - b.p;
                    b.v += d * (h * .03f / std::pow(d.dot(d) + .005f, 1.5f));
                }
                b.p += b.v * h;
            }
            forces();
            for (size_t i = 0; i < bodies.size(); ++i)
                bodies[i].v += accelerations[i] * (h * .5f);
            time += h;
        }
        for (size_t i = 0; i < bodies.size(); ++i) {
            trails[i].push_back(bodies[i].p);
            if (trails[i].size() > 90)
                trails[i].erase(trails[i].begin());
        }
    }
    void render(Canvas &c) const override {
        c.clear();
        float zoom = .6f + parameters[1] * 1.8f;
        auto view = [&](Vec2 p) { return (p - Vec2{.5f, .5f}) * zoom + Vec2{.5f, .5f}; };
        for (size_t i = 0; i < bodies.size(); ++i) {
            auto &b = bodies[i];
            Color color = b.group == 0   ? Color{.25f, .75f, 1}
                          : b.group == 1 ? Color{1, .5f, .2f}
                                         : Color{.6f, 1, .4f};
            if (mode == 2 || b.mass > 0.1f)
                for (size_t j = 1; j < trails[i].size(); ++j)
                    c.line(view(trails[i][j - 1]), view(trails[i][j]),
                           mix({.02f, .03f, .05f}, color, static_cast<float>(j) / trails[i].size() * .5f));
            Vec2 p = view(b.p);
            if (p.x > -.02f && p.x < 1.02f && p.y > -.02f && p.y < 1.02f)
                c.dot(p, b.mass > .1f ? .009f : .002f, color);
        }
    }
    std::wstring status() const override {
        return std::format(L"{} bodies | energy drift {:.3f}% | time {:.2f}", bodies.size(),
                           100 * (energy() - initialEnergy) / std::max(std::abs(initialEnergy), 1e-9), time);
    }
    bool healthy() const override {
        for (auto &b : bodies)
            if (!finite(b.p.x) || !finite(b.p.y) || !finite(b.v.x) || !finite(b.v.y))
                return false;
        return true;
    }
    double validationError() const override {
        return std::abs(energy() - initialEnergy) / std::max(std::abs(initialEnergy), 1e-9);
    }
};
} // namespace
std::unique_ptr<Lab> makeGravity() {
    return std::make_unique<Gravity>();
}
} // namespace physics

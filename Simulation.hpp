#pragma once
// GPU-resident N-body integration: positions, velocities, accelerations, trail history and the
// diagnostics live on the GPU; the CPU generates initial conditions, orchestrates dispatches and
// reads back an 80-byte summary.
#include "GpuApi.hpp"
#include "GravityShaders.hpp"
#include "InitialConditions.hpp"
#include "Math3D.hpp"
#include "Model.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gravity {
    class Simulation {
    public:
        Settings settings;
        Metrics metrics{}, baseline{}; // latest readback and the values at reset, for drift
        double time = 0;               // simulated time
        std::uint64_t steps = 0;       // integrator substeps since reset
        float gpuMs = 0;               // most recently completed timing of one tick
        bool externalUsed = false;     // the attractor has acted since reset: invariants no longer hold

        explicit Simulation(GpuApi& api) : gpu(api) {
            auto kernel = [&](std::string_view body, const char* label) {
                return gpu.program({ { gl::COMPUTE_SHADER,
                                     { shaders::version, shaders::computePrelude, shaders::paramsBlock, shaders::helpers, body } } },
                    label);
                };
            auto reduction = [&](std::string_view body, const char* label) {
                return gpu.program({ { gl::COMPUTE_SHADER,
                                     { shaders::version, shaders::computePrelude, shaders::paramsBlock, shaders::helpers,
                                      shaders::reductionHelpers, body } } },
                    label);
                };
            programs.force = kernel(shaders::force, "Tiled mutual gravity");
            programs.drift = kernel(shaders::drift, "Half kick and drift");
            programs.kick = kernel(shaders::kick, "Second half kick");
            programs.normalize = kernel(shaders::normalize, "Initial energy-ratio scaling");
            programs.reduce = reduction(shaders::reduce, "Conservation diagnostics");
            programs.finalReduce = reduction(shaders::finalReduce, "Final reduction");
            programs.record = kernel(shaders::record, "GPU trajectory history");
            programs.pack = kernel(shaders::packLines, "GPU trajectory geometry");
            programs.points = gpu.program(
                { { gl::VERTEX_SHADER,
                  { shaders::version, shaders::paramsBlock, shaders::viewBlock, shaders::helpers, shaders::pointVertex } },
                 { gl::FRAGMENT_SHADER,{ shaders::version, shaders::pointFragment } } },
                "Particle renderer");
            programs.lines = gpu.program({ { gl::VERTEX_SHADER,{ shaders::version, shaders::viewBlock, shaders::lineVertex } },
                                          { gl::FRAGMENT_SHADER,{ shaders::version, shaders::lineFragment } } },
                "Line renderer");

            buffers.positions = gpu.buffer(gl::SHADER_STORAGE_BUFFER, 0, sizeof(F4), gl::DYNAMIC_COPY);
            buffers.velocities = gpu.buffer(gl::SHADER_STORAGE_BUFFER, 1, sizeof(F4), gl::DYNAMIC_COPY);
            buffers.accelerations = gpu.buffer(gl::SHADER_STORAGE_BUFFER, 2, sizeof(F4), gl::DYNAMIC_COPY);
            buffers.history = gpu.buffer(gl::SHADER_STORAGE_BUFFER, 3, sizeof(F4), gl::DYNAMIC_COPY);
            buffers.tracks = gpu.buffer(gl::SHADER_STORAGE_BUFFER, 4, sizeof(std::uint32_t), gl::DYNAMIC_COPY);
            buffers.metrics = gpu.buffer(gl::SHADER_STORAGE_BUFFER, 5, sizeof(Metrics), gl::DYNAMIC_COPY);
            buffers.lines = gpu.buffer(gl::SHADER_STORAGE_BUFFER, 6, sizeof(Line), gl::DYNAMIC_COPY);
            buffers.params = gpu.buffer(gl::UNIFORM_BUFFER, 0, sizeof(Params), gl::DYNAMIC_DRAW);
            buffers.view = gpu.buffer(gl::UNIFORM_BUFFER, 1, sizeof(ViewParams), gl::DYNAMIC_DRAW);
            gpu.GenBuffers(1, &buffers.grid);
            gpu.GenQueries(1, &query);
            for (GLuint* vao : { &vaos.bodies, &vaos.lines, &vaos.grid })
                gpu.GenVertexArrays(1, vao);
            gpu.BindVertexArray(vaos.bodies);
            attribute(0, buffers.positions, sizeof(F4));
            attribute(1, buffers.velocities, sizeof(F4));
            attribute(2, buffers.accelerations, sizeof(F4));
            gpu.BindVertexArray(vaos.lines);
            attribute(0, buffers.lines, sizeof(Line), offsetof(Line, p));
            attribute(1, buffers.lines, sizeof(Line), offsetof(Line, color));
            gpu.BindVertexArray(vaos.grid);
            attribute(0, buffers.grid, sizeof(Line), offsetof(Line, p));
            attribute(1, buffers.grid, sizeof(Line), offsetof(Line, color));
            buildGrid();
            float range[2]{};
            glGetFloatv(gl::ALIASED_POINT_SIZE_RANGE, range);
            maxPointSize = std::max(1.f, range[1]);
            reset();
        }
        ~Simulation() {
            gpu.DeleteQueries(1, &query);
            for (GLuint vao : {vaos.bodies, vaos.lines, vaos.grid})
                gpu.DeleteVertexArrays(1, &vao);
            for (GLuint buffer : {buffers.positions, buffers.velocities, buffers.accelerations, buffers.history,
                buffers.tracks, buffers.metrics, buffers.lines, buffers.params, buffers.view,
                buffers.grid})
                gpu.DeleteBuffers(1, &buffer);
            for (GLuint program : {programs.force, programs.drift, programs.kick, programs.normalize, programs.reduce,
                programs.finalReduce, programs.record, programs.pack, programs.points, programs.lines})
                gpu.DeleteProgram(program);
        }
        Simulation(const Simulation&) = delete;
        Simulation& operator=(const Simulation&) = delete;

        int count() const {
            return bodies;
        }

        // Base substeps per tick, raised when the softened encounter timescale demands it.
        int substeps() const {
            const float tau = encounterTimescaleFactor *
                std::sqrt(settings.softening * settings.softening * settings.softening / std::max(maximumMass, 1e-9f));
            return std::max(static_cast<int>(std::ceil(settings.timeScale * static_cast<float>(settings.baseSubsteps))),
                static_cast<int>(std::ceil(settings.timeScale / (tickRate * tau))));
        }

        float stepSize() const {
            return settings.timeScale / (tickRate * static_cast<float>(substeps()));
        }

        // Regenerates the selected experiment and clears time, trails and the conservation baseline.
        void reset() {
            load(makeState(settings.scene, settings.count, settings.softening, settings.initialSpeed),
                settings.scene == Scene::cluster);
        }

        // Advances one nominal tick (timeScale / 60) with the current substep count, or `substepCount`
        // substeps when given. The tick is timed with a GPU query; trails and diagnostics are updated.
        void tick(int substepCount = 0) {
            if (substepCount <= 0)
                substepCount = substeps();
            const float h = stepSize();
            pollTimer();
            const bool timing = !timerPending;
            if (timing)
                gpu.BeginQuery(gl::TIME_ELAPSED, query);
            // Advance the trail ring first so the parameters carry the slot this tick records into.
            head = (head + 1) % historyLength;
            samples = std::min(samples + 1, historyLength);
            uploadParams(h);
            // The acceleration buffer holds the force at the current positions unless the external
            // attractor changed since it was evaluated; recomputing it is one extra O(N^2) pass.
            if (forceStale())
                evaluateForce();
            for (int i = 0; i < substepCount; ++i) {
                dispatch(programs.drift, bodies);
                evaluateForce();
                dispatch(programs.kick, bodies);
            }
            steps += static_cast<std::uint64_t>(substepCount);
            time += static_cast<double>(h) * substepCount;
            externalUsed = externalUsed || settings.external;
            dispatch(programs.record, tracked);
            reduceDiagnostics();
            if (timing) {
                gpu.EndQuery(gl::TIME_ELAPSED);
                timerPending = true;
            }
        }

        // Runs the diagnostic reductions and reads back the 80-byte summary (a GPU sync point).
        void measure() {
            uploadParams(stepSize());
            reduceDiagnostics();
            gpu.MemoryBarrier(gl::BUFFER_UPDATE_BARRIER_BIT);
            gpu.BindBuffer(gl::SHADER_STORAGE_BUFFER, buffers.metrics);
            gpu.GetBufferSubData(gl::SHADER_STORAGE_BUFFER, 0, sizeof(metrics), &metrics);
        }

        bool healthy() const {
            return metrics.invalid() == 0 && std::isfinite(metrics.kinetic()) && std::isfinite(metrics.potential()) &&
                metrics.mass() > 0 && metrics.bounds[2] > 0;
        }

        // |E - E0| / (K0 + |U0|): the signed total energy can be near zero, so it is not the scale.
        double energyError() const {
            return std::abs((metrics.kinetic() + metrics.potential()) - (baseline.kinetic() + baseline.potential())) /
                std::max(1e-12f, baseline.kinetic() + std::abs(baseline.potential()));
        }

        double momentumError() const {
            return (xyz(metrics.momentum) - xyz(baseline.momentum)).length() / std::max(1e-6f, baseline.momentumScale());
        }

        double angularError() const {
            return (xyz(metrics.angular) - xyz(baseline.angular)).length() /
                std::max(1e-6f, baseline.momentumScale() * baseline.maxRadius());
        }

        V3 center() const {
            return xyz(metrics.center) * (1 / std::max(1e-12f, metrics.mass()));
        }

        // Writes every body: population, mass, position and full-time velocity.
        void exportState(const std::filesystem::path& path) {
            const State state = snapshot();
            std::string text;
            text.reserve(state.positions.size() * 96);
            auto out = std::back_inserter(text);
            std::format_to(out, "# Gravity Lab 3D; normalized units; G=1; softened point masses\n");
            std::format_to(out, "# time={}, softening={}, external_forcing_used={}\n", time, settings.softening,
                externalUsed ? 1 : 0);
            std::format_to(out, "id,group,mass,x,y,z,vx,vy,vz\n");
            for (std::size_t i = 0; i < state.positions.size(); ++i) {
                const auto& p = state.positions[i];
                const auto& v = state.velocities[i];
                std::format_to(out, "{},{},{},{},{},{},{},{},{}\n", i, static_cast<int>(v[3]), p[3], p[0], p[1], p[2], v[0],
                    v[1], v[2]);
            }
            std::ofstream file(path);
            file.write(text.data(), static_cast<std::streamsize>(text.size()));
            if (!file)
                throw std::runtime_error("Unable to write snapshot CSV.");
        }

        // Builds the trail geometry on the GPU, then draws the grid, trails, marker and bodies.
        void draw(const Camera& camera, const Viewport& canvas) {
            uploadParams(stepSize(), camera.distance * .018f);
            const int lineCount = (settings.trails ? tracked * (samples - 1) * 2 : 0) + markerVertices;
            dispatch(programs.pack, lineCount);
            gpu.MemoryBarrier(gl::VERTEX_ATTRIB_ARRAY_BARRIER_BIT); // compute output becomes vertex attributes
            uploadView(camera, static_cast<float>(canvas.width) / static_cast<float>(canvas.height));

            glViewport(canvas.x, canvas.y, canvas.width, canvas.height);
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            gpu.UseProgram(programs.lines);
            gpu.BindVertexArray(vaos.grid);
            glDrawArrays(GL_LINES, 0, gridVertices);
            gpu.BindVertexArray(vaos.lines);
            glDrawArrays(GL_LINES, 0, lineCount);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE); // additive glow
            glEnable(gl::PROGRAM_POINT_SIZE);
            gpu.UseProgram(programs.points);
            gpu.BindVertexArray(vaos.bodies);
            glDrawArrays(GL_POINTS, 0, bodies);
            glDisable(GL_BLEND);
        }

    private:
        GpuApi& gpu;

        struct {
            GLuint force{}, drift{}, kick{}, normalize{}, reduce{}, finalReduce{}, record{}, pack{}, points{}, lines{};
        } programs;

        struct {
            GLuint positions{}, velocities{}, accelerations{}, history{}, tracks{}, metrics{}, lines{}, params{}, view{},
                grid{};
        } buffers;

        struct {
            GLuint bodies{}, lines{}, grid{};
        } vaos;

        GLuint query{};
        int bodies = 0, tracked = 0;      // body count and number of trailed bodies
        int head = 0, samples = 1;        // trail ring write slot and valid sample count
        int gridVertices = 0;
        float maximumMass = 1, maxPointSize = 64;
        bool timerPending = false;
        struct {
            bool active = false;
            V3 position{};
            float mass = 0;
        } lastForceAttractor; // attractor settings used by the last force evaluation

        template <class T> static std::ptrdiff_t bytes(const std::vector<T>& data) {
            return static_cast<std::ptrdiff_t>(data.size() * sizeof(T));
        }

        void allocate(GLuint buffer, std::size_t size, const void* data = nullptr) {
            gpu.BindBuffer(gl::SHADER_STORAGE_BUFFER, buffer);
            gpu.BufferData(gl::SHADER_STORAGE_BUFFER, static_cast<std::ptrdiff_t>(size), data, gl::DYNAMIC_COPY);
        }

        void attribute(GLuint slot, GLuint buffer, std::size_t stride, std::size_t offset = 0) {
            gpu.BindBuffer(gl::ARRAY_BUFFER, buffer);
            gpu.EnableVertexAttribArray(slot);
            gpu.VertexAttribPointer(slot, 4, GL_FLOAT, GL_FALSE, static_cast<GLsizei>(stride),
                reinterpret_cast<const void*>(offset));
        }

        std::vector<F4> read(GLuint buffer, int n) {
            std::vector<F4> data(static_cast<std::size_t>(n));
            gpu.MemoryBarrier(gl::BUFFER_UPDATE_BARRIER_BIT);
            gpu.BindBuffer(gl::SHADER_STORAGE_BUFFER, buffer);
            gpu.GetBufferSubData(gl::SHADER_STORAGE_BUFFER, 0, bytes(data), data.data());
            return data;
        }

        State snapshot() {
            return { read(buffers.positions, bodies), read(buffers.velocities, bodies) };
        }

        void dispatch(GLuint program, int invocations) {
            gpu.UseProgram(program);
            gpu.DispatchCompute(static_cast<GLuint>(workgroups(invocations)), 1, 1);
            gpu.MemoryBarrier(gl::SHADER_STORAGE_BARRIER_BIT);
        }

        void uploadParams(float dt, float markerSize = 0) {
            const Params params{
                .count = bodies,
                .trackCount = tracked,
                .head = head,
                .samples = samples,
                .showTrails = settings.trails ? 1 : 0,
                .externalActive = settings.external ? 1 : 0,
                .colorMode = std::to_underlying(settings.color),
                .dt = dt,
                .softening = settings.softening,
                .externalMass = settings.attractorMass,
                .initialSpeed = settings.initialSpeed,
                .markerSize = markerSize,
                .attractor = settings.attractor,
                .pointSize = settings.pointSize,
                .maxPointSize = maxPointSize,
                .padding = {},
            };
            gpu.BindBuffer(gl::UNIFORM_BUFFER, buffers.params);
            gpu.BufferSubData(gl::UNIFORM_BUFFER, 0, sizeof(params), &params);
        }

        void uploadView(const Camera& camera, float aspect) {
            const ViewParams view{ .view = camera.view(), .projection = perspective(aspect) };
            gpu.BindBuffer(gl::UNIFORM_BUFFER, buffers.view);
            gpu.BufferSubData(gl::UNIFORM_BUFFER, 0, sizeof(view), &view);
        }

        bool forceStale() const {
            const bool active = settings.external;
            if (active != lastForceAttractor.active)
                return true;
            return active && (settings.attractor.x != lastForceAttractor.position.x ||
                settings.attractor.y != lastForceAttractor.position.y ||
                settings.attractor.z != lastForceAttractor.position.z ||
                settings.attractorMass != lastForceAttractor.mass);
        }

        void evaluateForce() {
            dispatch(programs.force, bodies);
            lastForceAttractor = { settings.external, settings.attractor, settings.attractorMass };
        }

        void reduceDiagnostics() {
            dispatch(programs.reduce, bodies);
            dispatch(programs.finalReduce, workgroupSize);
        }

        // Uploads a state, evaluates the first force, optionally rescales the cluster energies and
        // records the conservation baseline.
        void load(const State& state, bool virialize) {
            bodies = static_cast<int>(state.positions.size());
            if (bodies < 1 || bodies > maxBodies || state.positions.size() != state.velocities.size() ||
                settings.softening <= 0)
                throw std::runtime_error("Invalid body count, state or softening.");
            if (timerPending) {
                std::uint64_t ignored{};
                gpu.GetQueryObjectui64v(query, gl::QUERY_RESULT, &ignored); // drain before reuse
                timerPending = false;
            }
            gpuMs = 0;
            time = 0;
            steps = 0;
            head = 0;
            samples = 1;
            externalUsed = false;
            settings.external = false;
            const std::size_t n = static_cast<std::size_t>(bodies);
            allocate(buffers.positions, n * sizeof(F4), state.positions.data());
            allocate(buffers.velocities, n * sizeof(F4), state.velocities.data());
            allocate(buffers.accelerations, n * sizeof(F4));
            // Trails follow the central masses and an even spread of the remaining bodies.
            tracked = std::min(bodies, trackCapacity);
            std::vector<std::uint32_t> ids(static_cast<std::size_t>(tracked));
            for (int i = 0; i < tracked; ++i)
                ids[static_cast<std::size_t>(i)] =
                static_cast<std::uint32_t>(i < 3 ? i : i * (bodies - 1) / (tracked - 1));
            allocate(buffers.tracks, bytes(ids), ids.data());
            allocate(buffers.history, static_cast<std::size_t>(historyLength) * static_cast<std::size_t>(tracked) * sizeof(F4));
            allocate(buffers.lines,
                (static_cast<std::size_t>(tracked) * (historyLength - 1) * 2 + markerVertices) * sizeof(Line));
            allocate(buffers.metrics, static_cast<std::size_t>(workgroups(bodies) + 1) * sizeof(Metrics));
            uploadParams(0);
            evaluateForce();
            measure();
            if (virialize) {
                dispatch(programs.normalize, bodies);
                measure();
            }
            baseline = metrics;
            maximumMass = metrics.maxMass();
            dispatch(programs.record, tracked);
        }

        // Collects the previous tick's timing once the driver has it, without stalling.
        void pollTimer() {
            if (!timerPending)
                return;
            GLuint ready{};
            gpu.GetQueryObjectuiv(query, gl::QUERY_RESULT_AVAILABLE, &ready);
            if (!ready)
                return;
            std::uint64_t nanoseconds{};
            gpu.GetQueryObjectui64v(query, gl::QUERY_RESULT, &nanoseconds);
            gpuMs = static_cast<float>(nanoseconds) * 1e-6f;
            timerPending = false;
        }

        // Static reference lines: the XZ grid with highlighted X and Z axes, and the Y axis.
        void buildGrid() {
            std::vector<Line> vertices;
            auto segment = [&](V3 a, V3 b, F4 color) {
                vertices.push_back({ vec4(a, 1), color });
                vertices.push_back({ vec4(b, 1), color });
                };
            const F4 gridColor{ .25f, .34f, .44f, .18f };
            for (int i = -12; i <= 12; ++i) {
                const float d = static_cast<float>(i) * .25f;
                segment({ -3, 0, d }, { 3, 0, d }, i == 0 ? F4{ .7f, .22f, .2f, .4f } : gridColor);
                segment({ d, 0, -3 }, { d, 0, 3 }, i == 0 ? F4{ .2f, .4f, .8f, .4f } : gridColor);
            }
            segment({ 0, -1.5f, 0 }, { 0, 1.5f, 0 }, { .2f, .7f, .4f, .35f });
            gridVertices = static_cast<int>(vertices.size());
            gpu.BindBuffer(gl::ARRAY_BUFFER, buffers.grid);
            gpu.BufferData(gl::ARRAY_BUFFER, bytes(vertices), vertices.data(), gl::STATIC_DRAW);
        }
    };
}

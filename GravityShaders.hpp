#pragma once
// GLSL 4.30 sources. Programs are assembled from chunks (see Simulation.hpp) so that the uniform
// blocks are declared once and stay in sync with the structs in Model.hpp.
#include <string_view>

namespace gravity::shaders {
    inline constexpr std::string_view version = "#version 430 core\n";

    // Simulation and display parameters; mirrors gravity::Params (std140, binding 0).
    inline constexpr std::string_view paramsBlock = R"GLSL(
layout(std140, binding = 0) uniform Params {
    int count, trackCount, head, samples;
    int showTrails, externalActive, colorMode;
    float dt;
    float softening, externalMass, initialSpeed, markerSize;
    vec3 attractor;
    float pointSize;
    float maxPointSize;
};
)GLSL";

    // Camera; mirrors gravity::ViewParams (std140, binding 1).
    inline constexpr std::string_view viewBlock = R"GLSL(
layout(std140, binding = 1) uniform View {
    mat4 view, projection;
};
)GLSL";

    // Storage shared by every compute kernel.
    inline constexpr std::string_view computePrelude = R"GLSL(
layout(local_size_x = 128) in;

struct Metric { vec4 energy; vec4 momentum; vec4 angular; vec4 center; vec4 bounds; };   // see gravity::Metrics
struct Line { vec4 p; vec4 color; };

layout(std430, binding = 0) buffer Positions { vec4 positions[]; };          // xyz position, w mass
layout(std430, binding = 1) buffer Velocities { vec4 velocities[]; };        // xyz velocity, w population
layout(std430, binding = 2) buffer Accelerations { vec4 accelerations[]; };  // xyz acceleration, w internal potential
layout(std430, binding = 3) buffer History { vec4 history[]; };              // [sample][track] trail ring
layout(std430, binding = 4) buffer Tracks { uint tracks[]; };                // body index of each trail
layout(std430, binding = 5) buffer Metrics { Metric metrics[]; };            // [0] total, [1..] per workgroup
layout(std430, binding = 6) buffer Lines { Line lines[]; };                  // trail segments + attractor marker
)GLSL";

    inline constexpr std::string_view helpers = R"GLSL(
vec3 population(float group) {
    return group < .5 ? vec3(.20, .68, 1.) : (group < 1.5 ? vec3(1., .40, .13) : vec3(.65, .49, 1.));
}
bool invalid(vec3 v) { return any(isnan(v)) || any(isinf(v)); }
)GLSL";

    // Direct all-pairs softened gravity with shared-memory tiles and compensated summation.
    inline constexpr std::string_view force = R"GLSL(
shared vec4 tile[128];
void main() {
    uint id = gl_GlobalInvocationID.x, k = gl_LocalInvocationID.x;
    bool validLane = id < uint(count);
    vec3 p = validLane ? positions[id].xyz : vec3(0);
    vec4 sum = vec4(0), correction = vec4(0);   // xyz acceleration, w potential
    for (int base = 0; base < count; base += 128) {
        int source = base + int(k);
        tile[k] = source < count ? positions[source] : vec4(0);
        barrier();
        if (validLane)
            for (int j = 0; j < min(128, count - base); ++j) {
                if (base + j == int(id)) continue;   // no self interaction
                vec3 delta = tile[j].xyz - p;
                float inverse = inversesqrt(dot(delta, delta) + softening * softening);
                vec4 term = vec4(delta * (tile[j].w * inverse * inverse * inverse), -tile[j].w * inverse);
                vec4 adjusted = term - correction, updated = sum + adjusted;   // Kahan step
                correction = (updated - sum) - adjusted;
                sum = updated;
            }
        barrier();   // tail lanes must reach both barriers, even when id >= count
    }
    if (!validLane) return;
    if (externalActive != 0) {   // cursor attractor: external, no reaction force, not in the potential
        vec3 delta = attractor - p;
        float e = max(softening, .12);
        float inverse = inversesqrt(dot(delta, delta) + e * e);
        sum.xyz += externalMass * delta * inverse * inverse * inverse;
    }
    accelerations[id] = sum;
}
)GLSL";

    // Kick-drift-kick leapfrog, split so the force is evaluated at the drifted positions.
    inline constexpr std::string_view drift = R"GLSL(
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= uint(count)) return;
    velocities[i].xyz += .5 * dt * accelerations[i].xyz;
    positions[i].xyz += dt * velocities[i].xyz;
}
)GLSL";

    inline constexpr std::string_view kick = R"GLSL(
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < uint(count)) velocities[i].xyz += .5 * dt * accelerations[i].xyz;
}
)GLSL";

    // Rescales the cluster velocities to K / |U| = 0.5 * initialSpeed^2 using the measured energies.
    inline constexpr std::string_view normalize = R"GLSL(
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= uint(count)) return;
    float factor = sqrt(max(0., -.5 * metrics[0].energy.y / max(metrics[0].energy.x, 1e-20))) * initialSpeed;
    velocities[i].xyz *= factor;
}
)GLSL";

    // Shared-memory tree reduction used by both diagnostic kernels; see gravity::Metrics for the fields.
    inline constexpr std::string_view reductionHelpers = R"GLSL(
shared vec4 e[128], p[128], l[128], c[128], b[128];

void clearSlot(uint k) {
    e[k] = vec4(0); p[k] = vec4(0); l[k] = vec4(0); c[k] = vec4(0); b[k] = vec4(0, 0, 1e30, 0);
}
void fold(uint k, vec4 energy, vec4 momentum, vec4 angular, vec4 center, vec4 bounds) {
    e[k] += energy;
    p[k] += momentum;
    l[k] = vec4(l[k].xyz + angular.xyz, max(l[k].w, angular.w));
    c[k] = vec4(c[k].xyz + center.xyz, max(c[k].w, center.w));
    b[k] = vec4(max(b[k].xy, bounds.xy), min(b[k].z, bounds.z), max(b[k].w, bounds.w));
}
void treeReduce(uint k) {
    barrier();
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (k < s) fold(k, e[k + s], p[k + s], l[k + s], c[k + s], b[k + s]);
        barrier();
    }
}
void storeSlot(uint slot) {
    metrics[slot].energy = e[0];
    metrics[slot].momentum = p[0];
    metrics[slot].angular = l[0];
    metrics[slot].center = c[0];
    metrics[slot].bounds = b[0];
}
)GLSL";

    inline constexpr std::string_view reduce = R"GLSL(
void main() {
    uint i = gl_GlobalInvocationID.x, k = gl_LocalInvocationID.x;
    clearSlot(k);
    if (i < uint(count)) {
        vec4 pos = positions[i], vel = velocities[i], acc = accelerations[i];
        bool bad = invalid(pos.xyz) || invalid(vel.xyz) || invalid(acc.xyz) || isnan(acc.w) || isinf(acc.w) ||
                   isnan(pos.w) || isinf(pos.w) || pos.w <= 0.;
        if (bad) e[k].z = 1.;
        else {
            e[k] = vec4(.5 * pos.w * dot(vel.xyz, vel.xyz), .5 * pos.w * acc.w, 0, pos.w);
            p[k] = vec4(pos.w * vel.xyz, pos.w * length(vel.xyz));
            l[k] = vec4(pos.w * cross(pos.xyz, vel.xyz), length(pos.xyz));
            c[k] = vec4(pos.w * pos.xyz, length(vel.xyz));
            b[k] = vec4(length(acc.xyz), abs(pos.z), pos.w, pos.w);
        }
    }
    treeReduce(k);
    if (k == 0u) storeSlot(gl_WorkGroupID.x + 1u);
}
)GLSL";

    // Folds the per-workgroup partials into metrics[0]. Runs as one workgroup of 128 invocations.
    inline constexpr std::string_view finalReduce = R"GLSL(
void main() {
    uint k = gl_LocalInvocationID.x;
    uint groups = uint((count + 127) / 128);
    clearSlot(k);
    for (uint i = 1u + k; i <= groups; i += 128u)
        fold(k, metrics[i].energy, metrics[i].momentum, metrics[i].angular, metrics[i].center, metrics[i].bounds);
    treeReduce(k);
    if (k == 0u) storeSlot(0u);
}
)GLSL";

    // Appends the tracked bodies' positions to the trail ring at slot `head`.
    inline constexpr std::string_view record = R"GLSL(
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < uint(trackCount)) history[head * trackCount + i] = positions[tracks[i]];
}
)GLSL";

    // Builds chronological trail segments (fading with age) and the six-vertex attractor marker.
    inline constexpr std::string_view packLines = R"GLSL(
void main() {
    int i = int(gl_GlobalInvocationID.x), segments = showTrails != 0 ? max(samples - 1, 0) : 0;
    int vertices = trackCount * segments * 2;
    if (i < vertices) {
        int segment = (i / 2) % segments, track = (i / 2) / segments, endpoint = i % 2;
        int slot = (head - (samples - 1) + segment + endpoint + 256) % 256;
        lines[i].p = vec4(history[slot * trackCount + track].xyz, 1);
        float age = float(segment + endpoint) / max(float(segments), 1.);
        lines[i].color = vec4(population(velocities[tracks[track]].w), .04 + .40 * age * age);
    } else if (i < vertices + 6) {
        int j = i - vertices, axis = j / 2;
        vec3 d = vec3(0);
        d[axis] = markerSize * (j % 2 == 0 ? -1. : 1.);
        lines[i].p = vec4(attractor + d, 1);
        lines[i].color = vec4(1., .88, .25, externalActive != 0 ? 1. : 0.);
    }
}
)GLSL";

    // Glowing point sprites colored by population, speed or potential; massive bodies are larger.
    inline constexpr std::string_view pointVertex = R"GLSL(
layout(location = 0) in vec4 position;
layout(location = 1) in vec4 velocity;
layout(location = 2) in vec4 acceleration;
out vec3 tint;
void main() {
    gl_Position = projection * view * vec4(position.xyz, 1);
    gl_PointSize = clamp(pointSize * (position.w > .05 ? 5. : 1.), 1., maxPointSize);
    tint = population(velocity.w);
    if (colorMode == 1) tint = mix(vec3(.12, .35, 1.), vec3(1., .85, .18), 1. - exp(-.6 * length(velocity.xyz)));
    if (colorMode == 2) tint = mix(vec3(.20, .8, .85), vec3(1., .22, .32), 1. - exp(.25 * acceleration.w));
    if (position.w > .05) tint = mix(tint, vec3(1), .35);
}
)GLSL";

    inline constexpr std::string_view pointFragment = R"GLSL(
in vec3 tint;
out vec4 color;
void main() {
    vec2 d = gl_PointCoord * 2. - 1.;
    float r2 = dot(d, d);
    if (r2 > 1.) discard;
    float halo = exp(-3. * r2), core = pow(max(0., 1. - r2), 4.);
    color = vec4(mix(tint, vec3(1), core * .55), halo * .85);
}
)GLSL";

    inline constexpr std::string_view lineVertex = R"GLSL(
layout(location = 0) in vec4 position;
layout(location = 1) in vec4 vertexColor;
out vec4 tint;
void main() {
    gl_Position = projection * view * vec4(position.xyz, 1);
    tint = vertexColor;
}
)GLSL";

    inline constexpr std::string_view lineFragment = R"GLSL(
in vec4 tint;
out vec4 color;
void main() { color = tint; }
)GLSL";
}

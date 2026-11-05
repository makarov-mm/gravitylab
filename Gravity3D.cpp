#include "ModernUI.hpp"
#include "GpuApi.hpp"
#include "InitialConditions.hpp"
#include "GravityShaders.hpp"
#include <commctrl.h>
#include <commdlg.h>
#include <windowsx.h>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <memory>

namespace gravity {
constexpr int panelWidth = 320;
struct Settings {
    int count = 4096, scene = 0, quality = 8, color = 0;
    float rate = 1, softening = .06f, initialSpeed = 1, pointSize = 3, attractorMass = 1, depth = 0;
    bool trails = true, external = false;
    V3 attractor{};
};
struct alignas(16) Metric {
    F4 energy{}, momentum{}, angular{}, center{}, bounds{};
};
struct alignas(16) Line {
    F4 p{}, color{};
};
static_assert(sizeof(Metric) == 80 && sizeof(Line) == 32);
class Simulation {
    GL &gl;
    GLuint force{}, drift{}, kick{}, normalize{}, reduce{}, finalReduce{}, record{}, pack{}, points{},
        lineProgram{};
    GLuint position{}, velocity{}, acceleration{}, history{}, tracks{}, reduction{}, lines{}, grid{}, query{};
    std::array<GLuint, 3> vaos{};
    int bodies{}, tracked{}, gridVertices{};
    bool pending = false;
    float maximumMass = 1, maxPointSize = 64;
    void uniforms(GLuint p, float h = 0) {
        gl.UseProgram(p);
        gl.integer(p, "count", bodies);
        gl.integer(p, "trackCount", tracked);
        gl.integer(p, "head", head);
        gl.integer(p, "samples", samples);
        gl.integer(p, "showTrails", settings.trails);
        gl.integer(p, "externalActive", settings.external);
        gl.integer(p, "colorMode", settings.color);
        gl.scalar(p, "dt", h);
        gl.scalar(p, "softening", settings.softening);
        gl.scalar(p, "externalMass", settings.attractorMass);
        gl.scalar(p, "initialSpeed", settings.initialSpeed);
        gl.vector(p, "attractor", settings.attractor.x, settings.attractor.y, settings.attractor.z);
    }
    void upload(GLuint buffer, size_t bytes, const void *data = nullptr) {
        gl.BindBuffer(SSBO, buffer);
        gl.BufferData(SSBO, static_cast<std::ptrdiff_t>(bytes), data, 0x88E8);
    }
    void diagnostics() {
        uniforms(reduce);
        gl.dispatch(bodies);
        uniforms(finalReduce);
        gl.dispatch(128);
    }
    void recordTrail() {
        uniforms(record);
        gl.dispatch(tracked);
    }
    void attribute(GLuint slot, GLuint buffer, GLsizei stride, size_t offset) {
        gl.BindBuffer(0x8892, buffer);
        gl.EnableVertexAttribArray(slot);
        gl.VertexAttribPointer(slot, 4, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void *>(offset));
    }
    std::vector<F4> read(GLuint buffer, int count) {
        std::vector<F4> data(count);
        gl.MemoryBarrier(READBACK_BARRIER);
        gl.BindBuffer(SSBO, buffer);
        gl.GetBufferSubData(SSBO, 0, static_cast<std::ptrdiff_t>(data.size() * sizeof(F4)), data.data());
        return data;
    }

  public:
    Settings settings;
    Metric metrics, baseline;
    double time{};
    std::uint64_t steps{};
    float gpuMs{};
    int head{}, samples = 1;
    bool externalUsed = false;
    explicit Simulation(GL &api) : gl(api) {
        auto compute = [&](const std::string &s, const char *label) {
            return gl.program({{COMPUTE, shaders::common + s}}, label);
        };
        force = compute(shaders::force, "Tiled mutual gravity");
        drift = compute(shaders::drift, "Half kick and drift");
        kick = compute(shaders::kick, "Second half kick");
        normalize = compute(shaders::normalize, "Initial virial scaling");
        reduce = compute(shaders::reduce, "Conservation diagnostics");
        finalReduce = compute(shaders::finalReduce, "Final reduction");
        record = compute(shaders::record, "GPU trajectory history");
        pack = compute(shaders::packLines, "GPU trajectory geometry");
        points = gl.program({{VERTEX, shaders::pointVertex}, {FRAGMENT, shaders::pointFragment}},
                            "Particle renderer");
        lineProgram =
            gl.program({{VERTEX, shaders::lineVertex}, {FRAGMENT, shaders::lineFragment}}, "Line renderer");
        position = gl.buffer(0, 16);
        velocity = gl.buffer(1, 16);
        acceleration = gl.buffer(2, 16);
        history = gl.buffer(3, 16);
        tracks = gl.buffer(4, 16);
        reduction = gl.buffer(5, 80);
        lines = gl.buffer(6, 32);
        grid = gl.buffer(7, 32);
        gl.GenQueries(1, &query);
        gl.GenVertexArrays(3, vaos.data());
        gl.BindVertexArray(vaos[0]);
        attribute(0, position, 16, 0);
        attribute(1, velocity, 16, 0);
        attribute(2, acceleration, 16, 0);
        gl.BindVertexArray(vaos[1]);
        attribute(0, lines, 32, 0);
        attribute(1, lines, 32, 16);
        gl.BindVertexArray(vaos[2]);
        attribute(0, grid, 32, 0);
        attribute(1, grid, 32, 16);
        std::vector<Line> vertices;
        auto segment = [&](V3 a, V3 b, F4 color) {
            vertices.push_back({vec4(a, 1), color});
            vertices.push_back({vec4(b, 1), color});
        };
        for (int i = -12; i <= 12; ++i) {
            float d = i * .25f;
            segment({-3, 0, d}, {3, 0, d}, i == 0 ? F4{.7f, .22f, .2f, .4f} : F4{.25f, .34f, .44f, .18f});
            segment({d, 0, -3}, {d, 0, 3}, i == 0 ? F4{.2f, .4f, .8f, .4f} : F4{.25f, .34f, .44f, .18f});
        }
        segment({0, -1.5f, 0}, {0, 1.5f, 0}, {.2f, .7f, .4f, .35f});
        gridVertices = static_cast<int>(vertices.size());
        upload(grid, vertices.size() * sizeof(Line), vertices.data());
        float range[2]{};
        glGetFloatv(0x846D, range);
        maxPointSize = std::max(1.f, range[1]);
        reset();
    }
    ~Simulation() {
        gl.DeleteQueries(1, &query);
        gl.DeleteVertexArrays(3, vaos.data());
    }
    int count() const {
        return bodies;
    }
    int trackCount() const {
        return tracked;
    }
    int substeps() const {
        float tau = .2f * std::sqrt((settings.softening * settings.softening * settings.softening) /
                                    std::max(maximumMass, 1e-9f));
        return std::max(static_cast<int>(std::ceil(settings.rate * settings.quality)),
                        static_cast<int>(std::ceil(settings.rate / (60 * tau))));
    }
    float stepSize() const {
        return settings.rate / (60 * substeps());
    }
    void resetState(const State &state, bool virialize = false) {
        // Finish an outstanding timer before reusing it for a different experiment.
        if (pending) {
            unsigned long long discarded{};
            gl.GetQueryObjectui64v(query, 0x8866, &discarded);
            pending = false;
        }
        gpuMs = 0;
        bodies = static_cast<int>(state.positions.size());
        if (bodies < 1 || bodies > 8192 || state.positions.size() != state.velocities.size() ||
            settings.softening <= 0)
            throw std::runtime_error("Invalid body count, state or softening.");
        time = 0;
        steps = 0;
        head = 0;
        samples = 1;
        externalUsed = false;
        settings.external = false;
        upload(position, bodies * sizeof(F4), state.positions.data());
        upload(velocity, bodies * sizeof(F4), state.velocities.data());
        upload(acceleration, bodies * sizeof(F4));
        tracked = std::min(bodies, 128);
        std::vector<unsigned> ids(tracked);
        for (int i = 0; i < tracked; ++i)
            ids[i] = i < 3 ? i : static_cast<unsigned>(i * (bodies - 1) / (tracked - 1));
        upload(tracks, ids.size() * sizeof(unsigned), ids.data());
        upload(history, 256 * tracked * sizeof(F4));
        upload(lines, static_cast<size_t>(tracked * 255 * 2 + 6) * sizeof(Line));
        upload(reduction, ((bodies + 127) / 128 + 1) * sizeof(Metric));
        uniforms(force);
        gl.dispatch(bodies);
        measure();
        if (virialize) {
            uniforms(normalize);
            gl.dispatch(bodies);
            measure();
        }
        baseline = metrics;
        maximumMass = metrics.bounds[3];
        recordTrail();
    }
    void reset() {
        resetState(makeState(settings.scene, settings.count, settings.softening, settings.initialSpeed),
                   settings.scene == 3);
    }
    void tick(int iterations = 0, float testStep = 0) {
        if (iterations == 0)
            iterations = substeps();
        float h = testStep != 0 ? testStep : stepSize();
        if (pending) {
            GLuint ready{};
            gl.GetQueryObjectuiv(query, 0x8867, &ready);
            if (ready) {
                unsigned long long ns{};
                gl.GetQueryObjectui64v(query, 0x8866, &ns);
                gpuMs = static_cast<float>(ns) * 1e-6f;
                pending = false;
            }
        }
        bool timing = !pending;
        if (timing)
            gl.BeginQuery(0x88BF, query);
        // Refresh the first kick when a user-controlled external field has moved.
        uniforms(force);
        gl.dispatch(bodies);
        uniforms(drift, h);
        uniforms(kick, h);
        for (int i = 0; i < iterations; ++i) {
            gl.UseProgram(drift);
            gl.dispatch(bodies);
            gl.UseProgram(force);
            gl.dispatch(bodies);
            gl.UseProgram(kick);
            gl.dispatch(bodies);
        }
        steps += iterations;
        time += static_cast<double>(h) * iterations;
        externalUsed = externalUsed || settings.external;
        head = (head + 1) % 256;
        samples = std::min(samples + 1, 256);
        recordTrail();
        diagnostics();
        if (timing) {
            gl.EndQuery(0x88BF);
            pending = true;
        }
    }
    void measure() {
        diagnostics();
        gl.MemoryBarrier(READBACK_BARRIER);
        gl.BindBuffer(SSBO, reduction);
        gl.GetBufferSubData(SSBO, 0, sizeof(metrics), &metrics);
    }
    bool healthy() const {
        return metrics.energy[2] == 0 && std::isfinite(metrics.energy[0]) &&
               std::isfinite(metrics.energy[1]) && metrics.energy[3] > 0 && metrics.bounds[2] > 0;
    }
    double energyError() const {
        return std::abs((metrics.energy[0] + metrics.energy[1]) - (baseline.energy[0] + baseline.energy[1])) /
               std::max(1e-12f, baseline.energy[0] + std::abs(baseline.energy[1]));
    }
    double momentumError() const {
        return (xyz(metrics.momentum) - xyz(baseline.momentum)).length() /
               std::max(1e-6f, baseline.momentum[3]);
    }
    double angularError() const {
        return (xyz(metrics.angular) - xyz(baseline.angular)).length() /
               std::max(1e-6f, baseline.momentum[3] * baseline.angular[3]);
    }
    V3 center() const {
        return xyz(metrics.center) * (1 / std::max(1e-12f, metrics.energy[3]));
    }
    State snapshot() {
        return {read(position, bodies), read(velocity, bodies)};
    }
    std::vector<F4> forcesSnapshot() {
        return read(acceleration, bodies);
    }
    std::vector<F4> historySnapshot() {
        return read(history, tracked * 256);
    }
    void exportState(const std::filesystem::path &path) {
        auto state = snapshot();
        std::ofstream out(path);
        out << std::setprecision(9);
        out << "# Gravity Lab 3D; normalized units; G=1; softened point masses\n";
        out << "# time=" << time << ", softening=" << settings.softening
            << ", external_forcing_used=" << externalUsed << "\n";
        out << "id,group,mass,x,y,z,vx,vy,vz\n";
        for (int i = 0; i < bodies; ++i) {
            auto p = state.positions[i], v = state.velocities[i];
            out << i << ',' << v[3] << ',' << p[3] << ',' << p[0] << ',' << p[1] << ',' << p[2] << ',' << v[0]
                << ',' << v[1] << ',' << v[2] << '\n';
        }
        if (!out)
            throw std::runtime_error("Unable to write snapshot CSV.");
    }
    void draw(const Camera &camera, int width, int height) {
        uniforms(pack);
        gl.scalar(pack, "markerSize", camera.distance * .018f);
        int lineCount = (settings.trails ? tracked * (samples - 1) * 2 : 0) + 6;
        gl.dispatch(lineCount);
        gl.MemoryBarrier(0x00000001); // compute-written positions/velocities/lines become vertex attributes
        auto view = camera.view(), projection = perspective(static_cast<float>(width) / height);
        glViewport(panelWidth, 64, width, height);
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        glEnable(GL_BLEND);

        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        gl.UseProgram(lineProgram);
        gl.matrix(lineProgram, "view", view.v.data());
        gl.matrix(lineProgram, "projection", projection.v.data());
        gl.BindVertexArray(vaos[2]);
        glDrawArrays(GL_LINES, 0, gridVertices);
        gl.BindVertexArray(vaos[1]);
        glDrawArrays(GL_LINES, 0, lineCount);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE);
        glEnable(0x8642);
        gl.UseProgram(points);
        gl.matrix(points, "view", view.v.data());
        gl.matrix(points, "projection", projection.v.data());
        gl.integer(points, "colorMode", settings.color);
        gl.scalar(points, "pointSize", settings.pointSize);
        gl.scalar(points, "maxPointSize", maxPointSize);
        gl.BindVertexArray(vaos[0]);
        glDrawArrays(GL_POINTS, 0, bodies);
        glDisable(GL_BLEND);
        glDepthMask(GL_TRUE);
    }
};

void capture(const std::filesystem::path &path, int x, int y, int width, int height) {
    int stride = (width * 3 + 3) & ~3;
    std::vector<unsigned char> pixels(static_cast<size_t>(stride) * height);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glReadPixels(x, y, width, height, GL_BGR_EXT, GL_UNSIGNED_BYTE, pixels.data());
    BITMAPFILEHEADER header{};
    BITMAPINFOHEADER info{};
    header.bfType = 0x4d42;
    header.bfOffBits = sizeof(header) + sizeof(info);
    header.bfSize = header.bfOffBits + static_cast<DWORD>(pixels.size());
    info.biSize = sizeof(info);
    info.biWidth = width;
    info.biHeight = height;
    info.biPlanes = 1;
    info.biBitCount = 24;
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&header), sizeof(header));
    out.write(reinterpret_cast<const char *>(&info), sizeof(info));
    out.write(reinterpret_cast<const char *>(pixels.data()), pixels.size());
    if (!out)
        throw std::runtime_error("Unable to save framebuffer image.");
}

struct App {
    GL gl;
    std::unique_ptr<Simulation> sim;
    Camera camera;
    HWND window{}, status{}, pause{}, combos[4]{}, sliders[6]{}, labels[6]{}, trailBox{}, followBox{};
    HFONT font{};
    int width = 1320, height = 920;
    bool running = true, paused = false, single = false, orbit = false, dragging = false, planeReady = false,
         follow = true;
    POINT previous{};
    V3 planePoint{}, planeNormal{}, followTarget{};
    float fps{};
    ~App() {
        sim.reset();
        if (font)
            DeleteObject(font);
    }
    HWND control(const wchar_t *kind, const std::wstring &text, DWORD style, int x, int y, int w, int h,
                 int id = 0) {
        auto item = CreateWindowExW(0, kind, text.c_str(), WS_CHILD | WS_VISIBLE | style, x, y, w, h, window,
                                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
                                    GetModuleHandleW(nullptr), nullptr);
        SendMessageW(item, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
        return item;
    }
    HWND combo(const wchar_t *label, int y, int id, std::initializer_list<const wchar_t *> items) {
        control(L"STATIC", label, 0, 18, y, 250, 21);
        auto c = control(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, 18, y + 23, 250, 180, id);
        for (auto item : items)
            SendMessageW(c, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(item));
        SendMessageW(c, CB_SETCURSEL, 0, 0);
        return c;
    }
    void controls() {
        font = CreateFontW(-16, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                           CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
        control(L"STATIC", L"GRAVITY LAB / 3D GPU", 0, 18, 14, 250, 27);
        control(L"STATIC", L"Mutual gravity in three dimensions", 0, 18, 43, 250, 24);
        combos[0] = combo(L"Experiment (resets)", 76, 10,
                          {L"Thick orbiting disk", L"Inclined disk encounter",
                           L"Hierarchical three-body system", L"Spherical star cluster"});
        combos[1] = combo(L"Body count (three-body: fixed 3)", 139, 11,
                          {L"1,024 / fast", L"4,096 / balanced", L"8,192 / detailed"});
        SendMessageW(combos[1], CB_SETCURSEL, 1, 0);
        combos[2] = combo(L"Particle colors", 202, 12, {L"Population", L"Speed", L"Gravitational potential"});
        combos[3] =
            combo(L"Base substeps / accuracy", 265, 13, {L"4 / fast", L"8 / balanced", L"16 / accurate"});
        SendMessageW(combos[3], CB_SETCURSEL, 1, 0);
        int positions[] = {30, 30, 50, 40, 30, 50};
        for (int i = 0; i < 6; ++i) {
            labels[i] = control(L"STATIC", L"", 0, 18, 332 + i * 54, 250, 22);
            sliders[i] =
                control(TRACKBAR_CLASSW, L"", TBS_HORZ | WS_TABSTOP, 12, 355 + i * 54, 260, 29, 20 + i);
            SendMessageW(sliders[i], TBM_SETRANGE, TRUE, MAKELPARAM(0, 100));
            SendMessageW(sliders[i], TBM_SETPOS, TRUE, positions[i]);
        }
        trailBox = control(L"BUTTON", L"GPU orbit trails (up to 128 bodies)", BS_AUTOCHECKBOX | WS_TABSTOP,
                           18, 667, 255, 25, 40);
        SendMessageW(trailBox, BM_SETCHECK, BST_CHECKED, 0);
        followBox =
            control(L"BUTTON", L"Follow center of mass", BS_AUTOCHECKBOX | WS_TABSTOP, 18, 695, 250, 25, 41);
        SendMessageW(followBox, BM_SETCHECK, BST_CHECKED, 0);
        pause = control(L"BUTTON", L"Pause", BS_PUSHBUTTON | WS_TABSTOP, 18, 731, 116, 32, 30);
        control(L"BUTTON", L"Reset", BS_PUSHBUTTON | WS_TABSTOP, 148, 731, 120, 32, 31);
        control(L"BUTTON", L"Single step", BS_PUSHBUTTON | WS_TABSTOP, 18, 773, 116, 32, 32);
        control(L"BUTTON", L"Fit view", BS_PUSHBUTTON | WS_TABSTOP, 148, 773, 120, 32, 33);
        control(L"BUTTON", L"Export state CSV...", BS_PUSHBUTTON | WS_TABSTOP, 18, 815, 250, 30, 34);
        control(L"STATIC",
                L"LMB hold: external attractor\nRMB: orbit   Wheel: zoom\nSpace: pause   R: reset   N: "
                L"step\nExternal forcing changes invariants",
                0, 18, 855, 252, 82);
        status = control(L"STATIC", L"Initializing...", 0, panelWidth + 12, height - 58,
                         width - panelWidth - 24, 54);
        updateSliders();
        fit();
    }
    void fit() {
        sim->measure();
        camera = Camera{};
        camera.target = sim->center();
        followTarget = camera.target;
        camera.distance = std::clamp((sim->metrics.angular[3] + camera.target.length()) * 3.6f, 2.5f, 1000.f);
    }
    void updateSliders() {
        if (!sim)
            return;
        int v[6]{};
        for (int i = 0; i < 6; ++i)
            v[i] = static_cast<int>(SendMessageW(sliders[i], TBM_GETPOS, 0, 0));
        auto old = sim->settings;
        auto &s = sim->settings;
        s.rate = .25f + .025f * v[0];
        s.softening = .03f + .001f * v[1];
        s.initialSpeed = .5f + .01f * v[2];
        s.pointSize = 1 + .05f * v[3];
        s.attractorMass = .1f + .03f * v[4];
        s.depth = -2 + .04f * v[5];
        std::wstring text[] = {std::format(L"Time scale: {:.2f}x", s.rate),
                               std::format(L"Softening: {:.3f} (resets)", s.softening),
                               std::format(L"Initial speed: {:.2f}x (resets)", s.initialSpeed),
                               std::format(L"Point size: {:.1f} px", s.pointSize),
                               std::format(L"Attractor mass: {:.2f}", s.attractorMass),
                               std::format(L"Attractor plane depth: {:+.2f}", s.depth)};
        for (int i = 0; i < 6; ++i)
            SetWindowTextW(labels[i], text[i].c_str());
        if (s.softening != old.softening || s.initialSpeed != old.initialSpeed) {
            stop();
            sim->reset();
            followTarget = sim->center();
        }
    }
    void resize() {
        RECT r{};
        GetClientRect(window, &r);
        width = r.right;
        height = r.bottom;
        if (status)
            MoveWindow(status, panelWidth + 12, height - 58, std::max(1, width - panelWidth - 24), 54, TRUE);
    }
    void toggle() {
        paused = !paused;
        SetWindowTextW(pause, paused ? L"Resume" : L"Pause");
    }
    void advanceOne() {
        sim->tick(1);
        single = false;
    }
    void command(int id, int code) {
        if (!sim)
            return;
        if (id >= 10 && id <= 13 && code == CBN_SELCHANGE) {
            int v = static_cast<int>(SendMessageW(combos[id - 10], CB_GETCURSEL, 0, 0));
            if (id == 10)
                sim->settings.scene = v;
            if (id == 11)
                sim->settings.count = std::array{1024, 4096, 8192}[v];
            if (id == 12)
                sim->settings.color = v;
            if (id == 13)
                sim->settings.quality = std::array{4, 8, 16}[v];
            if (id <= 11) {
                stop();
                sim->reset();
                fit();
            }
        }
        if (id == 30)
            toggle();
        if (id == 31) {
            stop();
            sim->reset();
            followTarget = sim->center();
        }
        if (id == 32) {
            paused = true;
            single = true;
            SetWindowTextW(pause, L"Resume");
        }
        if (id == 33) {
            stop();
            fit();
        }
        if (id == 40)
            sim->settings.trails = SendMessageW(trailBox, BM_GETCHECK, 0, 0) == BST_CHECKED;
        if (id == 41)
            follow = SendMessageW(followBox, BM_GETCHECK, 0, 0) == BST_CHECKED;
        if (id == 34) {
            wchar_t filename[MAX_PATH] = L"Gravity-state.csv";
            OPENFILENAMEW dialog{};
            dialog.lStructSize = sizeof(dialog);
            dialog.hwndOwner = window;
            dialog.lpstrFilter = L"CSV files\0*.csv\0All files\0*.*\0";
            dialog.lpstrFile = filename;
            dialog.nMaxFile = MAX_PATH;
            dialog.lpstrDefExt = L"csv";
            dialog.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
            if (GetSaveFileNameW(&dialog))
                try {
                    sim->exportState(filename);
                } catch (const std::exception &e) {
                    MessageBoxA(window, e.what(), "State export", MB_ICONERROR);
                }
        }
    }
    bool inCanvas(int x, int y) const {
        return x > panelWidth && x < width && y >= 0 && y < height - 64;
    }
    V3 ray(int x, int y) const {
        float w = static_cast<float>(std::max(1, width - panelWidth)),
              h = static_cast<float>(std::max(1, height - 64));
        return camera.ray(2 * (x - panelWidth) / w - 1, 1 - 2 * y / h, w / h);
    }
    void paint(int x, int y) {
        if (!sim)
            return;
        if (!planeReady) {
            planeNormal = camera.forward();
            planePoint = camera.target + planeNormal * sim->settings.depth;
            planeReady = true;
        }
        auto d = ray(x, y);
        float denominator = d.dot(planeNormal);
        float t =
            std::abs(denominator) > 1e-6f ? (planePoint - camera.eye()).dot(planeNormal) / denominator : -1;
        sim->settings.external = inCanvas(x, y) && t > 0;
        if (sim->settings.external)
            sim->settings.attractor = camera.eye() + d * t;
    }
    void mouse(int x, int y) {
        if (orbit) {
            camera.yaw += (x - previous.x) * .007f;
            camera.pitch = std::clamp(camera.pitch + (y - previous.y) * .007f, -1.45f, 1.45f);
        }
        if (dragging)
            paint(x, y);
        previous = {x, y};
    }
    void stop() {
        dragging = false;
        orbit = false;
        planeReady = false;
        if (sim)
            sim->settings.external = false;
        if (GetCapture() == window)
            ReleaseCapture();
    }
    void draw() {
        if (follow && !dragging)
            camera.target = camera.target + (followTarget - camera.target) * .1f;
        glViewport(0, 0, width, height);
        glClearColor(.012f, .018f, .032f, 1);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glEnable(GL_SCISSOR_TEST);
        glScissor(0, 0, panelWidth, height);
        glClearColor(246.f / 255, 248.f / 255, 252.f / 255, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glDisable(GL_SCISSOR_TEST);
        sim->draw(camera, std::max(1, width - panelWidth), std::max(1, height - 64));
    }
    void updateStatus() {
        sim->measure();
        followTarget = sim->center();
        if (!sim->healthy()) {
            paused = true;
            SetWindowTextW(pause, L"Resume");
        }
        auto text = std::format(L"{} bodies | {} substeps | GPU {:.2f} ms | {:.0f} fps | time {:.2f}\nE "
                                L"drift {:.5f}% | P drift {:.2e} | L drift {:.2e}{}",
                                sim->count(), sim->substeps(), sim->gpuMs, fps, sim->time,
                                100 * sim->energyError(), sim->momentumError(), sim->angularError(),
                                !sim->healthy() ? L" | INVALID: reset required"
                                                : (sim->externalUsed ? L" | EXTERNAL FORCING USED" : L""));
        SetWindowTextW(status, text.c_str());
    }
};

LRESULT CALLBACK windowProc(HWND hwnd, UINT message, WPARAM w, LPARAM l) {
    auto app = reinterpret_cast<App *>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (message == WM_NCCREATE) {
        app = static_cast<App *>(reinterpret_cast<CREATESTRUCTW *>(l)->lpCreateParams);
        app->window = hwnd;
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(app));
    }
    if (app) {
        switch (message) {
        case WM_CLOSE:
            app->running = false;
            return 0;
        case WM_SIZE:
            app->resize();
            return 0;
        case WM_ERASEBKGND:
            return 1;
        case WM_GETMINMAXINFO:
            reinterpret_cast<MINMAXINFO *>(l)->ptMinTrackSize = {1080, 760};
            return 0;
        case WM_COMMAND:
            app->command(LOWORD(w), HIWORD(w));
            return 0;
        case WM_HSCROLL:
            app->updateSliders();
            return 0;
        case WM_LBUTTONDOWN:
            if (app->inCanvas(GET_X_LPARAM(l), GET_Y_LPARAM(l))) {
                app->dragging = true;
                SetCapture(hwnd);
                app->paint(GET_X_LPARAM(l), GET_Y_LPARAM(l));
            }
            return 0;
        case WM_RBUTTONDOWN:
            if (app->inCanvas(GET_X_LPARAM(l), GET_Y_LPARAM(l))) {
                app->orbit = true;
                app->previous = {GET_X_LPARAM(l), GET_Y_LPARAM(l)};
                SetCapture(hwnd);
            }
            return 0;
        case WM_LBUTTONUP:
        case WM_RBUTTONUP:
        case WM_CAPTURECHANGED:
            app->stop();
            return 0;
        case WM_MOUSEMOVE:
            app->mouse(GET_X_LPARAM(l), GET_Y_LPARAM(l));
            return 0;
        case WM_MOUSEWHEEL:
            app->camera.distance =
                std::clamp(app->camera.distance * std::exp(-GET_WHEEL_DELTA_WPARAM(w) * .001f), 1.f, 1000.f);
            return 0;
        case WM_CTLCOLORSTATIC:
            SetTextColor(reinterpret_cast<HDC>(w), RGB(30, 40, 55));
            SetBkColor(reinterpret_cast<HDC>(w), RGB(240, 242, 246));
            return reinterpret_cast<LRESULT>(GetSysColorBrush(COLOR_BTNFACE));
        }
    }
    return DefWindowProcW(hwnd, message, w, l);
}

bool check(Simulation &sim, std::ostream &out, const std::string &label) {
    sim.measure();
    bool ok = sim.healthy() && std::abs(sim.metrics.energy[3] / sim.baseline.energy[3] - 1) < 1e-6;
    if (!sim.externalUsed)
        ok = ok && sim.energyError() < .02 && sim.momentumError() < .0003 && sim.angularError() < .0003;
    out << label << ": " << (ok ? "PASS" : "FAIL") << " dE=" << sim.energyError()
        << " dP=" << sim.momentumError() << " dL=" << sim.angularError() << " mass=" << sim.metrics.energy[3]
        << " invalid=" << sim.metrics.energy[2] << " GPUms=" << sim.gpuMs << '\n';
    return ok;
}

// A double-precision CPU oracle is used only by --gpu-test, never by the live simulation.
struct Oracle {
    using D3 = std::array<double, 3>;
    std::vector<D3> p, v, a;
    std::vector<double> m, phi;
    double epsilon;
    Oracle(const State &state, double soft) : epsilon(soft) {
        for (size_t i = 0; i < state.positions.size(); ++i) {
            auto x = state.positions[i], y = state.velocities[i];
            p.push_back({x[0], x[1], x[2]});
            v.push_back({y[0], y[1], y[2]});
            m.push_back(x[3]);
        }
        a.resize(p.size());
        phi.resize(p.size());
        forces();
    }
    void forces() {
        for (size_t i = 0; i < p.size(); ++i) {
            a[i] = {};
            phi[i] = 0;
            for (size_t j = 0; j < p.size(); ++j)
                if (i != j) {
                    D3 d{};
                    double r2 = epsilon * epsilon;
                    for (int k = 0; k < 3; ++k) {
                        d[k] = p[j][k] - p[i][k];
                        r2 += d[k] * d[k];
                    }
                    double inv = 1 / std::sqrt(r2);
                    phi[i] -= m[j] * inv;
                    for (int k = 0; k < 3; ++k)
                        a[i][k] += m[j] * d[k] * inv * inv * inv;
                }
        }
    }
    void step(double h) {
        for (size_t i = 0; i < p.size(); ++i)
            for (int k = 0; k < 3; ++k) {
                v[i][k] += .5 * h * a[i][k];
                p[i][k] += h * v[i][k];
            }
        forces();
        for (size_t i = 0; i < p.size(); ++i)
            for (int k = 0; k < 3; ++k)
                v[i][k] += .5 * h * a[i][k];
    }
};

bool gpuTests(App &app, const std::filesystem::path &folder) {
    std::ofstream out(folder / "Gravity3D-tests.txt");
    out << std::setprecision(10) << app.gl.driver << '\n';
    auto &sim = *app.sim;
    bool all = true;
    auto require = [&](bool ok, const std::string &name) {
        out << name << ": " << (ok ? "PASS" : "FAIL") << '\n';
        out.flush();
        all = all && ok;
    };
    auto pump = [&]() {
        MSG message{};
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        if (!app.running)
            throw std::runtime_error("GPU tests cancelled.");
    };
    auto difference = [](const State &a, const State &b) {
        double error = 0;
        for (size_t i = 0; i < a.positions.size(); ++i)
            for (int k = 0; k < 3; ++k) {
                error = std::max(error, static_cast<double>(std::abs(a.positions[i][k] - b.positions[i][k])));
                error =
                    std::max(error, static_cast<double>(std::abs(a.velocities[i][k] - b.velocities[i][k])));
            }
        return error;
    };
    auto framebuffer = [&]() {
        app.draw();
        glFinish();
        std::vector<unsigned char> pixels(static_cast<size_t>(app.width - panelWidth) * (app.height - 64) *
                                          4);
        glReadPixels(panelWidth, 64, app.width - panelWidth, app.height - 64, GL_RGBA, GL_UNSIGNED_BYTE,
                     pixels.data());
        std::uint64_t hash = 1469598103934665603ull;
        for (auto x : pixels) {
            hash ^= x;
            hash *= 1099511628211ull;
        }
        return hash;
    };
    auto picture = [&](const std::string &name) {
        app.fit();
        app.draw();
        glFinish();
        capture(folder / (name + ".bmp"), panelWidth, 64, app.width - panelWidth, app.height - 64);
    };
    sim.settings = Settings{};
    for (int n : {129, 257}) {
        sim.resetState(makeState(3, n, sim.settings.softening, 1), true);
        auto start = sim.snapshot();
        Oracle reference(start, sim.settings.softening);
        auto force = sim.forcesSnapshot();
        double error = 0, scale = 0, potentialError = 0, K = 0, U = 0;
        for (int i = 0; i < n; ++i) {
            potentialError = std::max(potentialError, std::abs(force[i][3] - reference.phi[i]));
            U += .5 * reference.m[i] * reference.phi[i];
            for (int k = 0; k < 3; ++k) {
                error += std::pow(force[i][k] - reference.a[i][k], 2);
                scale += reference.a[i][k] * reference.a[i][k];
                K += .5 * reference.m[i] * reference.v[i][k] * reference.v[i][k];
            }
        }
        error = std::sqrt(error / scale);
        out << "N=" << n << " force relative L2=" << error << " potential max error=" << potentialError
            << '\n';
        require(error < 2e-5 && potentialError < 2e-5 && std::abs(K - sim.metrics.energy[0]) < 1e-5 &&
                    std::abs(U - sim.metrics.energy[1]) < 1e-5,
                "Double oracle and partial workgroup");
        constexpr float h = .001f;
        for (int j = 0; j < 32; ++j)
            reference.step(h);
        sim.tick(32, h);
        auto state = sim.snapshot();
        double trajectory = 0;
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < 3; ++k) {
                trajectory = std::max(trajectory, std::abs(state.positions[i][k] - reference.p[i][k]));
                trajectory = std::max(trajectory, std::abs(state.velocities[i][k] - reference.v[i][k]));
            }
        out << "Double trajectory max component error=" << trajectory << '\n';
        require(trajectory < 2e-5, "Independent double KDK trajectory");
        pump();
    }
    // A softened equal-mass circular binary has an analytic period at separation one.
    auto initial = binary(sim.settings.softening);
    double omega = std::sqrt(2 / std::pow(1 + sim.settings.softening * sim.settings.softening, 1.5));
    double period = 2 * std::numbers::pi / omega, errors[2]{};
    for (int j = 0; j < 2; ++j) {
        int n = 128 << j;
        sim.resetState(initial);
        sim.tick(n, static_cast<float>(period / n));
        errors[j] = difference(initial, sim.snapshot());
    }
    out << "Binary one-period error h=" << errors[0] << " h/2=" << errors[1] << '\n';
    require(errors[1] < .001 && errors[1] < .35 * errors[0], "Second-order convergence to analytic 3D orbit");
    sim.resetState(initial);
    for (int j = 0; j < 16; ++j)
        sim.tick(128, static_cast<float>(period / 1024));
    sim.measure();
    require(sim.energyError() < 2e-5 && sim.momentumError() < 2e-5 && sim.angularError() < 2e-5,
            "Two periods: energy, momentum and angular momentum");
    sim.resetState(initial);
    sim.tick(128, .005f);
    sim.tick(128, -.005f);
    double reversal = difference(initial, sim.snapshot());
    out << "Time reversal max error=" << reversal << '\n';
    require(reversal < 2e-5, "Leapfrog time reversal");
    State single{{{0, 0, 0, 1}}, {{.1f, .2f, -.15f, 0}}};
    sim.resetState(single);
    for (int i = 0; i < 300; ++i) {
        sim.tick(1, .01f);
        if (i % 30 == 0)
            pump();
    }
    auto state = sim.snapshot();
    auto history = sim.historySnapshot();
    V3 expected = xyz(single.velocities[0]) * 3.f;
    require((xyz(state.positions[0]) - expected).length() < 2e-5 && sim.samples == 256 && sim.head == 44 &&
                (xyz(history[sim.head]) - expected).length() < 2e-5 &&
                (xyz(history[(sim.head + 1) % 256]) - xyz(single.velocities[0]) * .45f).length() < 2e-5,
            "Free flight, one-body workgroup and wrapped GPU trails");
    State overlap{{{0, 0, 0, 1}, {0, 0, 0, 2}}, {{0, 0, 0, 0}, {0, 0, 0, 1}}};
    sim.resetState(overlap);
    sim.tick(8);
    sim.measure();
    require(sim.healthy() && xyz(sim.forcesSnapshot()[0]).length() == 0 &&
                std::abs(sim.metrics.energy[1] + 2 / sim.settings.softening) < 1e-4,
            "Coincident softened masses and excluded self energy");
    for (float speed : {.5f, 1.f, 1.5f}) {
        sim.settings.initialSpeed = speed;
        sim.settings.scene = 3;
        sim.settings.count = 1024;
        sim.reset();
        double q = sim.metrics.energy[0] / -sim.metrics.energy[1];
        out << "Cluster speed=" << speed << " K/|U|=" << q << '\n';
        require(std::abs(q - .5 * speed * speed) < 2e-5, "GPU virial normalization");
    }
    auto reproducible = sim.snapshot();
    sim.reset();
    require(difference(reproducible, sim.snapshot()) == 0, "Deterministic reset");
    sim.settings = Settings{};
    sim.settings.count = 1024;
    for (int scene = 0; scene < 4; ++scene) {
        sim.settings.scene = scene;
        sim.reset();
        auto before = sim.snapshot();
        for (int frame = 0; frame < 240; ++frame) {
            sim.tick();
            if (frame % 24 == 0)
                pump();
        }
        all = check(sim, out, "Scene " + std::to_string(scene) + " / 240 ticks") && all;
        auto after = sim.snapshot();
        float ymax = 0, zmax = 0;
        for (auto p : after.positions) {
            ymax = std::max(ymax, std::abs(p[1]));
            zmax = std::max(zmax, std::abs(p[2]));
        }
        require(difference(before, after) > .01 && ymax > .01f && zmax > .01f,
                "Evolving volume in three spatial dimensions");
        picture("Gravity-scene" + std::to_string(scene));
    }
    sim.exportState(folder / "Gravity-state.csv");
    std::ifstream csv(folder / "Gravity-state.csv");
    int rows = 0;
    std::string row;
    while (std::getline(csv, row))
        ++rows;
    require(rows == sim.count() + 3, "Full GPU snapshot CSV");
    std::array<std::uint64_t, 3> hashes{};
    for (int c = 0; c < 3; ++c) {
        sim.settings.color = c;
        hashes[c] = framebuffer();
        picture("Gravity-color" + std::to_string(c));
    }
    require(hashes[0] != hashes[1] && hashes[1] != hashes[2] && hashes[0] != hashes[2],
            "Three rendered color modes");
    sim.settings.trails = false;
    auto noTrails = framebuffer();
    sim.settings.trails = true;
    require(noTrails != framebuffer(), "GPU trail visibility toggle");
    auto beforeOrbit = framebuffer();
    app.camera.yaw += .6f;
    require(beforeOrbit != framebuffer(), "Perspective camera orbit changes projection");
    sim.resetState(single);
    sim.settings.external = true;
    sim.settings.attractor = {.6f, .3f, -.4f};
    sim.tick(1, .001f);
    sim.measure();
    auto forced = sim.snapshot();
    require((xyz(forced.velocities[0]) - xyz(single.velocities[0])).dot(sim.settings.attractor) > 0 &&
                sim.externalUsed,
            "External field acceleration and conservation flag");
    sim.settings.external = false;
    sim.tick(1, .001f);
    require(sim.externalUsed, "External-work flag persists after release");
    sim.resetState(single);
    require(!sim.externalUsed, "Reset clears external-work flag");
    app.fit();
    app.paint(panelWidth + (app.width - panelWidth) / 2, (app.height - 64) / 2);
    require(sim.settings.external && (sim.settings.attractor - app.camera.target).length() < .02f,
            "3D cursor ray-plane placement");
    app.stop();
    require(!sim.settings.external && !app.planeReady, "Pointer release clears external force");
    auto oldTime = sim.time;
    auto oldSteps = sim.steps;
    app.command(32, 0);
    app.advanceOne();
    require(app.paused && !app.single && sim.steps == oldSteps + 1 &&
                std::abs(sim.time - oldTime - sim.stepSize()) < 1e-8,
            "Native single-step control");
    SendMessageW(app.combos[1], CB_SETCURSEL, 0, 0);
    app.command(11, CBN_SELCHANGE);
    SendMessageW(app.combos[0], CB_SETCURSEL, 1, 0);
    app.command(10, CBN_SELCHANGE);
    require(sim.count() == 1024 && sim.settings.scene == 1 && sim.steps == 0,
            "Native scene and body-count controls reset the simulation");
    sim.tick(1);
    SendMessageW(app.combos[2], CB_SETCURSEL, 2, 0);
    app.command(12, CBN_SELCHANGE);
    SendMessageW(app.combos[3], CB_SETCURSEL, 2, 0);
    app.command(13, CBN_SELCHANGE);
    require(sim.settings.color == 2 && sim.settings.quality == 16 && sim.steps == 1,
            "Color and accuracy controls preserve the state");
    SendMessageW(app.sliders[1], TBM_SETPOS, TRUE, 50);
    app.updateSliders();
    require(std::abs(sim.settings.softening - .08f) < 1e-6 && sim.steps == 0,
            "Softening slider resets the Hamiltonian baseline");
    for (int n : {4096, 8192}) {
        sim.settings = Settings{};
        sim.settings.count = n;
        sim.settings.softening = .03f;
        sim.settings.rate = 2.75f;
        sim.reset();
        sim.tick();
        sim.tick();
        all = check(sim, out, "Capacity " + std::to_string(n) + " / minimum softening, maximum rate") && all;
        require(sim.stepSize() <=
                    .2f * std::sqrt(std::pow(sim.settings.softening, 3) / sim.metrics.bounds[3]) * 1.00001f,
                "Softened encounter timestep cap");
        pump();
    }
    sim.settings = Settings{};
    sim.reset();
    app.fit();
    app.updateStatus();
    app.draw();
    glFinish();
    require(glGetError() == GL_NO_ERROR, "OpenGL error state");
    out << (all ? "ALL PASSED" : "FAILED") << '\n';
    return all;
}
} // namespace gravity
int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR args, int show) {
    using namespace gravity;
    std::wstring command = args;
    bool tests = command.find(L"--gpu-test") != std::wstring::npos,
         smoke = command.find(L"--smoke") != std::wstring::npos;
    auto folder = std::filesystem::current_path();
    try {
        SetProcessDPIAware();
        INITCOMMONCONTROLSEX cc{sizeof(cc), ICC_BAR_CLASSES};
        InitCommonControlsEx(&cc);
        App app;
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.style = CS_OWNDC;
        wc.lpfnWndProc = windowProc;
        wc.hInstance = instance;
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = GetSysColorBrush(COLOR_BTNFACE);
        wc.lpszClassName = L"Gravity3DGPU";
        if (!RegisterClassExW(&wc))
            throw std::runtime_error("Window registration failed.");
        auto hwnd = CreateWindowExW(0, wc.lpszClassName, L"Gravity Lab / 3D GPU / OpenGL 4.3",
                                    WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT, CW_USEDEFAULT, 1360,
                                    1000, nullptr, nullptr, instance, &app);
        if (!hwnd)
            throw std::runtime_error("Window creation failed.");
        app.gl.initialize(hwnd);
        app.sim = std::make_unique<Simulation>(app.gl);
        app.controls();
        modern::apply(hwnd, panelWidth, 286, L"Gravity Lab", L"Explore orbital dynamics");
        app.resize();
        ShowWindow(hwnd, (tests || smoke) ? SW_SHOWNOACTIVATE : show);
        if (tests)
            return gpuTests(app, folder) ? 0 : 1;
        using Clock = std::chrono::steady_clock;
        auto last = Clock::now(), report = last;
        double elapsed = 0;
        int frames = 0, counter = 0;
        while (app.running) {
            MSG msg{};
            while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                if (msg.message == WM_QUIT)
                    app.running = false;
                if (msg.message == WM_KEYDOWN && msg.hwnd == hwnd) {
                    if (msg.wParam == VK_ESCAPE)
                        app.running = false;
                    if (msg.wParam == VK_SPACE) {
                        app.toggle();
                        continue;
                    }
                    if (msg.wParam == 'R') {
                        app.command(31, 0);
                        continue;
                    }
                    if (msg.wParam == 'N') {
                        app.command(32, 0);
                        continue;
                    }
                }
                if (IsDialogMessageW(hwnd, &msg))
                    continue;
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            if (!app.running)
                break;
            auto now = Clock::now();
            elapsed = std::min(.05, elapsed + std::chrono::duration<double>(now - last).count());
            last = now;
            if (IsIconic(hwnd)) {
                Sleep(30);
                elapsed = 0;
                continue;
            }
            if (smoke)
                app.sim->tick();
            else if (app.single) {
                app.advanceOne();
                elapsed = 0;
            } else if (!app.paused && elapsed >= 1. / 60) {
                app.sim->tick();
                elapsed = 0;
            } else if (app.paused)
                elapsed = 0;
            app.draw();
            ++frames;
            ++counter;
            if (smoke && frames == 180) {
                std::ofstream out(folder / "Lab05_smoke.txt");
                out << app.gl.driver << "\n";
                bool ok = check(*app.sim, out, "3D gravity smoke");
                capture(folder / "Lab05.bmp", panelWidth, 64, app.width - panelWidth, app.height - 64);
                auto error = glGetError();
                out << "OpenGL error: " << error << "\n";
                return ok && error == 0 ? 0 : 1;
            }
            SwapBuffers(app.gl.dc);
            if (now - report > std::chrono::milliseconds(500)) {
                app.fps = counter / static_cast<float>(std::chrono::duration<double>(now - report).count());
                counter = 0;
                report = now;
                app.updateStatus();
            }
            Sleep(1);
        }
        return 0;
    } catch (const std::exception &error) {
        if (tests || smoke) {
            std::ofstream out(folder / "Gravity3D-error.txt");
            out << error.what();
        } else
            MessageBoxA(nullptr, error.what(), "Gravity Lab 3D", MB_ICONERROR);
        return 1;
    }
}

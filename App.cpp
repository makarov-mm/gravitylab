#include "App.hpp"
#include "ModernUI.hpp"
#include <commctrl.h>
#include <commdlg.h>
#include <windowsx.h>
#include <algorithm>
#include <cmath>
#include <format>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>

namespace gravity {
    namespace {
        constexpr int margin = 20, contentWidth = 280;      // panel content spans x = 20..300
        constexpr int buttonWidth = 130, buttonHeight = 32; // two buttons per row: 20..150 and 170..300
        constexpr float orbitSpeed = .007f, zoomSpeed = .001f, minDistance = 1.f, maxDistance = 1000.f;
        constexpr float followEasing = .1f; // fraction of the remaining distance per frame
        constexpr std::array bodyOptions{ 1024, 4096, 8192 };
        constexpr std::array substepOptions{ 4, 8, 16 };

        int comboIndex(Id id) {
            return std::to_underlying(id) - std::to_underlying(Id::experiment);
        }
        bool isChecked(HWND box) {
            return SendMessageW(box, BM_GETCHECK, 0, 0) == BST_CHECKED;
        }

        LRESULT CALLBACK windowProc(HWND hwnd, UINT message, WPARAM w, LPARAM l) {
            auto* app = reinterpret_cast<App*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
            if (message == WM_NCCREATE) {
                app = static_cast<App*>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams);
                app->window = hwnd;
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(app));
            }
            if (message == WM_GETMINMAXINFO) {
                reinterpret_cast<MINMAXINFO*>(l)->ptMinTrackSize = { minimumWidth, minimumHeight };
                return 0;
            }
            if (!app)
                return DefWindowProcW(hwnd, message, w, l);
            const int x = GET_X_LPARAM(l), y = GET_Y_LPARAM(l);
            switch (message) {
            case WM_CLOSE:
                app->running = false;
                return 0;
            case WM_SIZE:
                app->resize();
                return 0;
            case WM_ERASEBKGND:
                return 1; // the canvas and the panel are painted by OpenGL and the themed controls
            case WM_COMMAND:
                app->command(static_cast<Id>(LOWORD(w)), HIWORD(w));
                return 0;
            case WM_HSCROLL:
                app->readSliders();
                return 0;
            case WM_LBUTTONDOWN:
                if (app->inCanvas(x, y)) {
                    app->dragging = true;
                    SetCapture(hwnd);
                    app->placeAttractor(x, y);
                }
                return 0;
            case WM_RBUTTONDOWN:
                if (app->inCanvas(x, y)) {
                    app->orbiting = true;
                    app->previous = { x, y };
                    SetCapture(hwnd);
                }
                return 0;
            case WM_LBUTTONUP:
            case WM_RBUTTONUP:
            case WM_CAPTURECHANGED:
                app->stopInteraction();
                return 0;
            case WM_MOUSEMOVE:
                app->mouse(x, y);
                return 0;
            case WM_MOUSEWHEEL:
                app->camera.distance = std::clamp(app->camera.distance * std::exp(-GET_WHEEL_DELTA_WPARAM(w) * zoomSpeed),
                    minDistance, maxDistance);
                return 0;
            }
            return DefWindowProcW(hwnd, message, w, l);
        }
    } // namespace

    const std::array<SliderSpec, sliderCount> sliderSpecs{ {
        { L"Time scale", .25f, 2.75f, 30, L"{:.2f}x", &Settings::timeScale },
        { L"Softening", .03f, .13f, 30, L"{:.3f} (resets)", &Settings::softening },
        { L"Initial speed", .5f, 1.5f, 50, L"{:.2f}x (resets)", &Settings::initialSpeed },
        { L"Point size", 1, 6, 40, L"{:.1f} px", &Settings::pointSize },
        { L"Attractor mass", .1f, 3.1f, 30, L"{:.2f}", &Settings::attractorMass },
        { L"Attractor plane depth", -2, 2, 50, L"{:+.2f}", &Settings::depth },
    } };

    App::~App() {
        sim.reset();    // GPU objects need the context
        gpu.shutdown(); // the context needs the window's DC
        if (window)
            DestroyWindow(window);
    }

    void App::create(HINSTANCE instance) {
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
        if (!CreateWindowExW(0, wc.lpszClassName, appTitle, WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT,
            CW_USEDEFAULT, initialWidth, initialHeight, nullptr, nullptr, instance, this))
            throw std::runtime_error("Window creation failed.");
        gpu.initialize(window);
        sim = std::make_unique<Simulation>(gpu);
        createControls();
        modern::apply(window, { .sidebarWidth = panelWidth,
                               .designWidth = panelWidth,
                               .title = appTitle,
                               .subtitle = appSubtitle,
                               .primaryButtonId = std::to_underlying(Id::pause) });
        resize();
    }

    void App::createControls() {
        auto control = [&](const wchar_t* kind, const wchar_t* text, DWORD style, int x, int y, int w, int h,
            int id = 0) {
                return CreateWindowExW(0, kind, text, WS_CHILD | WS_VISIBLE | style, x, y, w, h, window,
                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), GetModuleHandleW(nullptr),
                    nullptr);
            };
        auto combo = [&](const wchar_t* label, int y, Id id, std::initializer_list<const wchar_t*> items,
            int initial) {
                control(L"STATIC", label, 0, margin, y, contentWidth, 21);
                HWND c = control(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, margin, y + 23, contentWidth, 180,
                    std::to_underlying(id));
                for (auto item : items)
                    SendMessageW(c, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(item));
                SendMessageW(c, CB_SETCURSEL, static_cast<WPARAM>(initial), 0);
                return c;
            };
        auto checkbox = [&](const wchar_t* text, int y, Id id, bool checked) {
            HWND box = control(L"BUTTON", text, BS_AUTOCHECKBOX | WS_TABSTOP, margin, y, contentWidth, 25,
                std::to_underlying(id));
            SendMessageW(box, BM_SETCHECK, checked ? BST_CHECKED : BST_UNCHECKED, 0);
            return box;
            };
        auto button = [&](const wchar_t* text, int x, int y, int w, Id id) {
            return control(L"BUTTON", text, BS_PUSHBUTTON | WS_TABSTOP, x, y, w, buttonHeight, std::to_underlying(id));
            };

        control(L"STATIC", appTitle, 0, margin, 14, contentWidth, 27);
        control(L"STATIC", appSubtitle, 0, margin, 43, contentWidth, 24);
        combos[comboIndex(Id::experiment)] =
            combo(L"Experiment (resets)", 76, Id::experiment,
                { L"Thick orbiting disk", L"Inclined disk encounter", L"Hierarchical three-body system",
                 L"Spherical star cluster" },
                0);
        combos[comboIndex(Id::bodies)] = combo(L"Body count (three-body: fixed 3)", 139, Id::bodies,
            { L"1,024 / fast", L"4,096 / balanced", L"8,192 / detailed" }, 1);
        combos[comboIndex(Id::colors)] =
            combo(L"Particle colors", 202, Id::colors, { L"Population", L"Speed", L"Gravitational potential" }, 0);
        combos[comboIndex(Id::accuracy)] =
            combo(L"Base substeps / accuracy", 265, Id::accuracy, { L"4 / fast", L"8 / balanced", L"16 / accurate" }, 1);
        for (int i = 0; i < sliderCount; ++i) {
            const int y = 332 + i * 54;
            labels[i] = control(L"STATIC", L"", 0, margin, y, contentWidth, 22);
            sliders[i] = control(TRACKBAR_CLASSW, L"", TBS_HORZ | WS_TABSTOP, margin - 6, y + 23, contentWidth + 12, 29,
                std::to_underlying(Id::slider) + i);
            SendMessageW(sliders[i], TBM_SETRANGE, TRUE, MAKELPARAM(0, 100));
            SendMessageW(sliders[i], TBM_SETPOS, TRUE, sliderSpecs[i].initial);
        }
        trailBox = checkbox(L"GPU orbit trails (up to 128 bodies)", 667, Id::trails, true);
        followBox = checkbox(L"Follow center of mass", 695, Id::follow, true);
        const int secondColumn = margin + contentWidth - buttonWidth;
        pauseButton = button(L"Pause", margin, 731, buttonWidth, Id::pause);
        button(L"Reset", secondColumn, 731, buttonWidth, Id::reset);
        button(L"Single step", margin, 773, buttonWidth, Id::step);
        button(L"Fit view", secondColumn, 773, buttonWidth, Id::fit);
        control(L"BUTTON", L"Export state CSV...", BS_PUSHBUTTON | WS_TABSTOP, margin, 815, contentWidth, 30,
            std::to_underlying(Id::exportCsv));
        control(L"STATIC",
            L"LMB hold: external attractor\nRMB: orbit   Wheel: zoom\nSpace: pause   R: reset   N: step\n"
            L"External forcing changes invariants",
            0, margin, 855, contentWidth, 82);
        status = control(L"STATIC", L"Initializing...", 0, panelWidth + 12, height - 58, width - panelWidth - 24, 54);
        readSliders();
        fit();
    }

    void App::fit() {
        sim->measure();
        camera = Camera{};
        camera.target = sim->center();
        followTarget = camera.target;
        camera.distance = std::clamp((sim->metrics.maxRadius() + camera.target.length()) * 3.6f, 2.5f, maxDistance);
    }

    void App::readSliders() {
        if (!sim)
            return;
        auto& s = sim->settings;
        const Settings before = s;
        for (int i = 0; i < sliderCount; ++i) {
            const auto& spec = sliderSpecs[i];
            const int position = static_cast<int>(SendMessageW(sliders[i], TBM_GETPOS, 0, 0));
            float value = spec.low + (spec.high - spec.low) * (static_cast<float>(position) / 100);
            s.*spec.target = value;
            const auto text = std::format(L"{}: {}", spec.label, std::vformat(spec.format, std::make_wformat_args(value)));
            SetWindowTextW(labels[i], text.c_str());
        }
        if (s.resetsOnChange(before)) {
            stopInteraction();
            sim->reset();
            followTarget = sim->center();
        }
    }

    void App::resize() {
        RECT r{};
        GetClientRect(window, &r);
        width = r.right;
        height = r.bottom;
        if (status)
            MoveWindow(status, panelWidth + 12, height - 58, std::max(1, width - panelWidth - 24), 54, TRUE);
    }

    void App::togglePause() {
        paused = !paused;
        SetWindowTextW(pauseButton, paused ? L"Resume" : L"Pause");
    }

    void App::advanceOne() {
        sim->tick(1);
        single = false;
    }

    void App::command(Id id, int code) {
        if (!sim)
            return;
        auto& s = sim->settings;
        switch (id) {
        case Id::experiment:
        case Id::bodies:
        case Id::colors:
        case Id::accuracy: {
            if (code != CBN_SELCHANGE)
                return;
            const int v = static_cast<int>(SendMessageW(combos[static_cast<size_t>(comboIndex(id))], CB_GETCURSEL, 0, 0));
            if (v < 0)
                return;
            if (id == Id::colors) {
                s.color = static_cast<ColorMode>(v);
                return;
            }
            if (id == Id::accuracy) {
                s.baseSubsteps = substepOptions[static_cast<size_t>(v)];
                return;
            }
            if (id == Id::experiment)
                s.scene = static_cast<Scene>(v);
            if (id == Id::bodies)
                s.count = bodyOptions[static_cast<size_t>(v)];
            stopInteraction();
            sim->reset();
            fit();
            return;
        }
        case Id::pause:
            togglePause();
            return;
        case Id::reset:
            stopInteraction();
            sim->reset();
            followTarget = sim->center();
            return;
        case Id::step:
            paused = true;
            single = true;
            SetWindowTextW(pauseButton, L"Resume");
            return;
        case Id::fit:
            stopInteraction();
            fit();
            return;
        case Id::trails:
            s.trails = isChecked(trailBox);
            return;
        case Id::follow:
            follow = isChecked(followBox);
            return;
        case Id::exportCsv:
            exportDialog();
            return;
        default:
            return;
        }
    }

    bool App::key(WPARAM pressed) {
        switch (pressed) {
        case VK_ESCAPE:
            running = false;
            return true;
        case VK_SPACE:
            togglePause();
            return true;
        case 'R':
            command(Id::reset, 0);
            return true;
        case 'N':
            command(Id::step, 0);
            return true;
        default:
            return false;
        }
    }

    bool App::pump() {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT)
                running = false;
            if (msg.message == WM_KEYDOWN && msg.hwnd == window && key(msg.wParam))
                continue; // simulation shortcuts apply while the canvas has focus
            if (IsDialogMessageW(window, &msg))
                continue; // Tab navigation between the panel controls
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        return running;
    }

    Viewport App::canvas() const {
        return { panelWidth, statusHeight, std::max(1, width - panelWidth), std::max(1, height - statusHeight) };
    }

    bool App::inCanvas(int x, int y) const {
        return x > panelWidth && x < width && y >= 0 && y < height - statusHeight;
    }

    V3 App::ray(int x, int y) const {
        const auto c = canvas();
        const float w = static_cast<float>(c.width), h = static_cast<float>(c.height);
        return camera.ray(2 * static_cast<float>(x - panelWidth) / w - 1, 1 - 2 * static_cast<float>(y) / h, w / h);
    }

    void App::placeAttractor(int x, int y) {
        if (!sim)
            return;
        auto& s = sim->settings;
        if (!planeReady) { // a camera-facing plane through the target, offset by the depth slider
            planeNormal = camera.forward();
            planePoint = camera.target + planeNormal * s.depth;
            planeReady = true;
        }
        const V3 d = ray(x, y);
        const float denominator = d.dot(planeNormal);
        const float t = std::abs(denominator) > 1e-6f ? (planePoint - camera.eye()).dot(planeNormal) / denominator : -1;
        s.external = inCanvas(x, y) && t > 0;
        if (s.external)
            s.attractor = camera.eye() + d * t;
    }

    void App::mouse(int x, int y) {
        if (orbiting) {
            camera.yaw += static_cast<float>(x - previous.x) * orbitSpeed;
            camera.pitch = std::clamp(camera.pitch + static_cast<float>(y - previous.y) * orbitSpeed, -maxPitch, maxPitch);
        }
        if (dragging)
            placeAttractor(x, y);
        previous = { x, y };
    }

    void App::stopInteraction() {
        dragging = false;
        orbiting = false;
        planeReady = false;
        if (sim)
            sim->settings.external = false;
        if (GetCapture() == window)
            ReleaseCapture();
    }

    void App::draw() {
        if (follow && !dragging)
            camera.target = camera.target + (followTarget - camera.target) * followEasing;
        glViewport(0, 0, width, height);
        glClearColor(.012f, .018f, .032f, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        // The header above the settings panel is painted by OpenGL too.
        glEnable(GL_SCISSOR_TEST);
        glScissor(0, 0, panelWidth, height);
        glClearColor(246.f / 255, 248.f / 255, 252.f / 255, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glDisable(GL_SCISSOR_TEST);
        sim->draw(camera, canvas());
    }

    void App::updateStatus() {
        sim->measure();
        followTarget = sim->center();
        const bool healthy = sim->healthy();
        if (!healthy) {
            paused = true;
            SetWindowTextW(pauseButton, L"Resume");
        }
        const wchar_t* note = !healthy ? L" | INVALID: reset required" : (sim->externalUsed ? L" | EXTERNAL FORCING USED" : L"");
        const auto text = std::format(L"{} bodies | {} substeps | GPU {:.2f} ms | {:.0f} fps | time {:.2f}\n"
            L"E drift {:.5f}% | P drift {:.2e} | L drift {:.2e}{}",
            sim->count(), sim->substeps(), sim->gpuMs, fps, sim->time, 100 * sim->energyError(),
            sim->momentumError(), sim->angularError(), note);
        SetWindowTextW(status, text.c_str());
    }

    void App::exportDialog() {
        wchar_t filename[MAX_PATH] = L"Gravity-state.csv";
        OPENFILENAMEW dialog{};
        dialog.lStructSize = sizeof(dialog);
        dialog.hwndOwner = window;
        dialog.lpstrFilter = L"CSV files\0*.csv\0All files\0*.*\0";
        dialog.lpstrFile = filename;
        dialog.nMaxFile = MAX_PATH;
        dialog.lpstrDefExt = L"csv";
        dialog.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
        if (!GetSaveFileNameW(&dialog))
            return;
        try {
            sim->exportState(filename);
        }
        catch (const std::exception& e) {
            MessageBoxA(window, e.what(), "State export", MB_ICONERROR);
        }
    }
}

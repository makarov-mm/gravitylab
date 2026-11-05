#pragma once
// Native window, settings panel, camera and attractor interaction, status line and CSV export.
#include "GpuApi.hpp"
#include "Math3D.hpp"
#include "Model.hpp"
#include "Simulation.hpp"
#include <array>
#include <memory>

namespace gravity {
    constexpr int panelWidth = 320;   // settings column
    constexpr int statusHeight = 64;  // status strip under the canvas
    constexpr int sliderCount = 6, comboCount = 4;
    constexpr int initialWidth = 1360, initialHeight = 1000, minimumWidth = 1080, minimumHeight = 760;
    constexpr const wchar_t* appTitle = L"Gravity Lab", * appSubtitle = L"Explore orbital dynamics";

    /// Control identifiers. Combos and sliders are consecutive so the index is id - first.
    enum class Id : int {
        experiment = 10, bodies, colors, accuracy, //
        slider = 20,                               // slider + 0..5
        pause = 30, reset, step, fit, exportCsv,   //
        trails = 40, follow
    };

    /// One settings slider: linear map from the 0..100 trackbar position to [low, high].
    struct SliderSpec {
        const wchar_t* label;
        float low, high;
        int initial;             // trackbar position 0..100
        const wchar_t* format;   // std::format specification for the value, with its unit
        float Settings::* target; // the Settings member driven by the slider
    };
    extern const std::array<SliderSpec, sliderCount> sliderSpecs;

    struct App {
        GpuApi gpu;
        std::unique_ptr<Simulation> sim;
        Camera camera;
        HWND window{}, status{}, pauseButton{}, trailBox{}, followBox{};
        std::array<HWND, comboCount> combos{};
        std::array<HWND, sliderCount> sliders{}, labels{};
        int width = initialWidth, height = initialHeight; // client size
        bool running = true, paused = false, single = false;
        bool orbiting = false, dragging = false, planeReady = false, follow = true;
        POINT previous{};               // last mouse position while orbiting
        V3 planePoint{}, planeNormal{}; // attractor plane, fixed for the duration of a drag
        V3 followTarget{};              // measured center of mass the camera eases toward
        float fps = 0;

        App() = default;
        App(const App&) = delete;
        App& operator=(const App&) = delete;
        ~App();

        void create(HINSTANCE instance);
        void createControls();
        void fit();
        void readSliders();
        void resize();
        void togglePause();
        void advanceOne();
        void command(Id id, int code);
        bool key(WPARAM pressed);
        /// Dispatches pending window messages; returns false once the application should exit.
        bool pump();
        Viewport canvas() const;
        bool inCanvas(int x, int y) const;
        V3 ray(int x, int y) const;
        void placeAttractor(int x, int y);
        void mouse(int x, int y);
        void stopInteraction();
        void draw();
        void updateStatus();
        void exportDialog();
    };
}

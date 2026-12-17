#include "engine.h"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace choir;
using Audio = py::array_t<float, py::array::c_style | py::array::forcecast>;

// PortAudio callback ABI. sounddevice handles device discovery and linking.
// There is one mono input, and the same processed signal on both outputs.
struct PaStreamCallbackTimeInfo;
extern "C" int render_live(const void *in, void *out, unsigned long frames,
                           const PaStreamCallbackTimeInfo *, unsigned long flags,
                           void *context) noexcept {
    auto *dst = static_cast<float *>(out);
    if (!dst) return 2;  // paAbort
    if (!context) {
        std::fill_n(dst, 2 * frames, 0.f);
        return 2;
    }
    auto &engine = *static_cast<Engine *>(context);
    if (!in || (flags & 0x0F)) {  // input/output underflow or overflow
        std::fill_n(dst, 2 * frames, 0.f);
        engine.faults.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    engine.render(static_cast<const float *>(in), dst, frames);
    for (size_t i = frames; i > 0; --i) {
        const float sample = dst[i - 1];
        dst[i * 2 - 2] = dst[i * 2 - 1] = sample;
    }
    return 0;
}

static py::array_t<float> process(Engine &engine, const Audio &input) {
    if (input.ndim() != 1 && input.ndim() != 2)
        throw py::value_error("expected (frames,) or (frames, channels)");
    const auto channels = input.ndim() == 1 ? 1 : input.shape(1);
    if (channels < 1 || channels > 64)
        throw py::value_error("expected 1 to 64 channels");
    py::array_t<float> output(input.shape(0));
    engine.render(input.data(), output.mutable_data(), input.shape(0), int(channels));
    return output;
}

PYBIND11_MODULE(_native, m) {
    py::class_<Engine>(m, "Engine")
        .def(py::init<int, unsigned, float, int, uint64_t, bool>())
        .def("process", &process)
        .def("generate", [](Engine &engine, size_t frames) {
            py::array_t<float> output(frames);
            for (size_t i = 0; i < frames; ++i)
                output.mutable_data()[i] = Engine::limit(engine.strength * .04f *
                    engine.mask.next({1.f, 1.f, 1.f}));
            return output;
        })
        .def_property("mode", [](const Engine &s) { return s.mode.load(); },
                      [](Engine &s, int mode) { s.mode.store(mode); })
        .def_property_readonly("active", [](const Engine &s) { return bool(s.active.load()); })
        .def_property_readonly("faults", [](const Engine &s) { return s.faults.load(); })
        .def_property_readonly("address", [](Engine &s) {
            return reinterpret_cast<uintptr_t>(&s);
        });
    m.attr("callback") = reinterpret_cast<uintptr_t>(&render_live);
    m.attr("engine_bytes") = sizeof(Engine);
}

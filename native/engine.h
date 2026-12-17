#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstddef>

namespace choir {
constexpr float tau = 6.28318530718f;
enum Profile : unsigned {
    White = 1, Pink = 2, Band = 4, Adaptive = 8,
    Typing = 16, Writing = 32, Impact = 64, Click = 128
};
enum Mode { Off, Balanced, Strict };
static_assert(std::atomic<int>::is_always_lock_free);

// A separate sequence is used for comfort noise, so even the generator's
// random draw count in balanced mode cannot affect strict samples.
struct Random {
    uint64_t state;
    explicit Random(uint64_t seed) : state(seed ? seed : 0x2545F4914F6CDD1DULL) {}
    float unit() noexcept {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return float((state * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.f;
    }
    float noise() noexcept { return 2 * unit() - 1; }
    float range(float a, float b) noexcept { return a + (b - a) * unit(); }
};

struct Bands {
    float a, b, low = 0, middle = 0;
    explicit Bands(int rate)
        : a(1 - std::exp(-tau * 320 / rate)), b(1 - std::exp(-tau * 3400 / rate)) {}
    std::array<float, 3> split(float x) noexcept {
        low += a * (x - low);
        middle += b * (x - middle);
        return {low, middle - low, x - middle};
    }
};

// A decaying resonator excited by a short noise burst. Start times are
// independent of the microphone signal.
struct Strike {
    int wait = 0, life = 0, burst = 0;
    float c1 = 0, c2 = 0, y1 = 0, y2 = 0, amplitude = 0;
    float next(Random &r, int rate, Profile type) noexcept {
        if (wait-- <= 0) {
            const bool hit = type == Impact;
            const bool key = type == Typing;
            const float frequency = hit ? r.range(380, 2600) : r.range(1350, 6200);
            const float decay = hit ? r.range(.005f, .024f) : r.range(.0015f, .008f);
            const float pole = std::exp(-1.f / (rate * decay));
            const float angle = tau * frequency / rate;
            c1 = 2 * pole * std::cos(angle);
            c2 = -pole * pole;
            amplitude = r.range(.65f, 1.65f) * std::sin(angle) * std::sqrt(48000.f / rate);
            y1 = y2 = 0;
            life = int(6 * decay * rate);
            burst = int(rate * r.range(.0006f, .002f));
            wait = int(rate * (key ? r.range(.035f, .148f) :
                               hit ? r.range(.065f, .29f) : r.range(.1f, .48f)));
        }
        if (life-- <= 0) return 0;
        const float drive = burst-- > 0 ? r.noise() * amplitude : 0;
        const float y = c1 * y1 + c2 * y2 + drive;
        y2 = y1;
        y1 = y;
        return y * .4f + drive;
    }
};

struct Friction {
    int remaining = 0;
    float target = 0, envelope = 0, low = 0, high = 0, color = 0, last = 0;
    float next(Random &r, int rate) noexcept {
        if (remaining-- <= 0) {
            remaining = int(rate * r.range(.018f, .109f));
            target = r.unit() < .24f ? 0 : r.range(.25f, 1.7f);
            color = 1 - std::exp(-tau * r.range(2500, 7200) / rate);
        }
        envelope += (target - envelope) * (240.f / rate);
        const float excitation = r.noise();
        high += color * (excitation - high);
        low += (4200.f / rate) * (high - low);
        // Bright strokes have a broadband scratch component. Vary it with
        // pressure, avoiding a stationary high-frequency noise floor.
        const float scratch = (excitation - last) * color * envelope;
        last = excitation;
        return envelope * (2.4f * (high - low) + 1.65f * scratch);
    }
};

struct Generator {
    int rate;
    unsigned profiles;
    Random rng;
    Bands bands;
    Strike key, impact, click;
    Friction friction;
    // Voss-McCartney pink noise. One random row changes per sample.
    std::array<float, 12> rows{};
    uint32_t counter = 0;
    float sum = 0;

    Generator(int sr, unsigned p, uint64_t seed)
        : rate(sr), profiles(p), rng(seed), bands(sr) {
        key.wait = int(rng.unit() * rate * .09f);
        impact.wait = int(rng.unit() * rate * .17f);
        click.wait = int(rng.unit() * rate * .23f);
    }

    float next(const std::array<float, 3> &shape) noexcept {
        float w = rng.noise();
        float result = 0;
        if (profiles & White) result += w;
        if (profiles & Pink) {
            uint32_t n = ++counter;
            unsigned i = 0;
            while (!(n & 1u) && i < rows.size() - 1) { n >>= 1; ++i; }
            const float value = rng.noise();
            sum += value - rows[i];
            rows[i] = value;
            result += .28f * (sum + w);
        }
        const auto parts = bands.split(w);
        if (profiles & Band) result += 2.5f * parts[1];
        if (profiles & Adaptive) {
            const float bed = 4.f * shape[0] * parts[0] + 1.25f * shape[1] * parts[1]
                              + .65f * shape[2] * parts[2];
            result += profiles & (Typing | Writing | Impact | Click) ? .65f * bed : bed;
        }
        if (profiles & (Typing | Writing | Impact | Click)) {
            // A continuous bed avoids advertising every synthetic event.
            result += .45f * parts[1] + .24f * parts[2];
        }
        if (profiles & Typing) result += key.next(rng, rate, Typing);
        if (profiles & Impact) result += impact.next(rng, rate, Impact);
        if (profiles & Click) result += click.next(rng, rate, Click);
        if (profiles & Writing) result += friction.next(rng, rate);
        return result;
    }
};

// Causal 10 ms analysis independent of host buffer boundaries. The slow
// estimates intentionally do not follow the envelope of individual clicks.
struct Analysis {
    Bands bands;
    int frame, used = 0, hold = 0, voice_frames = 0, voice_hold = 0;
    std::array<float, 3> energy{}, levels{.01f, .01f, .01f}, shape{1, 1, 1};
    float peak = 0, prior_high = .001f, gain = .015f, gate;
    bool automatic;
    explicit Analysis(int rate, bool automatic)
        : bands(rate), frame(rate / 100), gate(automatic ? 0.f : 1.f), automatic(automatic) {}

    void observe(float x) noexcept {
        const auto parts = bands.split(x);
        for (int i = 0; i < 3; ++i) energy[i] += parts[i] * parts[i];
        peak = std::max(peak, std::abs(x));
        if (++used < frame) return;
        std::array<float, 3> rms;
        for (int i = 0; i < 3; ++i) {
            rms[i] = std::sqrt(energy[i] / frame);
            levels[i] += .009f * (std::min(.15f, rms[i]) - levels[i]);
        }
        const float level = levels[0] + levels[1] + levels[2];
        for (int i = 0; i < 3; ++i)
            shape[i] = .55f + 1.35f * (levels[i] + .001f) / (level + .003f);

        // A speech proxy, not a recognizer. Sustained mid-band energy
        // reduces the masker, but never disables continuous protection.
        const bool voice = rms[1] > .006f && rms[1] > rms[2] * 1.5f;
        voice_frames = std::clamp(voice_frames + (voice ? 1 : -1), 0, 5);
        // Hold across syllable gaps and restore the level gradually, so
        // short pauses do not cause repeated bursts of masking.
        if (voice_frames >= 3) voice_hold = 32;
        else if (voice_hold > 0) --voice_hold;
        float target = .012f + .24f * level;
        if (voice_hold) target = std::min(.006f, .15f * target);
        gain += (target < gain ? .18f : .03f) * (target - gain);

        if (automatic) {
            const bool attack = rms[2] > std::max(.0003f, 2.4f * prior_high)
                                && peak > 2.5f * rms[2];
            const bool friction = rms[2] > .0005f && rms[2] > .65f * rms[1];
            if (attack || friction) hold = 55;
            else if (hold > 0) --hold;
            prior_high += .07f * (rms[2] - prior_high);
        }
        energy.fill(0);
        peak = 0;
        used = 0;
    }
    float mix_gain() noexcept {
        if (automatic) {
            const float step = (hold ? 2.f : -.1f) / frame;
            gate = std::clamp(gate + step, 0.f, 1.f);
        }
        return gain * gate;
    }
};

struct Engine {
    std::atomic<int> mode;
    const float strength;
    Generator mask, comfort;
    Analysis analysis;
    std::atomic<int> faults{0}, active{0};

    Engine(int sr, unsigned profiles, float level, int initial, uint64_t seed, bool automatic)
        : mode(initial), strength(level), mask(sr, profiles, seed),
          comfort(sr, Pink, seed ^ 0x9E3779B97F4A7C15ULL), analysis(sr, automatic) {}

    static float limit(float x) noexcept {
        const float a = std::abs(x);
        if (a <= .9f) return x;
        return std::copysign(1.f - .01f / (a - .8f), x);
    }

    // One writer owns DSP state. The control thread only touches atomics.
    void render(const float *input, float *out, size_t count, int channels = 1) noexcept {
        const int selected = mode.load(std::memory_order_relaxed);
        if (selected == Strict) {
            for (size_t i = 0; i < count; ++i)
                out[i] = .008f * comfort.next({1.f, 1.f, 1.f});
        } else {
            for (size_t i = 0; i < count; ++i) {
                float x = 0;
                for (int c = 0; c < channels; ++c) {
                    const float v = *input++;
                    if (std::isfinite(v)) x += std::clamp(v, -1.f, 1.f);
                }
                x /= channels;
                if (selected == Off) { out[i] = x; continue; }
                analysis.observe(x);
                const float noise = strength * analysis.mix_gain() * mask.next(analysis.shape);
                out[i] = noise == 0 ? x : limit(x + noise);
            }
        }
        active.store(selected == Strict || (selected == Balanced && strength > 0 &&
                     analysis.gate > 0), std::memory_order_relaxed);
    }
};
} // namespace choir

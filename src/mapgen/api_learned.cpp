// C API of the learned map generator (om_mapgen_model_*, om_mapgen_generate_learned,
// om_mapgen_paint_learned).
#include "../handles.hpp"
#include "learned.hpp"
#ifdef OM_GPU
#include "gpu.hpp"
#endif
#include "timing.hpp"

#include <string>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <thread>

struct om_mapgen_settings {
    om::gen::Params params;
};

struct om_mapgen_result {
    om::gen::Result result;
};

struct om_mapgen_model {
    std::unique_ptr<om::gen::LearnedModel> model;
};

extern "C" {

OM_API om_mapgen_model* OM_CALL om_mapgen_model_load(const void* data, size_t len, char* err, size_t err_size) {
    om::setError(err, err_size, "");
    try {
        return new om_mapgen_model{om::gen::LearnedModel::load(static_cast<const uint8_t*>(data), len)};
    } catch (const std::exception& e) {
        om::setError(err, err_size, e.what());
    } catch (...) {
        om::setError(err, err_size, "unknown error");
    }
    return nullptr;
}

OM_API void OM_CALL om_mapgen_model_free(om_mapgen_model* model) {
#ifdef OM_GPU
    if (model) om::nn::gpu::dropWeights();   // the GPU copies of the weights go by address
#endif
    delete model;
}

OM_API int OM_CALL om_mapgen_gpu_name(char* buf, size_t size) {
    std::string name;
#ifdef OM_GPU
    name = om::nn::gpu::deviceName();
#endif
    if (buf && size) {
        const size_t n = std::min(size - 1, name.size());
        std::memcpy(buf, name.data(), n);
        buf[n] = 0;
    }
    return name.empty() ? 0 : 1;
}

}  // extern "C"

namespace om::gen {

bool sameParams(const Params& a, const Params& b) {
    auto sameFeature = [](const Feature& x, const Feature& y) {
        return x.kind == y.kind && x.where == y.where && x.to == y.to && x.size == y.size && x.lava == y.lava;
    };
    if (a.features.size() != b.features.size()) return false;
    for (size_t i = 0; i < a.features.size(); ++i)
        if (!sameFeature(a.features[i], b.features[i])) return false;
    return a.width == b.width && a.height == b.height && a.seed == b.seed && a.mix == b.mix &&
           a.roughness == b.roughness && a.symmetry == b.symmetry && a.spawns == b.spawns &&
           a.spawnClearance == b.spawnClearance && a.spawnMargin == b.spawnMargin && a.spawnLayout == b.spawnLayout &&
           a.spawnFairness == b.spawnFairness && a.cliffs == b.cliffs && a.ramps == b.ramps &&
           a.volcanoes == b.volcanoes && a.lavaZoneTiles == b.lavaZoneTiles && a.smooth == b.smooth &&
           a.vegetationSpacing == b.vegetationSpacing && a.minBiome == b.minBiome && a.details == b.details &&
           a.landscape == b.landscape && a.rivers == b.rivers && a.mountains == b.mountains &&
           a.mountainDensity == b.mountainDensity && a.gorges == b.gorges && a.valleys == b.valleys &&
           a.plateaus == b.plateaus && a.mountainSpread == b.mountainSpread && a.learnedRocks == b.learnedRocks &&
           a.worldCutout == b.worldCutout && a.biomeCalm == b.biomeCalm && a.coherence == b.coherence &&
           a.calmTerrain == b.calmTerrain && a.lavaRock == b.lavaRock &&
           std::equal(a.volcanoSizes, a.volcanoSizes + 3, b.volcanoSizes) && a.craters == b.craters &&
           a.cracks == b.cracks && a.debris == b.debris && a.gradient == b.gradient &&
           std::equal(a.gradientGround, a.gradientGround + 2, b.gradientGround) &&
           std::equal(a.gradientTerrain, a.gradientTerrain + 2, b.gradientTerrain);
}

}  // namespace om::gen

namespace {

bool isSketchOnly(int quality) { return quality == OM_LEARNED_SKETCH || quality == OM_LEARNED_SKETCH_GOOD; }

/// om_mapgen_generate_learned and om_mapgen_paint_learned: draws the sketch
/// (unless `given` fits) and paints the map from it.
om_mapgen_result* runLearned(const om_profile* profile, const om_mapgen_model* model, const om::gen::Params& p,
                             int quality, int threads, om_progress_fn progress, void* user,
                             const om::gen::LearnedSketch* given, char* err, size_t err_size) {
    if (p.width < 16 || p.height < 16 || p.width > 1024 || p.height > 1024 || p.width % 8 || p.height % 8) {
        om::setError(err, err_size, "the learned generator needs map sizes of 16..1024 cells that are multiples of 8");
        return nullptr;
    }
    try {
        if (threads <= 0) threads = std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency()) / 2));
        struct Release {   // the network's kept buffers go back to the system after the run
            ~Release() { om::nn::bigRelease(); }
        } release;
        // Freed network buffers kept for reuse: 256 bytes per map cell, at most 128 MiB.
        om::nn::bigKeep(std::min(size_t(128) << 20, size_t(p.width) * size_t(p.height) * 256));
        om::nn::Pool pool(threads);
        // int8 products for fast and sketch, float for good; OM_MAPGEN_INT8=0/1 overrides (for comparing).
        bool int8 = quality != OM_LEARNED_GOOD && quality != OM_LEARNED_SKETCH_GOOD;
        if (const char* e = std::getenv("OM_MAPGEN_INT8"); e && *e) int8 = *e != '0';
        pool.setInt8(int8);
        pool.setGpu(p.device != 1);   // 0 automatic, 2 GPU: where the build and the machine have one
        om::gen::ProgressFn fn;
        if (progress) fn = [&](double f) { return progress(f, user) == 0; };
        om_mapgen_result* r = nullptr;
        {
            om::gen::timing::Scope all("total");
            // A given sketch drawn with other networks than this quality uses is drawn again
            // (the map would differ from om_mapgen_generate_learned otherwise).
            std::shared_ptr<om::gen::LearnedSketch> drawn;
            if (!given || given->int8 != int8) {
                om::gen::timing::Scope t("sketch");
                drawn = std::make_shared<om::gen::LearnedSketch>();
                drawn->sketch = om::gen::drawSketch(*model->model, p, pool, fn);
                drawn->params = p;
                drawn->int8 = int8;
            }
            const om::gen::Sketch& sk = drawn ? drawn->sketch : given->sketch;
            if (isSketchOnly(quality)) {
                r = new om_mapgen_result{};
                r->result.sketchWall = sk.wall;
                r->result.sketchGround = sk.ground;
                r->result.learnedSketch = std::move(drawn);
            } else {
                r = new om_mapgen_result{om::gen::paintMap(profile->profile, *model->model, p, sk, quality, pool, fn)};
            }
        }
        r->result.gpuRuns = pool.counts().gpu;
        r->result.cpuRuns = pool.counts().cpu;
        // The note says where the networks ran: the stage scopes of the
        // parallel threads are not counted (timing::Mute), these counters are.
        std::string note = "vector path: " + om::nn::vectorPath() + "\n  networks: " +
                           std::to_string(r->result.gpuRuns) + " runs on the GPU, " +
                           std::to_string(r->result.cpuRuns) + " on the CPU (device " + std::to_string(p.device) + ")";
        om::gen::timing::report("learned generator", note);
        return r;
    } catch (const om::gen::Cancelled&) {
        om::setError(err, err_size, "cancelled");
    } catch (const std::exception& e) {
        om::setError(err, err_size, e.what());
    } catch (...) {
        om::setError(err, err_size, "unknown error");
    }
    return nullptr;
}

}  // namespace

extern "C" {

OM_API om_mapgen_result* OM_CALL om_mapgen_generate_learned(const om_profile* profile, const om_mapgen_model* model,
                                                            const om_mapgen_settings* settings, int quality, int threads,
                                                            om_progress_fn progress, void* user, char* err,
                                                            size_t err_size) {
    om::setError(err, err_size, "");
    if (!profile || !model || !settings) {
        om::setError(err, err_size, "no profile, model or settings given");
        return nullptr;
    }
    if (quality < OM_LEARNED_SKETCH || quality > OM_LEARNED_SKETCH_GOOD) {
        om::setError(err, err_size, "quality must be 0 (sketch), 1 (fast), 2 (good) or 3 (sketch for good)");
        return nullptr;
    }
    return runLearned(profile, model, settings->params, quality, threads, progress, user, nullptr, err, err_size);
}

OM_API om_mapgen_result* OM_CALL om_mapgen_paint_learned(const om_profile* profile, const om_mapgen_model* model,
                                                         const om_mapgen_settings* settings,
                                                         const om_mapgen_result* sketch, int quality, int threads,
                                                         om_progress_fn progress, void* user, char* err,
                                                         size_t err_size) {
    om::setError(err, err_size, "");
    if (!profile || !model || !sketch) {
        om::setError(err, err_size, "no profile, model or sketch given");
        return nullptr;
    }
    const om::gen::LearnedSketch* given = sketch->result.learnedSketch.get();
    if (!given) {
        om::setError(err, err_size, "the result holds no sketch (use a sketch-only result of om_mapgen_generate_learned)");
        return nullptr;
    }
    if (quality != OM_LEARNED_FAST && quality != OM_LEARNED_GOOD) {
        om::setError(err, err_size, "quality must be 1 (fast) or 2 (good)");
        return nullptr;
    }
    if (settings && !om::gen::sameParams(settings->params, given->params)) {
        om::setError(err, err_size, "the settings differ from those the sketch was drawn with");
        return nullptr;
    }
    // The map comes from the sketch's settings; where it is computed (device,
    // not part of the map) from the settings of this call (oml#22).
    om::gen::Params p = given->params;
    if (settings) p.device = settings->params.device;
    return runLearned(profile, model, p, quality, threads, progress, user, given, err, err_size);
}

OM_API int OM_CALL om_mapgen_device_used(const om_mapgen_result* result, int64_t* gpu_runs, int64_t* cpu_runs) {
    const long g = result ? result->result.gpuRuns : 0, c = result ? result->result.cpuRuns : 0;
    if (gpu_runs) *gpu_runs = g;
    if (cpu_runs) *cpu_runs = c;
    return g > 0 ? 2 : c > 0 ? 1 : 0;
}

OM_API int OM_CALL om_mapgen_sketch_quality(const om_mapgen_result* result) {
    const om::gen::LearnedSketch* ls = result ? result->result.learnedSketch.get() : nullptr;
    return !ls ? -1 : ls->int8 ? OM_LEARNED_SKETCH : OM_LEARNED_SKETCH_GOOD;
}

OM_API int OM_CALL om_mapgen_sketch_size(const om_mapgen_result* result, int32_t* width, int32_t* height) {
    const int w = result ? result->result.sketchWall.w : 0, h = result ? result->result.sketchWall.h : 0;
    if (width) *width = w;
    if (height) *height = h;
    return w * h;
}

OM_API int OM_CALL om_mapgen_get_sketch(const om_mapgen_result* result, uint8_t* walls, uint8_t* grounds, int32_t max) {
    if (!result || max <= 0) return 0;
    const auto& sw = result->result.sketchWall.v;
    const auto& sg = result->result.sketchGround.v;
    const int n = static_cast<int>(std::min<size_t>(sw.size(), static_cast<size_t>(max)));
    for (int i = 0; i < n; ++i) {
        if (walls) walls[i] = static_cast<uint8_t>(sw[size_t(i)]);
        if (grounds) grounds[i] = static_cast<uint8_t>(sg[size_t(i)]);
    }
    return n;
}

}  // extern "C"

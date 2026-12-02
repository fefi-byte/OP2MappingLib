// Timing of the learned generator through the C API:
//   bench_learned <profiles/op2.json> <width> <height> [quality 1] [threads 8] [seed 3]
// Prints seconds, peak memory and the tile hash (FNV-1a 64 as in the tests).
// Quality 0 (sketch) has no tiles: the hash is then over the sketch, one value
// wall + 16 * ground per cell (half the map size), as in the tests.
// With OM_MAPGEN_TIMES=1 the library adds a table per stage (stderr).
#include <op2maplib/op2maplib.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#ifdef __linux__
#include <sys/resource.h>
#endif

static std::string readFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s profile.json width height [quality] [threads] [seed]\n", argv[0]);
        return 2;
    }
    const std::string profPath = argv[1];
    const int w = std::atoi(argv[2]), h = std::atoi(argv[3]);
    const int quality = argc > 4 ? std::atoi(argv[4]) : 1, threads = argc > 5 ? std::atoi(argv[5]) : 8;
    const int seed = argc > 6 ? std::atoi(argv[6]) : 3;
    char err[512] = {0};
    const std::string pj = readFile(profPath);
    om_profile* p = om_profile_load(pj.data(), pj.size(), err, sizeof err);
    if (!p) { std::fprintf(stderr, "profile: %s\n", err); return 1; }
    const size_t slash = profPath.find_last_of("/\\");
    const std::string net = readFile((slash == std::string::npos ? std::string() : profPath.substr(0, slash + 1)) + "op2-net.bin");
    om_mapgen_model* m = om_mapgen_model_load(net.data(), net.size(), err, sizeof err);
    if (!m) { std::fprintf(stderr, "model: %s\n", err); return 1; }
    om_mapgen_settings* s = om_mapgen_settings_create("learned");
    om_mapgen_set(s, "width", w);
    om_mapgen_set(s, "height", h);
    om_mapgen_set(s, "spawns", 2);
    om_mapgen_set_seed(s, static_cast<uint64_t>(seed));
    const auto t0 = std::chrono::steady_clock::now();
    om_mapgen_result* r = om_mapgen_generate_learned(p, m, s, quality, threads, nullptr, nullptr, err, sizeof err);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!r) { std::fprintf(stderr, "generate: %s\n", err); return 1; }
    std::vector<uint16_t> t;
    const char* what = "hash";
    if (quality == 0) {   // sketch only: no tiles, hash the sketch instead
        int32_t sw = 0, sh = 0;
        const int n = om_mapgen_sketch_size(r, &sw, &sh);
        std::vector<uint8_t> walls(static_cast<size_t>(n)), grounds(static_cast<size_t>(n));
        om_mapgen_get_sketch(r, walls.data(), grounds.data(), n);
        for (int i = 0; i < n; ++i) t.push_back(static_cast<uint16_t>(walls[size_t(i)] + 16 * grounds[size_t(i)]));
        what = "sketch hash";
    } else {
        t.resize(size_t(w) * h);
        om_mapgen_get_tiles(r, t.data(), w * h);
    }
    uint64_t hash = 1469598103934665603ull;   // as hashGrid in tests/blend_tests.cpp
    for (uint16_t v : t) {
        const int x = v;
        for (int b = 0; b < 4; ++b) {
            hash ^= uint64_t((x >> (8 * b)) & 0xff);
            hash *= 1099511628211ull;
        }
    }
    long peak = 0;
#ifdef __linux__
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    peak = ru.ru_maxrss / 1024;
#endif
    std::printf("%dx%d quality %d threads %d seed %d: %.2f s, peak %ld MB, %s %016llx\n", w, h, quality, threads, seed, sec,
                peak, what, static_cast<unsigned long long>(hash));
    om_mapgen_result_free(r);
    om_mapgen_settings_free(s);
    om_mapgen_model_free(m);
    om_profile_free(p);
    return 0;
}

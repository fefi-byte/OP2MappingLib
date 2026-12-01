// Quality figures of the learned generator through the C API, for comparing
// two library states (e.g. with and without map chunks):
//   quality_learned <profiles/op2.json> <width> <height> <seed> [threads 8] [image.ppm]
// Prints one line: passable, plateau, build, connected, mountains_leaky,
// unknown_pairs, cliff share, cliff pieces per 10k cells, pieces under 30
// cells, median piece size, and the tile hash. With an image path it writes
// the cell types as a PPM picture (cliffs dark, impassable grey, ground light).
#include <op2maplib/op2maplib.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string readFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s profile.json width height seed [threads] [image.ppm]\n", argv[0]);
        return 2;
    }
    const std::string profPath = argv[1];
    const int w = std::atoi(argv[2]), h = std::atoi(argv[3]), seed = std::atoi(argv[4]);
    const int threads = argc > 5 ? std::atoi(argv[5]) : 8;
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
    om_mapgen_set(s, "spawns", 4);
    om_mapgen_set_seed(s, static_cast<uint64_t>(seed));
    om_mapgen_result* r = om_mapgen_generate_learned(p, m, s, 1, threads, nullptr, nullptr, err, sizeof err);
    if (!r) { std::fprintf(stderr, "generate: %s\n", err); return 1; }
    const size_t n = size_t(w) * h;
    std::vector<uint16_t> t(n);
    om_mapgen_get_tiles(r, t.data(), w * h);
    std::vector<uint8_t> ct(n);
    om_mapgen_get_cell_types(r, ct.data(), w * h);
    uint64_t hash = 1469598103934665603ull;
    for (uint16_t v : t)
        for (int b = 0; b < 4; ++b) {
            hash ^= uint64_t((int(v) >> (8 * b)) & 0xff);
            hash *= 1099511628211ull;
        }
    // Cliff pieces (8-neighbour) of cliff cells (cell types 8, 9, 10).
    auto cliff = [&](size_t i) { return ct[i] >= 8 && ct[i] <= 10; };
    std::vector<int> label(n, 0), sizes;
    size_t cliffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!cliff(i)) continue;
        ++cliffs;
        if (label[i]) continue;
        const int id = static_cast<int>(sizes.size()) + 1;
        int size = 0;
        std::vector<size_t> st{i};
        label[i] = id;
        while (!st.empty()) {
            const size_t q = st.back();
            st.pop_back();
            ++size;
            const int x = int(q % size_t(w)), y = int(q / size_t(w));
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = x + dx, ny = y + dy;
                    if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                    const size_t ni = size_t(ny) * w + nx;
                    if (cliff(ni) && !label[ni]) { label[ni] = id; st.push_back(ni); }
                }
        }
        sizes.push_back(size);
    }
    std::vector<int> sorted = sizes;
    std::sort(sorted.begin(), sorted.end());
    const int small = int(std::count_if(sizes.begin(), sizes.end(), [](int v) { return v < 30; }));
    const int median = sorted.empty() ? 0 : sorted[sorted.size() / 2];
    std::printf("%dx%d seed %d: passable %.3f plateau %.3f build %.3f connected %.0f leaky %.0f unknown_pairs %.0f "
                "cliff %.4f pieces/10k %.2f small %d median %d hash %016llx\n",
                w, h, seed, om_mapgen_stat(r, "passable"), om_mapgen_stat(r, "plateau"), om_mapgen_stat(r, "build"),
                om_mapgen_stat(r, "connected"), om_mapgen_stat(r, "mountains_leaky"), om_mapgen_stat(r, "unknown_pairs"),
                double(cliffs) / double(n), double(sizes.size()) * 10000.0 / double(n), small, median,
                static_cast<unsigned long long>(hash));
    if (argc > 6) {
        std::FILE* f = std::fopen(argv[6], "wb");
        if (f) {
            std::fprintf(f, "P6\n%d %d\n255\n", w, h);
            for (size_t i = 0; i < n; ++i) {
                unsigned char c[3];
                const int v = ct[i];
                if (v >= 8 && v <= 10) { c[0] = 40; c[1] = 30; c[2] = 20; }
                else if (v == 1 || v == 6) { c[0] = 120; c[1] = 120; c[2] = 120; }
                else {
                    // ground by tile range, coarse: shades so biomes stay visible
                    const int g = (t[i] / 64) % 6;
                    const unsigned char pal[6][3] = {{200, 170, 120}, {170, 150, 110}, {215, 195, 140}, {140, 160, 100}, {185, 160, 130}, {160, 140, 120}};
                    c[0] = pal[g][0]; c[1] = pal[g][1]; c[2] = pal[g][2];
                }
                std::fwrite(c, 1, 3, f);
            }
            std::fclose(f);
        }
    }
    om_mapgen_result_free(r);
    om_mapgen_settings_free(s);
    om_mapgen_model_free(m);
    om_profile_free(p);
    return 0;
}

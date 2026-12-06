// Tests for the resource placement (om_resources_*, om_mapgen_place_resources;
// oml#25), through the public C API only.
//
// Usage: op2maplib_resources_tests <path to profiles/op2.json>
//
// Every site is checked against the rules on its own here (not with the
// library's code): building window buildable and free, reachable from every
// spawn (4-connected regions, world maps wrap), off the spawns' free circles
// and blocked cells, spacing per kind, ground under vents and fumaroles
// (rock / lava rock only; no sand); plus determinism and the counts.
#include "op2maplib/op2maplib.h"

#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::printf("  FAILED: %s  (%s:%d)\n", #cond, __FILE__, __LINE__);      \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

static std::string readFile(const char* path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::vector<om_resource> sitesOf(const om_resources* r) {
    std::vector<om_resource> v(static_cast<size_t>(om_resources_count(r)));
    for (int i = 0; i < static_cast<int>(v.size()); ++i) om_resources_get(r, i, &v[static_cast<size_t>(i)]);
    return v;
}

static unsigned long long hashSites(const std::vector<om_resource>& v) {
    unsigned long long h = 1469598103934665603ULL;
    for (const auto& s : v)
        for (int32_t x : {s.kind, s.x, s.y, s.yield, s.variant, s.sides, s.spawn}) {
            h ^= static_cast<uint32_t>(x);
            h *= 1099511628211ULL;
        }
    return h;
}

struct MapIn {
    int w = 0, h = 0;
    std::vector<uint8_t> cells, blocked, grounds;   // grounds: om_resource_ground bits, empty = none
    std::vector<int32_t> spawns;
};

// Checks every rule for every site, independently of the library's code.
static int verify(const MapIn& m, const std::vector<om_resource>& sites, double clearance, int margin, bool wrap,
                  const double spacing[3]) {
    int bad = 0;
    const int w = m.w, h = m.h;
    om_regions* reg = om_regions_find(w, h, m.cells.data(), 0, wrap ? OM_REGIONS_WRAP_X : 0);   // 4-connected
    const int ns = static_cast<int>(m.spawns.size() / 2);
    int spawnRegion = ns > 0 ? om_regions_at(reg, m.spawns[0], m.spawns[1]) : 0;
    auto idx = [&](int x, int y) {
        if (wrap) x = ((x % w) + w) % w;
        return y * w + x;
    };
    auto inMap = [&](int x, int y) { return y >= margin && y <= h - 1 - margin && (wrap || (x >= margin && x <= w - 1 - margin)); };
    const uint32_t buildable = (1u << 0) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 7) | (1u << 21);
    std::vector<int> owner(static_cast<size_t>(w) * h, -1);
    for (size_t i = 0; i < sites.size(); ++i) {
        const om_resource& s = sites[i];
        if (s.sides < 1 || s.sides > 3) { ++bad; std::printf("  site %zu: sides %d\n", i, s.sides); continue; }
        for (int b = 0; b < 2; ++b) {
            if (!(s.sides & (1 << b))) continue;
            const int x0 = b == 0 ? s.x - 2 : s.x - 1;
            for (int y = s.y - 1; y <= s.y + 1; ++y)
                for (int x = x0; x < x0 + 4; ++x) {
                    if (!inMap(x, y)) { ++bad; std::printf("  site %zu: window off the map at %d,%d\n", i, x, y); continue; }
                    const int c = idx(x, y);
                    if (!(buildable & (1u << m.cells[c]))) { ++bad; std::printf("  site %zu: cell type %d at %d,%d\n", i, m.cells[c], x, y); }
                    if (!m.blocked.empty() && m.blocked[c]) { ++bad; std::printf("  site %zu: blocked cell %d,%d\n", i, x, y); }
                    if (om_regions_at(reg, x % w < 0 ? x + w : x % w, y) != spawnRegion) { ++bad; std::printf("  site %zu: unreachable %d,%d\n", i, x, y); }
                    for (int k = 0; k < ns; ++k) {
                        long long dx = std::abs(x - m.spawns[2 * k]);
                        if (wrap && w - dx < dx) dx = w - dx;
                        const long long dy = y - m.spawns[2 * k + 1];
                        if (dx * dx + dy * dy <= static_cast<long long>(clearance * clearance)) { ++bad; std::printf("  site %zu: on spawn %d's ground\n", i, k); }
                    }
                    if (owner[c] >= 0 && owner[c] != static_cast<int>(i)) { ++bad; std::printf("  site %zu: window overlaps site %d\n", i, owner[c]); }
                    owner[c] = static_cast<int>(i);
                }
            // Ground under the building's two cells (the site is one of them).
            if (!m.grounds.empty() && s.kind >= OM_RESOURCE_MAGMA_VENT)
                for (int x = x0 + 1; x <= x0 + 2; ++x) {
                    const unsigned gb = m.grounds[idx(x, s.y)];
                    const bool ok = s.kind == OM_RESOURCE_MAGMA_VENT
                                        ? gb != 0 && (gb & ~unsigned(OM_RESOURCE_GROUND_ROCK | OM_RESOURCE_GROUND_LAVA_ROCK)) == 0
                                        : gb != 0 && (gb & OM_RESOURCE_GROUND_SAND) == 0;
                    if (!ok) { ++bad; std::printf("  site %zu (kind %d): ground %u at %d,%d\n", i, s.kind, gb, x, s.y); }
                }
        }
        const int g = s.kind <= 1 ? 0 : s.kind - 1;
        for (size_t j = 0; j < i; ++j) {
            const om_resource& o = sites[j];
            if ((o.kind <= 1 ? 0 : o.kind - 1) != g) continue;
            long long dx = std::abs(s.x - o.x);
            if (wrap && w - dx < dx) dx = w - dx;
            const long long dy = s.y - o.y;
            if (static_cast<double>(dx * dx + dy * dy) < spacing[g] * spacing[g]) { ++bad; std::printf("  site %zu: too near site %zu\n", i, j); }
        }
    }
    // All spawns in one region (else nothing can be reachable from all of them).
    for (int k = 1; k < ns; ++k)
        if (om_regions_at(reg, m.spawns[2 * k], m.spawns[2 * k + 1]) != spawnRegion) { ++bad; std::printf("  spawn %d not connected\n", k); }
    om_regions_free(reg);
    return bad;
}

// Ground bits of the profile's standard mapping table.
static std::vector<uint8_t> standardGrounds(const om_profile* p) {
    const int n = om_profile_standard_mapping_count(p);
    std::vector<om_mapping> maps(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) om_profile_standard_mapping(p, i, &maps[static_cast<size_t>(i)]);
    std::vector<uint8_t> g(static_cast<size_t>(n), 0);
    om_resource_tile_grounds(p, maps.data(), n, g.data());
    return g;
}

static MapIn fromResult(const om_mapgen_result* r, const std::vector<uint8_t>& stdGrounds) {
    MapIn m;
    m.w = om_mapgen_width(r);
    m.h = om_mapgen_height(r);
    m.cells.resize(static_cast<size_t>(m.w) * m.h);
    om_mapgen_get_cell_types(r, m.cells.data(), m.w * m.h);
    std::vector<uint16_t> tiles(m.cells.size());
    om_mapgen_get_tiles(r, tiles.data(), m.w * m.h);
    m.grounds.resize(m.cells.size());
    for (size_t i = 0; i < tiles.size(); ++i) m.grounds[i] = tiles[i] < stdGrounds.size() ? stdGrounds[tiles[i]] : 0;
    m.blocked.assign(m.cells.size(), 0);
    for (int z = 0; z < om_mapgen_lava_zone_count(r); ++z) {
        std::vector<int32_t> xy(static_cast<size_t>(om_mapgen_lava_zone_size(r, z)) * 2);
        const int n = om_mapgen_lava_zone_cells(r, z, xy.data(), static_cast<int32_t>(xy.size() / 2));
        for (int i = 0; i < n; ++i) m.blocked[static_cast<size_t>(xy[2 * i + 1]) * m.w + xy[2 * i]] = 1;
    }
    std::vector<int32_t> v(static_cast<size_t>(om_mapgen_point_count(r, OM_MAPGEN_VOLCANOES)) * 2);
    om_mapgen_get_points(r, OM_MAPGEN_VOLCANOES, v.data(), static_cast<int32_t>(v.size() / 2));
    for (size_t i = 0; i + 1 < v.size(); i += 2)
        for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx) {
                const int x = v[i] + dx, y = v[i + 1] + dy;
                if (x >= 0 && y >= 0 && x < m.w && y < m.h) m.blocked[static_cast<size_t>(y) * m.w + x] = 1;
            }
    m.spawns.resize(static_cast<size_t>(om_mapgen_point_count(r, OM_MAPGEN_SPAWNS)) * 2);
    om_mapgen_get_points(r, OM_MAPGEN_SPAWNS, m.spawns.data(), static_cast<int32_t>(m.spawns.size() / 2));
    return m;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: op2maplib_resources_tests <profiles/op2.json>\n");
        return 2;
    }
    const std::string json = readFile(argv[1]);
    char err[256];
    om_profile* p = om_profile_load(json.data(), json.size(), err, sizeof err);
    if (!p) {
        std::printf("FAILED to load profile: %s\n", err);
        return 1;
    }
    const double defSpacing[3] = {5, 10, 10};
    const std::vector<uint8_t> stdGrounds = standardGrounds(p);

    // --- Tile grounds -----------------------------------------------------------
    // Checked against the blend module's own reading of the profile: a fill or
    // decoration tile has exactly its ground's bit, a transition tile two bits
    // including the ground the blend map gives the cell.
    std::printf("tile grounds\n");
    {
        const int n = static_cast<int>(stdGrounds.size());
        CHECK(n == 2017);
        std::vector<om_mapping> maps(static_cast<size_t>(n));
        std::vector<uint16_t> row(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            om_profile_standard_mapping(p, i, &maps[static_cast<size_t>(i)]);
            row[static_cast<size_t>(i)] = static_cast<uint16_t>(i);
        }
        om_blend_map* bm = om_blend_create(p, n, 1, maps.data(), n, row.data(), err, sizeof err);
        CHECK(bm != nullptr);
        auto bitOfGround = [&](int g) -> unsigned {
            const char* id = om_profile_ground_id(p, g);
            const std::string s = id ? id : "";
            if (s == "mud") return OM_RESOURCE_GROUND_MUD;
            if (s == "roc") return OM_RESOURCE_GROUND_ROCK;
            if (s == "san") return OM_RESOURCE_GROUND_SAND;
            if (s == "lav") return OM_RESOURCE_GROUND_LAVA_ROCK;
            if (s == "veg") return OM_RESOURCE_GROUND_VEGETATION;
            if (s == "sno") return OM_RESOURCE_GROUND_SNOW;
            return 0;
        };
        int fills = 0, trans = 0, others = 0, unknown = 0, wrong = 0;
        for (int i = 0; i < n && bm; ++i) {
            const unsigned gb = stdGrounds[static_cast<size_t>(i)];
            const int role = om_blend_tile_role(bm, i, 0);
            const unsigned want = bitOfGround(om_blend_ground_at(bm, i, 0));
            int bits = 0;
            for (unsigned v = gb; v; v &= v - 1) ++bits;
            if (role == OM_TILE_FILL || role == OM_TILE_GROUND) {
                ++fills;
                if (gb != want) ++wrong;
            } else if (role == OM_TILE_TRANSITION) {
                ++trans;
                if (!(gb & want) || bits != 2) ++wrong;
            } else {
                ++others;
                if (!gb) ++unknown;
            }
        }
        CHECK(wrong == 0);
        std::printf("  %d fill/decoration, %d transition, %d other tiles (%d of unknown ground), %d wrong\n", fills,
                    trans, others, unknown, wrong);
        om_blend_free(bm);
        // Names are case-insensitive; unknown tilesets give 0.
        const om_mapping odd[3] = {{"WELL0008", 0}, {"nonsense", 0}, {"well0004", 120}};
        uint8_t g3[3] = {99, 99, 99};
        CHECK(om_resource_tile_grounds(p, odd, 3, g3) == 3);
        CHECK(g3[0] == OM_RESOURCE_GROUND_SAND && g3[1] == 0);
        CHECK(g3[2] == (OM_RESOURCE_GROUND_ROCK | OM_RESOURCE_GROUND_LAVA_ROCK));   // a lava rock / rock transition
        CHECK(om_resource_tile_grounds(nullptr, odd, 3, g3) == 0);
    }

    // --- Settings ------------------------------------------------------------
    std::printf("settings\n");
    {
        om_resource_settings* s = om_resource_settings_create();
        CHECK(s != nullptr);
        CHECK(om_resource_get(s, "ore_count") == 10);
        CHECK(om_resource_get(s, "rare_share") == 0.3);
        CHECK(om_resource_get(s, "fair_common") == 2 && om_resource_get(s, "fair_rare") == 1);
        CHECK(om_resource_set(s, "vents_cluster", 0.7) == 0 && om_resource_get(s, "vents_cluster") == 0.7);
        CHECK(om_resource_set(s, "nonsense", 1) == -1 && om_resource_get(s, "nonsense") == 0);
        CHECK(om_resource_set(nullptr, "ore_count", 1) == -1);
        om_resource_settings_free(s);
        CHECK(om_resources_place(0, 10, nullptr, nullptr, nullptr, nullptr, 0, nullptr, err, sizeof err) == nullptr && err[0]);
        CHECK(om_mapgen_place_resources(p, nullptr, nullptr, err, sizeof err) == nullptr && err[0]);
        CHECK(om_resources_count(nullptr) == 0 && om_resources_stat(nullptr, "missing") == 0);
    }

    // --- A hand-made map: a walled-off pocket, lava, a cliff band ------------
    std::printf("hand-made 64x64\n");
    {
        MapIn m;
        m.w = 64;
        m.h = 64;
        m.cells.assign(64 * 64, 0);   // fast passable
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 64; ++x) {
                if (x >= 40 && x <= 41) m.cells[y * 64 + x] = 9;         // a cliff wall from top to bottom ...
                if (x >= 30 && x < 36 && y >= 10 && y < 50) m.cells[y * 64 + x] = 6;   // impassable block
                if (x >= 5 && x < 12 && y >= 40 && y < 47) m.cells[y * 64 + x] = 25;   // lava wall
                if (x >= 14 && x < 20 && y >= 5 && y < 9) m.cells[y * 64 + x] = 22;    // rubble: passable, not buildable
            }
        m.blocked.assign(64 * 64, 0);
        for (int y = 20; y < 26; ++y)
            for (int x = 8; x < 16; ++x) m.blocked[y * 64 + x] = 1;
        m.spawns = {10, 10, 20, 54};   // both left of the wall: the pocket x > 41 is out of reach
        om_resource_settings* s = om_resource_settings_create();
        om_resource_set_seed(s, 42);
        om_resources* r = om_resources_place(64, 64, m.cells.data(), m.blocked.data(), nullptr, m.spawns.data(), 2, s, err,
                                             sizeof err);
        CHECK(r != nullptr);
        const auto sites = sitesOf(r);
        CHECK(verify(m, sites, 6, 2, false, defSpacing) == 0);
        for (const auto& x : sites) CHECK(x.x < 40);
        CHECK(om_resources_stat(r, "spawns_connected") == 1);
        CHECK(om_resources_stat(r, "fair_missing") == 0);
        CHECK(om_resources_stat(r, "placed_common") >= 4 && om_resources_stat(r, "placed_rare") >= 2);
        int fair[2] = {0, 0};
        for (const auto& x : sites)
            if (x.spawn >= 0) ++fair[x.spawn];
        CHECK(fair[0] == 3 && fair[1] == 3);
        // Determinism: same input and seed, same sites; another seed, other sites.
        om_resources* r2 = om_resources_place(64, 64, m.cells.data(), m.blocked.data(), nullptr, m.spawns.data(), 2, s, err,
                                              sizeof err);
        CHECK(hashSites(sitesOf(r2)) == hashSites(sites));
        om_resources_free(r2);
        om_resource_set_seed(s, 43);
        r2 = om_resources_place(64, 64, m.cells.data(), m.blocked.data(), nullptr, m.spawns.data(), 2, s, err, sizeof err);
        CHECK(hashSites(sitesOf(r2)) != hashSites(sites));
        om_resources_free(r2);
        // The spawns cut apart: reported, nothing goes beyond the first spawn's region.
        const int32_t apart[4] = {10, 10, 52, 30};
        r2 = om_resources_place(64, 64, m.cells.data(), m.blocked.data(), nullptr, apart, 2, s, err, sizeof err);
        CHECK(r2 && om_resources_stat(r2, "spawns_connected") == 0);
        for (const auto& x : sitesOf(r2)) CHECK(x.x < 40);
        om_resources_free(r2);
        // Yield left to the mission; richness 1 = all 3 bars.
        om_resource_set(s, "ore_yield_by_mission", 1);
        r2 = om_resources_place(64, 64, m.cells.data(), m.blocked.data(), nullptr, m.spawns.data(), 2, s, err, sizeof err);
        for (const auto& x : sitesOf(r2)) CHECK(x.yield == -1 && x.variant == -1);
        om_resources_free(r2);
        om_resource_set(s, "ore_yield_by_mission", 0);
        om_resource_set(s, "ore_richness", 1);
        r2 = om_resources_place(64, 64, m.cells.data(), m.blocked.data(), nullptr, m.spawns.data(), 2, s, err, sizeof err);
        for (const auto& x : sitesOf(r2))
            if (x.kind <= 1) CHECK(x.yield == 0 && x.variant >= 0 && x.variant <= 2);
            else CHECK(x.yield == -1);
        om_resources_free(r2);
        std::printf("  %zu sites, hash %016llx\n", sites.size(), hashSites(sites));
        om_resources_free(r);
        om_resource_settings_free(s);
    }

    // --- Ground rule: vents on rock / lava rock only, fumaroles never on sand ---
    std::printf("ground rule\n");
    {
        // Bands across a flat map: sand | mud | rock | lava rock | rock/sand mix.
        MapIn m;
        m.w = 128;
        m.h = 64;
        m.cells.assign(128 * 64, 0);
        m.grounds.assign(128 * 64, 0);
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 128; ++x) {
                uint8_t g = OM_RESOURCE_GROUND_SAND;
                if (x >= 30) g = OM_RESOURCE_GROUND_MUD;
                if (x >= 55) g = OM_RESOURCE_GROUND_ROCK;
                if (x >= 80) g = OM_RESOURCE_GROUND_LAVA_ROCK;
                if (x >= 105) g = OM_RESOURCE_GROUND_ROCK | OM_RESOURCE_GROUND_SAND;
                m.grounds[static_cast<size_t>(y) * 128 + x] = g;
            }
        m.spawns = {64, 32};
        om_resource_settings* s = om_resource_settings_create();
        om_resource_set(s, "vents_count", 8);
        om_resource_set(s, "fumaroles_count", 8);
        om_resource_set(s, "fair_vents", 1);
        om_resource_set(s, "fair_fumaroles", 1);
        om_resource_set(s, "ore_count", 40);
        om_resource_set_seed(s, 5);
        om_resources* r = om_resources_place(128, 64, m.cells.data(), nullptr, m.grounds.data(), m.spawns.data(), 1,
                                             s, err, sizeof err);
        CHECK(r != nullptr);
        const auto sites = sitesOf(r);
        CHECK(verify(m, sites, 6, 2, false, defSpacing) == 0);
        int vents = 0, fums = 0, oreSand = 0;
        for (const auto& x : sites) {
            if (x.kind == OM_RESOURCE_MAGMA_VENT) { ++vents; CHECK(x.x >= 55 && x.x < 105); }
            if (x.kind == OM_RESOURCE_FUMAROLE) { ++fums; CHECK(x.x >= 30 && x.x < 105); }
            if (x.kind <= OM_RESOURCE_RARE_ORE && x.x < 30) ++oreSand;
        }
        CHECK(vents == 4 && fums == 4 && om_resources_stat(r, "missing") == 0 && om_resources_stat(r, "fair_missing") == 0);
        CHECK(oreSand > 0);   // ore has no ground rule
        // Without the ground layer the same call may use sand: the rule comes from the grounds only.
        om_resources* r2 = om_resources_place(128, 64, m.cells.data(), nullptr, nullptr, m.spawns.data(), 1, s, err,
                                              sizeof err);
        bool sandVent = false;
        for (const auto& x : sitesOf(r2)) sandVent = sandVent || (x.kind >= OM_RESOURCE_MAGMA_VENT && (x.x < 55 || x.x >= 105));
        CHECK(sandVent);
        om_resources_free(r2);
        // All sand: no vent, no fumarole; reported as missing (fair ones too). Unknown ground (0): the same.
        for (uint8_t g : {uint8_t(OM_RESOURCE_GROUND_SAND), uint8_t(0)}) {
            std::vector<uint8_t> all(m.grounds.size(), g);
            r2 = om_resources_place(128, 64, m.cells.data(), nullptr, all.data(), m.spawns.data(), 1, s, err, sizeof err);
            CHECK(om_resources_stat(r2, "placed_vents") == 0 && om_resources_stat(r2, "placed_fumaroles") == 0);
            CHECK(om_resources_stat(r2, "placed_common") > 0);
            CHECK(om_resources_stat(r2, "missing") == 8 && om_resources_stat(r2, "fair_missing") == 2);
            om_resources_free(r2);
        }
        std::printf("  %zu sites, vents %d, fumaroles %d, ore on sand %d\n", sites.size(), vents, fums, oreSand);
        om_resources_free(r);
        om_resource_settings_free(s);
    }

    // --- World maps wrap in x ---------------------------------------------------
    std::printf("world map wrap\n");
    {
        MapIn m;
        m.w = 512;
        m.h = 64;
        m.cells.assign(512 * 64, 0);
        for (int y = 0; y < 64; ++y) m.cells[y * 512 + 256] = 6;   // a wall across the map at x = 256
        m.spawns = {100, 32};
        om_resource_settings* s = om_resource_settings_create();
        om_resource_set(s, "ore_count", 40);
        om_resource_set(s, "wrap_x", 0);
        om_resources* r = om_resources_place(512, 64, m.cells.data(), nullptr, nullptr, m.spawns.data(), 1, s, err, sizeof err);
        bool right = false;
        for (const auto& x : sitesOf(r)) right = right || x.x > 256;
        CHECK(!right);   // without wrap the right half is out of reach
        CHECK(verify(m, sitesOf(r), 6, 2, false, defSpacing) == 0);
        om_resources_free(r);
        om_resource_set(s, "wrap_x", -1);   // auto: 512 wide wraps
        r = om_resources_place(512, 64, m.cells.data(), nullptr, nullptr, m.spawns.data(), 1, s, err, sizeof err);
        right = false;
        bool seam = false;
        for (const auto& x : sitesOf(r)) {
            right = right || x.x > 256;
            seam = seam || x.x < 2 || x.x > 509;
        }
        CHECK(right);
        CHECK(verify(m, sitesOf(r), 6, 2, true, defSpacing) == 0);
        std::printf("  %d sites, right half reached %d, at the seam %d\n", om_resources_count(r), int(right), int(seam));
        om_resources_free(r);
        om_resource_settings_free(s);
    }

    // --- Generated maps, 64x64 .. 1024x512 ------------------------------------
    std::printf("generated maps\n");
    {
        struct Case {
            const char* tpl;
            int w, h, spawns;
            double mountains, cliffs;
            int symmetry;
        };
        const Case cases[] = {
            {"plains", 64, 64, 2, 0, 0, 1},
            {"canyon", 128, 128, 4, 0, 0.25, 4},
            {"plains", 128, 128, 2, 0.14, 0, 0},
            {"desert", 256, 128, 2, 0, 0, 1},
            {"newterra", 256, 256, 4, 0, 0, 0},
            {"plains", 512, 256, 4, 0.1, 0, 0},
            {"ice", 512, 512, 6, 0, 0, 0},
            {"plains", 1024, 512, 8, 0, 0, 0},
        };
        for (const Case& c : cases)
            for (uint64_t seed : {1ULL, 2ULL, 3ULL}) {
                om_mapgen_settings* ms = om_mapgen_settings_create(c.tpl);
                om_mapgen_set(ms, "width", c.w);
                om_mapgen_set(ms, "height", c.h);
                om_mapgen_set(ms, "spawns", c.spawns);
                om_mapgen_set(ms, "symmetry", c.symmetry);
                if (c.mountains > 0) om_mapgen_set(ms, "mountains", c.mountains);
                if (c.cliffs > 0) om_mapgen_set(ms, "cliffs", c.cliffs);
                om_mapgen_set_seed(ms, seed);
                om_mapgen_result* g = om_mapgen_generate(p, ms, err, sizeof err);
                CHECK(g != nullptr);
                if (!g) { om_mapgen_settings_free(ms); continue; }
                const MapIn m = fromResult(g, stdGrounds);
                om_resource_settings* s = om_resource_settings_create();
                om_resource_set_seed(s, seed);
                const auto t0 = std::chrono::steady_clock::now();
                om_resources* r = om_mapgen_place_resources(p, g, s, err, sizeof err);
                const double ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                CHECK(r != nullptr);
                const auto sites = sitesOf(r);
                const bool wrap = c.w >= 512;
                const int bad = verify(m, sites, 6, 2, wrap, defSpacing);
                CHECK(bad == 0);
                const bool connected = om_mapgen_stat(g, "connected") >= 0.5;
                CHECK(om_resources_stat(r, "spawns_connected") == (connected ? 1 : 0));
                if (connected) {
                    CHECK(om_resources_stat(r, "missing") == 0);
                    CHECK(om_resources_stat(r, "fair_missing") == 0);
                }
                om_resources* r2 = om_mapgen_place_resources(p, g, s, err, sizeof err);
                CHECK(hashSites(sitesOf(r2)) == hashSites(sites));
                om_resources_free(r2);
                std::printf("  %-8s %4dx%-3d seed %llu: %3zu sites (common %d rare %d vents %d fumaroles %d), "
                            "missing %d, fair spread %d, %.0f ms, hash %016llx\n",
                            c.tpl, c.w, c.h, static_cast<unsigned long long>(seed), sites.size(),
                            int(om_resources_stat(r, "placed_common")), int(om_resources_stat(r, "placed_rare")),
                            int(om_resources_stat(r, "placed_vents")), int(om_resources_stat(r, "placed_fumaroles")),
                            int(om_resources_stat(r, "missing")), int(om_resources_stat(r, "fair_spread")), ms_,
                            hashSites(sites));
                om_resources_free(r);
                om_resource_settings_free(s);
                om_mapgen_result_free(g);
                om_mapgen_settings_free(ms);
            }
    }

    // Golden sites (tests/vectors/resources.json): plains 128x128, seed 9, 4
    // spawns; default settings with seed 9. Shared with the bindings.
    std::printf("golden\n");
    {
        om_mapgen_settings* ms = om_mapgen_settings_create("plains");
        om_mapgen_set(ms, "width", 128);
        om_mapgen_set(ms, "height", 128);
        om_mapgen_set(ms, "spawns", 4);
        om_mapgen_set_seed(ms, 9);
        om_mapgen_result* g = om_mapgen_generate(p, ms, err, sizeof err);
        om_resource_settings* s = om_resource_settings_create();
        om_resource_set_seed(s, 9);
        om_resources* r = om_mapgen_place_resources(p, g, s, err, sizeof err);
        char hex[32];
        std::snprintf(hex, sizeof hex, "%016llx", hashSites(sitesOf(r)));
        const std::string prof = argv[1];
        const size_t slash = prof.find_last_of("/\\");
        const std::string dir = slash == std::string::npos ? std::string(".") : prof.substr(0, slash);
        const std::string vec = readFile((dir + "/../tests/vectors/resources.json").c_str());
        std::printf("  hash %s\n", hex);
        CHECK(!vec.empty() && vec.find(hex) != std::string::npos);
        om_resources_free(r);
        om_resource_settings_free(s);
        om_mapgen_result_free(g);
        om_mapgen_settings_free(ms);
    }

    om_profile_free(p);
    if (g_failures) {
        std::printf("%d check(s) FAILED\n", g_failures);
        return 1;
    }
    std::printf("all resource checks passed\n");
    return 0;
}

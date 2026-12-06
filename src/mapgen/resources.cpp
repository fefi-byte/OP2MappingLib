// Resources (oml#25): ore beacons, magma vents and fumaroles on a map.
//
// Every site needs room for its building: Common/Rare Ore Mine, Magma Well
// and Geothermal Plant are all 2x1 (editor game_data.py, Outpost 2), and the
// game wants a one-cell border around a building, so a site needs a 4x3
// window of buildable cells with the site under one of the building's two
// cells (the engine takes the beacon under either; op2-ki ore/routes.rs
// mines_corner). The windows of all sides a site reports stay free of other
// sites. Every window cell lies in the region of the first spawn (4-connected
// passable cells, world maps wrap in x), which is stricter than the
// 8-connected regions of om_regions_find: no site hangs on a diagonal gap.
//
// Order: fair sites first (every spawn in turn, nearest free site by driving
// distance that is closer to it than to any other spawn), then the rest per
// kind (vents, fumaroles, ore), either next to a site of the same kind
// (cluster) or the best of a few random candidates far from the others
// (spread). A final scan over all candidates finds room whenever there is any.
//
// Ground (oml#25, user rule 06.12.): a magma vent and the two cells of its
// Magma Well lie on rock or lava rock only; a fumarole and its Geothermal
// Plant never touch sand. The ground of a cell comes from its tile
// (om_resource_tile_grounds: the profile's grounds of fill, decoration and
// transition tiles, cliff families, the tileset's grounds for tiles the
// profile does not list); cells of unknown ground take neither. Ore beacons
// have no ground rule. Without a ground layer (grounds NULL) only the cell
// types count.
//
// All randomness comes from one om::Rng in a fixed order; no threads, no
// floating point that could differ between compilers (integer distances, one
// double comparison per draw), so the sites are the same everywhere.
#include "../handles.hpp"
#include "../rng.hpp"
#include "generate.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <string>
#include <cctype>
#include <unordered_map>
#include <vector>

struct om_mapgen_result {
    om::gen::Result result;
};

namespace {

// Kind groups for counts, spacing and clustering: both ores are one group.
enum Group { kOre = 0, kVents = 1, kFumaroles = 2 };

struct Settings {
    uint64_t seed = 1;
    double count[3] = {10, 2, 2};
    double cluster[3] = {0.3, 0.2, 0.2};
    double spacing[3] = {5, 10, 10};
    double rareShare = 0.3;
    double richness = 0.5;
    double yieldByMission = 0;
    double fair = 1;
    double fairN[4] = {2, 1, 0, 0};   // per om_resource_kind
    double fairReach = -1;
    double fairMin = -1;
    double spawnClearance = 6;
    double edgeMargin = 2;
    double wrapX = -1;
};

double* settingField(Settings& s, const char* key) {
    if (!key) return nullptr;
    const std::string k = key;
    static const char* groups[3] = {"ore", "vents", "fumaroles"};
    for (int g = 0; g < 3; ++g) {
        const std::string n = groups[g];
        if (k == n + "_count") return &s.count[g];
        if (k == n + "_cluster") return &s.cluster[g];
        if (k == n + "_spacing") return &s.spacing[g];
    }
    if (k == "rare_share") return &s.rareShare;
    if (k == "ore_richness") return &s.richness;
    if (k == "ore_yield_by_mission") return &s.yieldByMission;
    if (k == "fair") return &s.fair;
    if (k == "fair_common") return &s.fairN[OM_RESOURCE_COMMON_ORE];
    if (k == "fair_rare") return &s.fairN[OM_RESOURCE_RARE_ORE];
    if (k == "fair_vents") return &s.fairN[OM_RESOURCE_MAGMA_VENT];
    if (k == "fair_fumaroles") return &s.fairN[OM_RESOURCE_FUMAROLE];
    if (k == "fair_reach") return &s.fairReach;
    if (k == "fair_min") return &s.fairMin;
    if (k == "spawn_clearance") return &s.spawnClearance;
    if (k == "edge_margin") return &s.edgeMargin;
    if (k == "wrap_x") return &s.wrapX;
    return nullptr;
}

int groupOf(int kind) {
    if (kind == OM_RESOURCE_MAGMA_VENT) return kVents;
    if (kind == OM_RESOURCE_FUMAROLE) return kFumaroles;
    return kOre;
}

// Cell types a building may stand on (and its border): fast, slow and medium
// passable and bulldozed ground. Not rubble or tubes, never cliffs, walls or lava.
constexpr uint32_t kBuildable = (1u << 0) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 7) | (1u << 21);

int clampInt(double v, int lo, int hi) {
    if (!(v == v)) return lo;   // NaN
    if (v < lo) return lo;
    if (v > hi) return hi;
    return static_cast<int>(std::lround(v));
}

class Placer {
public:
    Placer(int w, int h, const uint8_t* cellTypes, const uint8_t* blocked, const uint8_t* grounds,
           std::vector<std::pair<int, int>> spawns, const Settings& s)
        : w_(w), h_(h), ct_(cellTypes), blocked_(blocked), grounds_(grounds), spawns_(std::move(spawns)), s_(s),
          rng_(s.seed) {
        wrap_ = s.wrapX < 0 ? (w >= 512) : (s.wrapX >= 0.5);
        passMask_ = om_cell_types_passable_mask();
    }

    void run() {
        findRegion();
        computeBase();
        for (size_t i = 0; i < spawns_.size(); ++i) dist_.push_back(bfs(spawns_[i]));
        const long long area = static_cast<long long>(w_) * h_;
        int wanted[4];
        const int ore = clampInt(s_.count[kOre] * area / 16384.0, 0, 1 << 20);
        wanted[OM_RESOURCE_RARE_ORE] = clampInt(ore * std::min(1.0, std::max(0.0, s_.rareShare)), 0, ore);
        wanted[OM_RESOURCE_COMMON_ORE] = ore - wanted[OM_RESOURCE_RARE_ORE];
        wanted[OM_RESOURCE_MAGMA_VENT] = clampInt(s_.count[kVents] * area / 16384.0, 0, 1 << 20);
        wanted[OM_RESOURCE_FUMAROLE] = clampInt(s_.count[kFumaroles] * area / 16384.0, 0, 1 << 20);
        const bool fair = s_.fair >= 0.5 && !spawns_.empty();
        if (fair)
            for (int k = 0; k < 4; ++k)
                wanted[k] = std::max(wanted[k], clampInt(s_.fairN[k], 0, 1000) * static_cast<int>(spawns_.size()));
        for (int k = 0; k < 4; ++k) wanted_[k] = wanted[k];
        if (fair) placeFair();
        // The rest: vents and fumaroles first (fewer, wider spacing), then the ores mixed.
        int have[4] = {0, 0, 0, 0};
        for (const auto& r : sites_) ++have[r.kind];
        for (int kind : {OM_RESOURCE_MAGMA_VENT, OM_RESOURCE_FUMAROLE})
            for (int i = have[kind]; i < wanted[kind]; ++i) placeOne(kind);
        std::vector<int> ores;
        for (int i = have[OM_RESOURCE_COMMON_ORE]; i < wanted[OM_RESOURCE_COMMON_ORE]; ++i)
            ores.push_back(OM_RESOURCE_COMMON_ORE);
        for (int i = have[OM_RESOURCE_RARE_ORE]; i < wanted[OM_RESOURCE_RARE_ORE]; ++i)
            ores.push_back(OM_RESOURCE_RARE_ORE);
        for (size_t i = ores.size(); i > 1; --i)   // Fisher-Yates, fixed draw order
            std::swap(ores[i - 1], ores[static_cast<size_t>(rng_.integers(0, static_cast<int64_t>(i)))]);
        for (int kind : ores) placeOne(kind);
    }

    std::vector<om_resource> sites_;
    int wanted_[4] = {0, 0, 0, 0};
    bool spawnsConnected_ = true;
    int fairMissing_ = 0;
    double fairSpread_ = -1;

private:
    int w_, h_;
    const uint8_t* ct_;
    const uint8_t* blocked_;
    const uint8_t* grounds_;          // ground bits per cell (om_resource_ground), or null
    std::vector<std::pair<int, int>> spawns_;
    Settings s_;
    om::Rng rng_;
    bool wrap_ = false;
    uint32_t passMask_ = 0;
    std::vector<int> label_;          // region per cell (4-connected passable), -1 = none
    int main_ = -1;                   // region of the sites
    std::vector<uint8_t> base_[3];    // per group and cell: sides whose window is buildable and whose
                                      // building cells have the group's ground (bits 0, 1)
    std::vector<uint8_t> used_;       // window cells taken by placed sites
    std::vector<int> cand_[3];        // per group: cells with base_ != 0, row by row
    std::vector<int> field_;          // per site: its field, -1 = none (fair)
    std::vector<int> fieldSize_;      // per field: sites in it
    std::vector<std::vector<int>> dist_;   // per spawn: driving distance, -1 unreachable

    bool passable(int i) const { return ct_[i] < 32 && (passMask_ & (1u << ct_[i])) != 0; }

    // Cell index of (x, y), wrapping x on world maps; -1 off the map.
    int index(int x, int y) const {
        if (y < 0 || y >= h_) return -1;
        if (wrap_) x = ((x % w_) + w_) % w_;
        else if (x < 0 || x >= w_) return -1;
        return y * w_ + x;
    }

    long long dist2(int ax, int ay, int bx, int by) const {
        long long dx = std::abs(ax - bx);
        if (wrap_) dx = std::min<long long>(dx, w_ - dx);
        const long long dy = ay - by;
        return dx * dx + dy * dy;
    }

    std::vector<int> bfs(std::pair<int, int> from) const {
        std::vector<int> d(static_cast<size_t>(w_) * h_, -1);
        const int s = startCell(from);
        if (s < 0) return d;
        std::deque<int> q;
        d[s] = 0;
        q.push_back(s);
        static const int dx[4] = {0, 1, 0, -1}, dy[4] = {-1, 0, 1, 0};
        while (!q.empty()) {
            const int c = q.front();
            q.pop_front();
            const int x = c % w_, y = c / w_;
            for (int k = 0; k < 4; ++k) {
                const int n = index(x + dx[k], y + dy[k]);
                if (n < 0 || d[n] >= 0 || !passable(n)) continue;
                d[n] = d[c] + 1;
                q.push_back(n);
            }
        }
        return d;
    }

    // The spawn's cell, or the nearest passable cell within 3 (spawns on a
    // passable cell are the rule; this only guards odd input).
    int startCell(std::pair<int, int> p) const {
        for (int r = 0; r <= 3; ++r)
            for (int y = p.second - r; y <= p.second + r; ++y)
                for (int x = p.first - r; x <= p.first + r; ++x) {
                    const int i = index(x, y);
                    if (i >= 0 && passable(i)) return i;
                }
        return -1;
    }

    void findRegion() {
        label_.assign(static_cast<size_t>(w_) * h_, -1);
        std::vector<int> sizes;
        static const int dx[4] = {0, 1, 0, -1}, dy[4] = {-1, 0, 1, 0};
        std::deque<int> q;
        for (int i = 0; i < w_ * h_; ++i) {
            if (label_[i] >= 0 || !passable(i)) continue;
            const int id = static_cast<int>(sizes.size());
            int n = 0;
            label_[i] = id;
            q.push_back(i);
            while (!q.empty()) {
                const int c = q.front();
                q.pop_front();
                ++n;
                const int x = c % w_, y = c / w_;
                for (int k = 0; k < 4; ++k) {
                    const int m = index(x + dx[k], y + dy[k]);
                    if (m < 0 || label_[m] >= 0 || !passable(m)) continue;
                    label_[m] = id;
                    q.push_back(m);
                }
            }
            sizes.push_back(n);
        }
        if (!spawns_.empty()) {
            const int s0 = startCell(spawns_[0]);
            main_ = s0 >= 0 ? label_[s0] : -1;
            for (const auto& p : spawns_) {
                const int c = startCell(p);
                if (c < 0 || label_[c] != main_) spawnsConnected_ = false;
            }
        } else {
            for (int id = 0; id < static_cast<int>(sizes.size()); ++id)
                if (main_ < 0 || sizes[id] > sizes[main_]) main_ = id;
        }
    }

    // A cell a building window may cover.
    bool cellOk(int x, int y) const {
        const int m = clampInt(s_.edgeMargin, 0, 1000);
        if (y < m || y > h_ - 1 - m) return false;
        if (!wrap_ && (x < m || x > w_ - 1 - m)) return false;
        const int i = index(x, y);
        if (i < 0) return false;
        if (ct_[i] >= 32 || !(kBuildable & (1u << ct_[i]))) return false;
        if (blocked_ && blocked_[i]) return false;
        if (main_ < 0 || label_[i] != main_) return false;
        const double clr = std::max(0.0, s_.spawnClearance);
        const long long c2 = static_cast<long long>(std::floor(clr * clr));
        for (const auto& p : spawns_)
            if (dist2(x, y, p.first, p.second) <= c2) return false;
        return true;
    }

    // Left column of the 4x3 window for side bit b of a site at x.
    static int windowLeft(int x, int b) { return b == 0 ? x - 2 : x - 1; }

    void computeBase() {
        const size_t n = static_cast<size_t>(w_) * h_;
        std::vector<uint8_t> ok(n, 0);
        for (int y = 0; y < h_; ++y)
            for (int x = 0; x < w_; ++x) ok[static_cast<size_t>(y) * w_ + x] = cellOk(x, y) ? 1 : 0;
        auto okAt = [&](int x, int y) {
            const int i = index(x, y);
            return i >= 0 && ok[i] != 0;
        };
        for (auto& b : base_) b.assign(n, 0);
        used_.assign(n, 0);
        for (int y = 0; y < h_; ++y)
            for (int x = 0; x < w_; ++x) {
                const size_t c = static_cast<size_t>(y) * w_ + x;
                for (int b = 0; b < 2; ++b) {
                    bool all = true;
                    const int x0 = windowLeft(x, b);
                    for (int yy = y - 1; yy <= y + 1 && all; ++yy)
                        for (int xx = x0; xx < x0 + 4 && all; ++xx) all = okAt(xx, yy);
                    if (!all) continue;
                    // The building's two cells (middle row, window columns 1 and 2) hold the site.
                    for (int g = 0; g < 3; ++g)
                        if (groundOk(g, index(x0 + 1, y)) && groundOk(g, index(x0 + 2, y)))
                            base_[g][c] |= static_cast<uint8_t>(1u << b);
                }
                for (int g = 0; g < 3; ++g)
                    if (base_[g][c]) cand_[g].push_back(static_cast<int>(c));
            }
    }

    // The ground rule of a group for one building cell (see the top of the file).
    bool groundOk(int group, int i) const {
        if (!grounds_ || group == kOre) return true;
        const unsigned g = grounds_[i];
        if (!g) return false;   // unknown ground
        if (group == kVents) return (g & ~unsigned(OM_RESOURCE_GROUND_ROCK | OM_RESOURCE_GROUND_LAVA_ROCK)) == 0;
        return (g & unsigned(OM_RESOURCE_GROUND_SAND)) == 0;
    }

    // Sides still free at cell c for the group (base sides whose window holds no other site).
    int freeSides(int c, int group) const {
        const int x = c % w_, y = c / w_;
        int bits = 0;
        for (int b = 0; b < 2; ++b) {
            if (!(base_[group][c] & (1u << b))) continue;
            bool free = true;
            const int x0 = windowLeft(x, b);
            for (int yy = y - 1; yy <= y + 1 && free; ++yy)
                for (int xx = x0; xx < x0 + 4 && free; ++xx) free = !used_[index(xx, yy)];
            if (free) bits |= 1 << b;
        }
        return bits;
    }

    // Squared distance to the nearest site of the group, or -1 if there is none.
    long long nearestSame(int c, int group) const {
        long long best = -1;
        const int x = c % w_, y = c / w_;
        for (const auto& r : sites_) {
            if (groupOf(r.kind) != group) continue;
            const long long d = dist2(x, y, r.x, r.y);
            if (best < 0 || d < best) best = d;
        }
        return best;
    }

    bool valid(int c, int kind) const {
        if (!freeSides(c, groupOf(kind))) return false;
        const double sp = std::max(0.0, s_.spacing[groupOf(kind)]);
        const long long sp2 = static_cast<long long>(std::ceil(sp * sp));
        const long long d = nearestSame(c, groupOf(kind));
        return d < 0 || d >= sp2;
    }

    // field: index of the field the site joins, -1 = none (fair sites), -2 = starts a new field.
    void put(int c, int kind, int spawn, int field) {
        if (field == -2) {
            field = static_cast<int>(fieldSize_.size());
            fieldSize_.push_back(0);
        }
        if (field >= 0) ++fieldSize_[static_cast<size_t>(field)];
        field_.push_back(field);
        om_resource r{};
        r.kind = kind;
        r.x = c % w_;
        r.y = c / w_;
        r.sides = freeSides(c, groupOf(kind));
        r.spawn = spawn;
        r.yield = -1;
        r.variant = -1;
        if (kind == OM_RESOURCE_COMMON_ORE || kind == OM_RESOURCE_RARE_ORE) {
            if (s_.yieldByMission < 0.5) {
                const double q = std::min(1.0, std::max(0.0, s_.richness));
                const double u = rng_.uniform();
                const double p3 = q * q, p1 = (1 - q) * (1 - q);
                r.yield = u < p3 ? 0 : (u < p3 + p1 ? 2 : 1);
                r.variant = static_cast<int32_t>(rng_.integers(0, 3));
            }
        }
        for (int b = 0; b < 2; ++b) {
            if (!(r.sides & (1 << b))) continue;
            const int x0 = windowLeft(r.x, b);
            for (int yy = r.y - 1; yy <= r.y + 1; ++yy)
                for (int xx = x0; xx < x0 + 4; ++xx) used_[index(xx, yy)] = 1;
        }
        sites_.push_back(r);
    }

    bool placeOne(int kind) {
        const int g = groupOf(kind);
        const std::vector<int>& cand = cand_[g];
        if (cand.empty()) return false;
        const double cl = std::min(1.0, std::max(0.0, s_.cluster[g]));
        const int64_t n = static_cast<int64_t>(cand.size());
        // Cluster: next to a random site of the same group whose field is not
        // full yet (fair sites start no field, so fields form all over the map).
        const int maxField = 2 + clampInt(cl * 6, 0, 6);
        std::vector<int> same;
        for (size_t i = 0; i < sites_.size(); ++i)
            if (groupOf(sites_[i].kind) == g && field_[i] >= 0 && fieldSize_[static_cast<size_t>(field_[i])] < maxField)
                same.push_back(static_cast<int>(i));
        if (!same.empty() && rng_.uniform() < cl) {
            const size_t ai = static_cast<size_t>(same[static_cast<size_t>(rng_.integers(0, static_cast<int64_t>(same.size())))]);
            const om_resource& a = sites_[ai];
            const int af = field_[ai];
            const int R = clampInt(std::max(0.0, s_.spacing[g]) + 6, 2, 1000);
            for (int t = 0; t < 40; ++t) {
                const int dx = static_cast<int>(rng_.integers(-R, R + 1));
                const int dy = static_cast<int>(rng_.integers(-R, R + 1));
                if (dx * dx + dy * dy > R * R) continue;
                const int c = index(a.x + dx, a.y + dy);
                if (c < 0 || !base_[g][c] || !valid(c, kind)) continue;
                put(c, kind, -1, af);
                return true;
            }
        }
        // Spread: best of k valid random candidates by distance to the group.
        const int k = 1 + clampInt((1 - cl) * 5, 0, 5);
        int best = -1, found = 0;
        long long bestD = -2;
        for (int t = 0; t < 200 && found < k; ++t) {
            const int c = cand[static_cast<size_t>(rng_.integers(0, n))];
            if (!valid(c, kind)) continue;
            ++found;
            long long d = nearestSame(c, g);
            if (d < 0) d = (1LL << 62);
            if (d > bestD) { bestD = d; best = c; }
        }
        if (best < 0) {
            // Crowded: scan all candidates from a random start, take the first that fits.
            const int64_t s = rng_.integers(0, n);
            for (int64_t i = 0; i < n && best < 0; ++i) {
                const int c = cand[static_cast<size_t>((s + i) % n)];
                if (valid(c, kind)) best = c;
            }
        }
        if (best < 0) return false;
        put(best, kind, -1, -2);
        return true;
    }

    void placeFair() {
        const int ns = static_cast<int>(spawns_.size());
        const double clr = std::max(0.0, s_.spawnClearance);
        const int reach = s_.fairReach < 0 ? clampInt(2.5 * clr + 10, 1, 1 << 20) : clampInt(s_.fairReach, 1, 1 << 20);
        const int nearest = s_.fairMin < 0 ? clampInt(clr + 4, 0, 1 << 20) : clampInt(s_.fairMin, 0, 1 << 20);
        // Per spawn: candidates within reach (and not too near, so the start
        // keeps its room) and strictly closer to it than to any other spawn.
        std::vector<std::vector<int>> own(static_cast<size_t>(ns));
        for (int c : cand_[kOre]) {   // every buildable window; valid() checks the kind's ground
            for (int s = 0; s < ns; ++s) {
                const int d = dist_[s][c];
                if (d < nearest || d > reach) continue;
                bool closest = true;
                for (int o = 0; o < ns && closest; ++o)
                    if (o != s && dist_[o][c] >= 0 && dist_[o][c] <= d) closest = false;
                if (closest) own[static_cast<size_t>(s)].push_back(c);
            }
        }
        int rounds = 0;
        for (int k = 0; k < 4; ++k) rounds = std::max(rounds, clampInt(s_.fairN[k], 0, 1000));
        static const int order[4] = {OM_RESOURCE_COMMON_ORE, OM_RESOURCE_RARE_ORE, OM_RESOURCE_MAGMA_VENT,
                                     OM_RESOURCE_FUMAROLE};
        for (int j = 0; j < rounds; ++j)
            for (int kind : order) {
                if (j >= clampInt(s_.fairN[kind], 0, 1000)) continue;
                for (int s = 0; s < ns; ++s) {
                    // Nearest by driving distance, with a little jitter so the
                    // beacons do not all hug the free circle's rim.
                    int best = -1;
                    double bestScore = 0;
                    for (int c : own[static_cast<size_t>(s)]) {
                        if (!valid(c, kind)) continue;
                        const double score = dist_[s][c] + 4.0 * rng_.uniform();
                        if (best < 0 || score < bestScore) { best = c; bestScore = score; }
                    }
                    if (best < 0) { ++fairMissing_; continue; }
                    put(best, kind, s, -1);
                }
            }
        // Fair spread: nearest own beacon per spawn.
        int lo = -1, hi = -1;
        for (int s = 0; s < ns; ++s) {
            int m = -1;
            for (const auto& r : sites_)
                if (r.spawn == s && groupOf(r.kind) == kOre) {
                    const int d = dist_[s][r.y * w_ + r.x];
                    if (m < 0 || d < m) m = d;
                }
            if (m < 0) continue;
            lo = lo < 0 ? m : std::min(lo, m);
            hi = std::max(hi, m);
        }
        fairSpread_ = lo < 0 ? -1 : hi - lo;
    }
};

}  // namespace

struct om_resource_settings {
    Settings s;
};

struct om_resources {
    std::vector<om_resource> sites;
    int wanted[4] = {0, 0, 0, 0};
    int placed[4] = {0, 0, 0, 0};
    bool spawnsConnected = true;
    int fairMissing = 0;
    double fairSpread = -1;
};

namespace {

// Ground bit of a profile ground id (om_resource_ground), 0 for others.
uint8_t groundBit(const std::string& id) {
    if (id == "mud") return OM_RESOURCE_GROUND_MUD;
    if (id == "roc") return OM_RESOURCE_GROUND_ROCK;
    if (id == "san") return OM_RESOURCE_GROUND_SAND;
    if (id == "lav") return OM_RESOURCE_GROUND_LAVA_ROCK;
    if (id == "veg") return OM_RESOURCE_GROUND_VEGETATION;
    if (id == "sno") return OM_RESOURCE_GROUND_SNOW;
    return 0;
}

// Ground bits per (tileset, image) of a profile (om_resource_tile_grounds):
// fill and decoration tiles their ground, transition tiles both grounds,
// cliff tiles their family; other tiles of a known tileset every ground that
// tileset holds; tiles of unknown tilesets 0.
class TileGrounds {
public:
    explicit TileGrounds(const om::Profile& p) : p_(p), tileset_(p.tilesets.size(), 0) {
        auto bitOf = [&](int g) {
            return g >= 0 && g < static_cast<int>(p.grounds.size()) ? groundBit(p.grounds[static_cast<size_t>(g)].id) : uint8_t(0);
        };
        for (const om::ProfileTile& t : p.tiles) {
            uint8_t b = bitOf(t.ground);
            if (t.role == om::TileRole::Transition) b = static_cast<uint8_t>(b | bitOf(t.groundB));
            if (t.tileset >= 0 && t.tileset < static_cast<int>(tileset_.size())) tileset_[static_cast<size_t>(t.tileset)] |= b;
        }
        for (const om::CliffTile& c : p.cliffs.tiles) {
            const uint8_t b = c.family >= 0 && c.family < static_cast<int>(p.cliffs.families.size())
                                  ? groundBit(p.cliffs.families[static_cast<size_t>(c.family)].id) : uint8_t(0);
            cliff_.emplace(key(c.tileset, c.image), b);
            if (c.tileset >= 0 && c.tileset < static_cast<int>(tileset_.size())) tileset_[static_cast<size_t>(c.tileset)] |= b;
        }
    }

    uint8_t of(int tileset, int image) const {
        if (tileset < 0 || tileset >= static_cast<int>(tileset_.size())) return 0;
        const int t = p_.findTile(tileset, image);
        if (t >= 0) {
            const om::ProfileTile& pt = p_.tiles[static_cast<size_t>(t)];
            uint8_t b = bit(pt.ground);
            if (pt.role == om::TileRole::Transition) b = static_cast<uint8_t>(b | bit(pt.groundB));
            return b;
        }
        const auto it = cliff_.find(key(tileset, image));
        if (it != cliff_.end()) return it->second;
        return tileset_[static_cast<size_t>(tileset)];
    }

    uint8_t ofName(const char* tileset, int image) const {
        std::string n = tileset ? tileset : "";
        for (char& ch : n) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return of(p_.findTileset(n), image);
    }

private:
    const om::Profile& p_;
    std::vector<uint8_t> tileset_;
    std::unordered_map<uint64_t, uint8_t> cliff_;

    static uint64_t key(int ts, int img) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(ts)) << 32) | static_cast<uint32_t>(img);
    }
    uint8_t bit(int g) const {
        return g >= 0 && g < static_cast<int>(p_.grounds.size()) ? groundBit(p_.grounds[static_cast<size_t>(g)].id) : uint8_t(0);
    }
};

om_resources* place(int32_t width, int32_t height, const uint8_t* cellTypes, const uint8_t* blocked,
                    const uint8_t* grounds, std::vector<std::pair<int, int>> spawns, const Settings& s, char* err,
                    size_t errSize) {
    om::setError(err, errSize, "");
    if (width <= 0 || height <= 0 || !cellTypes) {
        om::setError(err, errSize, "bad map: size or cell types missing");
        return nullptr;
    }
    try {
        Placer p(width, height, cellTypes, blocked, grounds, std::move(spawns), s);
        p.run();
        auto* r = new om_resources{};
        r->sites = std::move(p.sites_);
        for (int k = 0; k < 4; ++k) r->wanted[k] = p.wanted_[k];
        for (const auto& x : r->sites) ++r->placed[x.kind];
        r->spawnsConnected = p.spawnsConnected_;
        r->fairMissing = p.fairMissing_;
        r->fairSpread = p.fairSpread_;
        return r;
    } catch (const std::exception& e) {
        om::setError(err, errSize, e.what());
    } catch (...) {
        om::setError(err, errSize, "unknown error");
    }
    return nullptr;
}

}  // namespace

extern "C" {

OM_API om_resource_settings* OM_CALL om_resource_settings_create(void) {
    try {
        return new om_resource_settings{};
    } catch (...) {
        return nullptr;
    }
}

OM_API void OM_CALL om_resource_settings_free(om_resource_settings* settings) { delete settings; }

OM_API int OM_CALL om_resource_set(om_resource_settings* settings, const char* key, double value) {
    if (!settings) return -1;
    double* f = settingField(settings->s, key);
    if (!f) return -1;
    *f = value;
    return 0;
}

OM_API double OM_CALL om_resource_get(const om_resource_settings* settings, const char* key) {
    if (!settings) return 0;
    const double* f = settingField(const_cast<Settings&>(settings->s), key);
    return f ? *f : 0;
}

OM_API void OM_CALL om_resource_set_seed(om_resource_settings* settings, uint64_t seed) {
    if (settings) settings->s.seed = seed;
}

OM_API int OM_CALL om_resource_tile_grounds(const om_profile* profile, const om_mapping* mappings,
                                            int32_t mapping_count, uint8_t* out) {
    if (!profile || !mappings || !out || mapping_count <= 0) return 0;
    try {
        const TileGrounds tg(profile->profile);
        for (int32_t i = 0; i < mapping_count; ++i) out[i] = tg.ofName(mappings[i].tileset, mappings[i].image);
        return mapping_count;
    } catch (...) {
        return 0;
    }
}

OM_API om_resources* OM_CALL om_resources_place(int32_t width, int32_t height, const uint8_t* cell_types,
                                                const uint8_t* blocked, const uint8_t* grounds,
                                                const int32_t* spawns_xy,
                                                int32_t spawn_count, const om_resource_settings* settings,
                                                char* err, size_t err_size) {
    std::vector<std::pair<int, int>> spawns;
    if (spawns_xy)
        for (int i = 0; i < spawn_count; ++i) spawns.emplace_back(spawns_xy[2 * i], spawns_xy[2 * i + 1]);
    return place(width, height, cell_types, blocked, grounds, std::move(spawns), settings ? settings->s : Settings{},
                 err, err_size);
}

OM_API om_resources* OM_CALL om_mapgen_place_resources(const om_profile* profile, const om_mapgen_result* map,
                                                       const om_resource_settings* settings, char* err,
                                                       size_t err_size) {
    if (!map || map->result.cells.w <= 0) {
        om::setError(err, err_size, "no map (a sketch-only result has no cells)");
        return nullptr;
    }
    const auto& res = map->result;
    const int w = res.cells.w, h = res.cells.h;
    std::vector<uint8_t> blocked(static_cast<size_t>(w) * h, 0);
    for (const auto& zone : res.lavaZones)
        for (const auto& pt : zone)
            if (pt.first >= 0 && pt.second >= 0 && pt.first < w && pt.second < h)
                blocked[static_cast<size_t>(pt.second) * w + pt.first] = 1;
    for (const auto& v : res.volcanoes)
        for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx) {
                const int x = v.first + dx, y = v.second + dy;
                if (x >= 0 && y >= 0 && x < w && y < h) blocked[static_cast<size_t>(y) * w + x] = 1;
            }
    // Ground per cell from its tile (mapping indices into the profile's standard mapping table).
    std::vector<uint8_t> grounds;
    if (profile) {
        grounds.assign(static_cast<size_t>(w) * h, 0);
        try {
            const om::Profile& pr = profile->profile;
            const TileGrounds tg(pr);
            std::vector<uint8_t> perMapping(pr.standardMapping.size());
            for (size_t i = 0; i < perMapping.size(); ++i)
                perMapping[i] = tg.of(pr.standardMapping[i].first, pr.standardMapping[i].second);
            for (size_t i = 0; i < grounds.size() && i < res.tiles.v.size(); ++i) {
                const int t = res.tiles.v[i];
                if (t >= 0 && t < static_cast<int>(perMapping.size())) grounds[i] = perMapping[static_cast<size_t>(t)];
            }
        } catch (const std::exception& e) {
            om::setError(err, err_size, e.what());
            return nullptr;
        }
    }
    std::vector<std::pair<int, int>> spawns(res.spawns.begin(), res.spawns.end());
    return place(w, h, res.cells.v.data(), blocked.data(), profile ? grounds.data() : nullptr, std::move(spawns),
                 settings ? settings->s : Settings{}, err, err_size);
}

OM_API void OM_CALL om_resources_free(om_resources* resources) { delete resources; }

OM_API int OM_CALL om_resources_count(const om_resources* resources) {
    return resources ? static_cast<int>(resources->sites.size()) : 0;
}

OM_API int OM_CALL om_resources_get(const om_resources* resources, int index, om_resource* out) {
    if (!resources || index < 0 || index >= static_cast<int>(resources->sites.size())) return 0;
    if (out) *out = resources->sites[static_cast<size_t>(index)];
    return 1;
}

OM_API double OM_CALL om_resources_stat(const om_resources* resources, const char* key) {
    if (!resources || !key) return 0;
    const std::string k = key;
    static const char* names[4] = {"common", "rare", "vents", "fumaroles"};
    for (int i = 0; i < 4; ++i) {
        if (k == std::string("wanted_") + names[i]) return resources->wanted[i];
        if (k == std::string("placed_") + names[i]) return resources->placed[i];
    }
    if (k == "missing") {
        int m = 0;
        for (int i = 0; i < 4; ++i) m += std::max(0, resources->wanted[i] - resources->placed[i]);
        return m;
    }
    if (k == "spawns_connected") return resources->spawnsConnected ? 1 : 0;
    if (k == "fair_missing") return resources->fairMissing;
    if (k == "fair_spread") return resources->fairSpread;
    return 0;
}

}  // extern "C"

// Passability, spawn points and connectivity (Python: mapgen_wege.py).
//
// Ported from fefi-byte's op2-codegen-editor (MIT, see THIRD-PARTY-NOTICES.md).
#include "mapgen.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace om::gen {

namespace {

// Cell types (0..31) vehicles can cross: the fast, medium and slow speed
// classes of celltypes.SPEED_CLASS (Python: PASSABLE_CLASSES).
//   fast:   0 FAST_PASSIBLE_1, 7 FAST_PASSIBLE_2, 21 DOZED_AREA, 26 TUBE_0
//   medium: 4 MEDIUM_PASSIBLE_1, 5 MEDIUM_PASSIBLE_2
//   slow:   2 SLOW_PASSIBLE_1, 3 SLOW_PASSIBLE_2, 22 RUBBLE
// Everything else (impassable, cliffs, vents, walls, unknown) blocks.
constexpr uint32_t kPassableBits = (1u << 0) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) |
                                   (1u << 7) | (1u << 21) | (1u << 22) | (1u << 26);

bool passableType(uint8_t cellType) {
    return cellType < 32 && ((kPassableBits >> cellType) & 1u);
}

const int kDirs4[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

}  // namespace

// _passable_mask
Mask passableMask(const Grid<uint8_t>& cellTypes) {
    Mask m(cellTypes.w, cellTypes.h);
    for (size_t i = 0; i < m.v.size(); ++i) m.v[i] = passableType(cellTypes.v[i]) ? 1 : 0;
    return m;
}

// _clearance: summed-area table over the mask; cells off the map count as blocked.
Floats clearance(const Mask& passable, int radius) {
    const int w = passable.w, h = passable.h;
    const int size = 2 * radius + 1;
    // integral(x, y) = number of set cells in [0, x) x [0, y) of the zero-padded mask,
    // stored with the padding offset so I(px, py) uses padded coordinates.
    const int pw = w + 2 * radius, ph = h + 2 * radius;
    std::vector<int> integral(size_t(pw + 1) * (ph + 1), 0);
    auto I = [&](int x, int y) -> int& { return integral[size_t(y) * (pw + 1) + x]; };
    for (int y = 1; y <= ph; ++y) {
        int row = 0;
        for (int x = 1; x <= pw; ++x) {
            const int mx = x - 1 - radius, my = y - 1 - radius;
            row += passable.get(mx, my, 0) ? 1 : 0;
            I(x, y) = I(x, y - 1) + row;
        }
    }
    Floats out(w, h);
    const double area = double(size) * size;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const int total = I(x + size, y + size) - I(x + size, y) - I(x, y + size) + I(x, y);
            out.at(x, y) = total / area;
        }
    return out;
}

// _groesstes_gebiet: the first-found largest 4-connected area.
Mask largestArea(const Mask& m) {
    if (!m.any()) return m;
    const int w = m.w, h = m.h;
    std::vector<int> label(m.v.size(), 0);
    int next = 1, best = 0, bestSize = 0;
    std::vector<Point> stack;
    for (int sy = 0; sy < h; ++sy) {
        for (int sx = 0; sx < w; ++sx) {
            if (!m.at(sx, sy) || label[size_t(sy) * w + sx]) continue;
            const int id = next++;
            label[size_t(sy) * w + sx] = id;
            stack.assign(1, Point(sx, sy));
            int size = 0;
            while (!stack.empty()) {
                const auto [x, y] = stack.back();
                stack.pop_back();
                ++size;
                for (const auto& d : kDirs4) {
                    const int nx = x + d[0], ny = y + d[1];
                    if (m.inside(nx, ny) && m.at(nx, ny) && !label[size_t(ny) * w + nx]) {
                        label[size_t(ny) * w + nx] = id;
                        stack.push_back({nx, ny});
                    }
                }
            }
            if (size > bestSize) {   // strict: ties keep the earlier area, like np.argmax
                bestSize = size;
                best = id;
            }
        }
    }
    Mask out(w, h);
    for (size_t i = 0; i < out.v.size(); ++i) out.v[i] = label[i] == best ? 1 : 0;
    return out;
}

// Spawn points (om_mapgen "spawn_layout"):
//   0 spread  - farthest-point sets that keep away from the map edge as well (an edge
//               counts double, so a start is at least half the player spacing from it),
//               several tries, the best by spacing and equal surroundings
//   1 ring    - evenly on an ellipse around the middle, each snapped to the nearest free cell
//   2 classic - the original farthest-point picking (starts tend to hug the edges)
// With symmetry the starts are picked in the base half/quarter and mirrored; the mirror
// images count for the spacing (spread), so mirrored starts do not crowd the middle lines.
namespace {

std::vector<Point> mirrorImages(Point p, Sym s, int w, int h) {
    const int x = p.first, y = p.second;
    switch (s) {
    case Sym::MirrorX: return {{w - 1 - x, y}};
    case Sym::MirrorY: return {{x, h - 1 - y}};
    case Sym::Rot180: return {{w - 1 - x, h - 1 - y}};
    case Sym::Quad: return {{w - 1 - x, y}, {x, h - 1 - y}, {w - 1 - x, h - 1 - y}};
    case Sym::None: break;
    }
    return {};
}

int64_t dist2(Point a, Point b) {
    const int64_t dx = a.first - b.first, dy = a.second - b.second;
    return dx * dx + dy * dy;
}

// _pick_spawns of the Python generator, unchanged (spawn_layout 2).
std::vector<Point> pickSpawnsClassic(const Grid<uint8_t>& cellTypes, int count, int clearance_, Sym s, Rng& rng) {
    if (count <= 0) return {};
    if (clearance_ < 0) clearance_ = 0;
    const Mask mask = largestArea(passableMask(cellTypes));
    const Floats clear = clearance(mask, clearance_);
    const int w = mask.w, h = mask.h;
    const int margin = clearance_ + 2;

    const bool halfX = s == Sym::MirrorX || s == Sym::Rot180 || s == Sym::Quad;
    const bool halfY = s == Sym::MirrorY || s == Sym::Quad;
    std::vector<Point> cand;
    for (int y = margin; y < h - margin; ++y) {
        if (halfY && y >= h / 2) break;
        for (int x = margin; x < w - margin; ++x) {
            if (halfX && x >= w / 2) break;
            if (clear.at(x, y) >= 0.995) cand.push_back({x, y});
        }
    }
    if (cand.empty()) return {};

    std::vector<Point> picked;
    picked.push_back(cand[size_t(rng.integers(0, int64_t(cand.size())))]);
    const int perMirror = 1 + static_cast<int>(mirrorImages(picked[0], s, w, h).size());
    const int needed = std::max(1, (count + perMirror - 1) / perMirror);
    std::vector<int64_t> dist(cand.size(), std::numeric_limits<int64_t>::max());
    while (static_cast<int>(picked.size()) < needed) {
        const Point& last = picked.back();
        size_t best = 0;
        for (size_t i = 0; i < cand.size(); ++i) {
            dist[i] = std::min(dist[i], dist2(cand[i], last));
            if (dist[i] > dist[best]) best = i;
        }
        if (dist[best] == 0) break;
        picked.push_back(cand[best]);
    }

    std::vector<Point> spawns;
    for (const Point& p : picked) {
        spawns.push_back(p);
        for (const Point& q : mirrorImages(p, s, w, h)) spawns.push_back(q);
    }
    if (static_cast<int>(spawns.size()) > count) spawns.resize(size_t(count));
    return spawns;
}

}  // namespace

int spawnMargin(const Params& p) {
    const int clr = std::max(0, p.spawnClearance);
    const int autoMargin = std::max(clr + 2, std::min(p.width, p.height) / 12);
    return p.spawnMargin >= 0 ? std::max(clr + 2, p.spawnMargin) : autoMargin;
}

std::vector<Point> pickSpawns(const Grid<uint8_t>& cellTypes, const Params& p, Rng& rng) {
    const int count = p.spawns;
    if (count <= 0) return {};
    const Sym s = p.symmetry;
    if (p.spawnLayout == 2) return pickSpawnsClassic(cellTypes, count, p.spawnClearance, s, rng);

    const int clr = std::max(0, p.spawnClearance);
    const Mask mask = largestArea(passableMask(cellTypes));
    const Floats clear = clearance(mask, clr);
    const int w = mask.w, h = mask.h;
    const int margin = std::min(spawnMargin(p), std::min(w, h) / 2 - 1);
    // Surroundings for fairness: share of reachable ground in a wider square around the start.
    const Floats around = clearance(mask, std::max(12, 2 * clr));
    // Large maps: every second (third) cell is candidate enough and keeps the time down.
    const int step = std::max(w, h) > 512 ? 3 : std::max(w, h) > 256 ? 2 : 1;
    const bool ring = p.spawnLayout == 1;
    const bool halfX = !ring && (s == Sym::MirrorX || s == Sym::Rot180 || s == Sym::Quad);
    const bool halfY = !ring && (s == Sym::MirrorY || s == Sym::Quad);

    std::vector<Point> cand;
    for (int y = margin; y < h - margin; y += step) {
        if (halfY && y >= h / 2) break;
        for (int x = margin; x < w - margin; x += step) {
            if (halfX && x >= w / 2) break;
            if (clear.at(x, y) >= 0.995) cand.push_back({x, y});
        }
    }
    if (cand.empty()) return {};

    if (ring) {
        // Evenly on an ellipse around the middle; with n = 2 left and right, otherwise
        // turned by half a step so no start sits exactly on a middle line.
        const double cx = (w - 1) / 2.0, cy = (h - 1) / 2.0;
        const double rx = std::max(1.0, (w / 2.0 - margin) * 0.9), ry = std::max(1.0, (h / 2.0 - margin) * 0.9);
        const double pi = 3.14159265358979323846;
        const double phase = count == 2 ? 0.0 : pi + pi / count;
        std::vector<uint8_t> used(cand.size(), 0);
        std::vector<Point> spawns;
        for (int k = 0; k < count; ++k) {
            const double a = phase + 2.0 * pi * k / count;
            const double tx = cx + rx * std::cos(a), ty = cy + ry * std::sin(a);
            size_t best = cand.size();
            double bestD = std::numeric_limits<double>::max();
            for (size_t i = 0; i < cand.size(); ++i) {
                if (used[i]) continue;
                const double dx = cand[i].first - tx, dy = cand[i].second - ty;
                const double d = dx * dx + dy * dy;
                if (d < bestD) { bestD = d; best = i; }
            }
            if (best == cand.size()) break;
            used[best] = 1;
            spawns.push_back(cand[best]);
        }
        return spawns;
    }

    // --- spread
    const int images = 1 + static_cast<int>(mirrorImages(cand[0], s, w, h).size());
    const int needed = std::max(1, (count + images - 1) / images);
    // Distance of a cell to the map edge, counted double (squared).
    auto edge2 = [&](Point q) {
        const int64_t e = 2 * int64_t(std::min(std::min(q.first, q.second), std::min(w - 1 - q.first, h - 1 - q.second)));
        return e * e;
    };
    // Own spacing of a base candidate: to its mirror images and the edge.
    std::vector<int64_t> own(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        int64_t d = edge2(cand[i]);
        for (const Point& m : mirrorImages(cand[i], s, w, h)) d = std::min(d, dist2(cand[i], m));
        own[i] = d;
    }
    auto expand = [&](const std::vector<Point>& base) {
        std::vector<Point> all;
        for (const Point& q : base) {
            all.push_back(q);
            for (const Point& m : mirrorImages(q, s, w, h)) all.push_back(m);
        }
        if (static_cast<int>(all.size()) > count) all.resize(size_t(count));
        return all;
    };
    const double fair = std::clamp(p.spawnFairness, 0.0, 1.0);
    const int tries = needed <= 1 ? 1 : 24;
    std::vector<Point> best;
    double bestScore = -1.0;
    std::vector<int64_t> dist(cand.size());
    for (int t = 0; t < tries; ++t) {
        std::vector<Point> picked;
        // first start: random; for a single base start the one with the most room
        size_t first = size_t(rng.integers(0, int64_t(cand.size())));
        if (needed == 1) {
            first = 0;
            for (size_t i = 1; i < cand.size(); ++i) if (own[i] > own[first]) first = i;
        }
        picked.push_back(cand[first]);
        for (size_t i = 0; i < cand.size(); ++i) dist[i] = own[i];
        while (static_cast<int>(picked.size()) < needed) {
            const Point last = picked.back();
            std::vector<Point> lastAll{last};
            for (const Point& m : mirrorImages(last, s, w, h)) lastAll.push_back(m);
            size_t bi = 0;
            for (size_t i = 0; i < cand.size(); ++i) {
                for (const Point& q : lastAll) dist[i] = std::min(dist[i], dist2(cand[i], q));
                if (dist[i] > dist[bi]) bi = i;
            }
            if (dist[bi] == 0) break;
            picked.push_back(cand[bi]);
        }
        // score: smallest spacing (to each other, mirror images and the doubled edge) times
        // how equal the surroundings are
        const std::vector<Point> all = expand(picked);
        int64_t spacing = std::numeric_limits<int64_t>::max();
        double lo = 1.0, hi = 0.0;
        for (size_t i = 0; i < all.size(); ++i) {
            spacing = std::min(spacing, edge2(all[i]));
            for (size_t j = i + 1; j < all.size(); ++j) spacing = std::min(spacing, dist2(all[i], all[j]));
            const double a = around.at(all[i].first, all[i].second);
            lo = std::min(lo, a);
            hi = std::max(hi, a);
        }
        const double equal = hi > 0 ? lo / hi : 1.0;
        const double score = std::sqrt(double(spacing)) * ((1.0 - fair) + fair * equal);
        if (score > bestScore) { bestScore = score; best = all; }
    }
    return best;
}

// _connected: flood fill (4 neighbours) from the first spawn over passable cells.
bool connected(const Grid<uint8_t>& cellTypes, const std::vector<Point>& spawns) {
    if (spawns.size() < 2) return true;
    const Mask mask = passableMask(cellTypes);
    const int w = mask.w;
    std::vector<uint8_t> seen(mask.v.size(), 0);
    std::vector<Point> stack{spawns[0]};
    seen[size_t(spawns[0].second) * w + spawns[0].first] = 1;
    while (!stack.empty()) {
        const auto [x, y] = stack.back();
        stack.pop_back();
        for (const auto& d : kDirs4) {
            const int nx = x + d[0], ny = y + d[1];
            if (mask.inside(nx, ny) && mask.at(nx, ny) && !seen[size_t(ny) * w + nx]) {
                seen[size_t(ny) * w + nx] = 1;
                stack.push_back({nx, ny});
            }
        }
    }
    for (const Point& p : spawns)
        if (!seen[size_t(p.second) * w + p.first]) return false;
    return true;
}

}  // namespace om::gen

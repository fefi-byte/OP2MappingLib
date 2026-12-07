// Learned map generator, part 2: painting the tiles from the sketch and the
// finishing touches (Python: mapgen_netz._Maler, _Nacharbeit, karte).
// Ported from fefi-byte's op2-codegen-editor (MIT, see THIRD-PARTY-NOTICES.md).
#include "learned.hpp"
#include "timing.hpp"
#include "learned_extra.hpp"
#include "learned_blocked.hpp"
#include "canvas.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

namespace om::gen {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kWallBoost = 30.0;    // WAND_VERSTAERKUNG: sketch says wall -> prefer wall tiles
constexpr double kNorthBoost = 2.0;    // NORD_VERSTAERKUNG: north edges are one cell thick
constexpr double kNorthBoostShape = 6.0;   // with the large shape (its long cliffs need their north edges)
constexpr int kSand = 2;
constexpr int kImpassable1 = 6, kImpassable2 = 1;
constexpr int kBuildSquare = 7;

Rng stream(uint64_t seed, uint64_t k) { return Rng(seed * 0x9E3779B97F4A7C15ull ^ (0x6e65747a00000000ull + k)); }

inline bool isCliff(int ct) { return ct == 8 || ct == 9 || ct == 10; }
inline bool isNorth(int v) { return v == 6 || v == 7 || v == 8; }

const double kDirX[8] = {1, 0.70710678118654752440, 0, -0.70710678118654752440, -1, -0.70710678118654752440, 0, 0.70710678118654752440};
const double kDirY[8] = {0, 0.70710678118654752440, 1, 0.70710678118654752440, 0, -0.70710678118654752440, -1, -0.70710678118654752440};

int fallDirection(double tx, double ty) {
    int best = 0;
    double bv = -1e300;
    for (int r = 0; r < 8; ++r) {
        const double v = kDirX[r] * -ty + kDirY[r] * tx;
        if (v > bv) { bv = v; best = r; }
    }
    return best;
}

template <class T>
void shuffle(std::vector<T>& v, Rng& rng) {
    for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[size_t(rng.integers(0, int64_t(i)))]);
}

/// A rectangle [x0, x1) x [y0, y1) of the map; x1 < 0 means the whole map.
struct Rect {
    int x0 = 0, y0 = 0, x1 = -1, y1 = -1;
};

/// Gumbel(0, 1) draw.
double gumbel(Rng& rng) {
    double u = rng.uniform();
    if (u <= 0) u = 1e-300;
    return -nn::detLog(-nn::detLog(u));
}

/// _Maler: paints tiles after the sketch. Grid values are vocabulary indices;
/// V + 1 marks an open cell.
struct Painter {
    const LearnedModel& m;
    nn::Pool& pool;
    const ProgressFn& progress;
    double done = 0;
    int h, w, V, open;
    Grid<int32_t> sw, sb;     ///< sketch per cell (full resolution)
    nn::Act pos, sketchFeat;
    Mask nah, nord, must;
    double northBoost = kNorthBoost;
    double force = 1.0;       ///< kraft: extra pull towards wall tiles while closing gaps
    uint64_t seed;
    // From the map size only: spotChunk > 0 repairs spots in parallel (each
    // with its own random stream, see forSpots), 0 one after another; open
    // areas are filled in fillChunk-cell chunks, non-neighbouring chunks in
    // parallel, each with its own random stream (0 = the whole map at once).
    int spotChunk = 0, fillChunk = 0;
    int fillOverlap = 24;     ///< cells a fill chunk reaches into its neighbours
    /// Fill chunks painted at the same time, at most (memory: each holds a
    /// network window). 8 on 64-bit: a chunk uses a share of the threads only
    /// poorly (small network layers, serial sampling), so more chunks side by
    /// side scale better; 32-bit keeps 4 for its address space.
    int fillLive = sizeof(void*) >= 8 ? 8 : 4;
    /// Network rounds and window rim of a repaired spot (patch, close gaps);
    /// paintMap sets the rim by quality (fast 6, good 10).
    int spotRounds = tuneKnob("OM_Q_SPOT", 4), spotRim = 10;
    /// Draws per spot and step in mendWalls (oml#27): a cliff that has to end
    /// where the ground below it changes often needs a few draws before both
    /// pieces get their end tiles.
    int mendTries = tuneKnob("OM_Q_MEND", 6);
    uint64_t pieceKey = 0;    ///< counts the chunked calls, for their random streams
    // Lava rock (mapgen_netz_fels.Felsmaler): the plan per tile, the vocabulary's
    // rock/lava/seam tiles, the base patterns, and pair tables without a direct
    // rock|lava change.
    bool rock = false;
    Grid<int8_t> plan;
    std::vector<int8_t> vkind;
    std::vector<int> kindIdx[4], partIdx[5];
    std::vector<Mask> areas;
    std::vector<uint64_t> bRight, bLeft, bDown, bUp;
    const std::vector<uint64_t>* tRight;
    const std::vector<uint64_t>* tLeft;
    const std::vector<uint64_t>* tDown;
    const std::vector<uint64_t>* tUp;
    std::vector<int8_t> vfam;   ///< cliff family per vocabulary tile, -1 = no cliff tile

    Painter(const Profile& profile, const LearnedModel& model, const Sketch& sk, const Params& p, nn::Pool& pl,
            const ProgressFn& pr)
        : m(model), pool(pl), progress(pr), h(sk.wall.h * 2), w(sk.wall.w * 2), V(model.vocab), open(model.vocab + 1),
          seed(p.seed), tRight(&model.right), tLeft(&model.left), tDown(&model.down), tUp(&model.up) {
        cliffFamilies(profile);
        sw = Grid<int32_t>(w, h);
        sb = Grid<int32_t>(w, h);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                sw.at(x, y) = sk.wall.at(x / 2, y / 2);
                sb.at(x, y) = sk.ground.at(x / 2, y / 2);
            }
        pos = nn::borderPlanes(h, w, 12.f);
        sketchFeat = nn::Act(m.tiles.width, h, w);
        sketchFeaturesInto(0, 0, w, h);
        if (p.coherence > 0) northBoost = kNorthBoostShape;
        if (p.lavaRock > 0) setupRock(sk, stream(p.seed, 65));
        blockPairs();
        masks();
    }

    void setupRock(const Sketch& sk, Rng rng) {
        rock = true;
        plan = extra::cellPlan(sk.lava, sk.ground);
        vkind.resize(size_t(V));
        for (int i = 0; i < V; ++i) {
            vkind[size_t(i)] = extra::tileKind(m.vocabMapping[size_t(i)]);
            kindIdx[vkind[size_t(i)]].push_back(i);
            for (int n = 0; n < 5; ++n)
                if (m.vocabMapping[size_t(i)] >= extra::kPatterns[n].first &&
                    m.vocabMapping[size_t(i)] <= extra::kPatterns[n].last)
                    partIdx[n].push_back(i);
        }
        areas = extra::patternAreas(w, h, rng);
        // ohne_kante: no direct rock|lava pairs (the originals have 1 % of them).
        bRight = m.right; bLeft = m.left; bDown = m.down; bUp = m.up;
        const int W = m.words;
        auto clear = [&](std::vector<uint64_t>& t, int a, int b) { t[size_t(a) * W + size_t(b) / 64] &= ~(uint64_t(1) << (b % 64)); };
        for (int a : kindIdx[extra::kRock])
            for (int b : kindIdx[extra::kLava]) {
                clear(bRight, a, b); clear(bLeft, b, a); clear(bRight, b, a); clear(bLeft, a, b);
                clear(bDown, a, b); clear(bUp, b, a); clear(bDown, b, a); clear(bUp, a, b);
            }
        tRight = &bRight; tLeft = &bLeft; tDown = &bDown; tUp = &bUp;
    }

    /// The cliff family (profile "cliffs": mud, sand) of each vocabulary
    /// tile, -1 for tiles that are no cliff tile.
    void cliffFamilies(const Profile& profile) {
        vfam.assign(size_t(V), -1);
        std::map<std::pair<int, int>, int> fam;
        for (const CliffTile& t : profile.cliffs.tiles) fam[{t.tileset, t.image}] = t.family;
        for (int i = 0; i < V; ++i) {
            const size_t k = size_t(m.vocabMapping[size_t(i)]);
            if (k >= profile.standardMapping.size()) continue;
            const auto f = fam.find(profile.standardMapping[k]);
            if (f != fam.end()) vfam[size_t(i)] = int8_t(f->second);
        }
    }

    /// Takes the pairs of kBlockedPairs out of the tables (oml#18): cliff
    /// pairs the training maps hold only by a tiling slip. Also every pair of
    /// two cliff tiles of different families (oml#27): no cliff tiles join a
    /// mud cliff to a sand cliff, such a pair is a hard cut across the cliff
    /// along the tile edge. The training maps hold a few (the maps of the
    /// original game one edge in all 39), so the network could set them where
    /// the ground below a cliff changes; now the cliff has to end there (end
    /// tiles, or mendWalls drops the sketch wall at the change).
    void blockPairs() {
        if (tRight == &m.right) {
            bRight = m.right; bLeft = m.left; bDown = m.down; bUp = m.up;
            tRight = &bRight; tLeft = &bLeft; tDown = &bDown; tUp = &bUp;
        }
        const int W = m.words;
        auto clear = [&](std::vector<uint64_t>& t, int a, int b) { t[size_t(a) * W + size_t(b) / 64] &= ~(uint64_t(1) << (b % 64)); };
        std::vector<std::vector<int>> of(m.mapCell.size());
        for (int i = 0; i < V; ++i)
            if (size_t(m.vocabMapping[size_t(i)]) < of.size()) of[size_t(m.vocabMapping[size_t(i)])].push_back(i);
        for (const auto& q : kBlockedPairs) {
            if (size_t(q[1]) >= of.size() || size_t(q[2]) >= of.size()) continue;
            for (int a : of[size_t(q[1])])
                for (int b : of[size_t(q[2])]) {
                    if (q[0]) { clear(bDown, a, b); clear(bUp, b, a); }
                    else { clear(bRight, a, b); clear(bLeft, b, a); }
                }
        }
        std::vector<std::vector<int>> famIdx;
        for (int i = 0; i < V; ++i) {
            const int f = vfam[size_t(i)];
            if (f < 0) continue;
            if (size_t(f) >= famIdx.size()) famIdx.resize(size_t(f) + 1);
            famIdx[size_t(f)].push_back(i);
        }
        for (size_t f = 0; f < famIdx.size(); ++f)
            for (size_t g = 0; g < famIdx.size(); ++g)
                if (f != g)
                    for (int a : famIdx[f])
                        for (int b : famIdx[g]) {
                            clear(bRight, a, b); clear(bLeft, b, a);
                            clear(bDown, a, b); clear(bUp, b, a);
                        }
    }

    bool seenRight(int a, int b) const { return ((*tRight)[size_t(a) * m.words + b / 64] >> (b % 64)) & 1; }
    bool seenDown(int a, int b) const { return ((*tDown)[size_t(a) * m.words + b / 64] >> (b % 64)) & 1; }

    void check() const {
        if (progress && !progress(done)) throw Cancelled();
    }

    void masks() {
        Mask any(w, h);
        nord = Mask(w, h);
        must = Mask(w, h);
        for (size_t i = 0; i < sw.v.size(); ++i) {
            any.v[i] = sw.v[i] > 0;
            nord.v[i] = isNorth(sw.v[i]);
            must.v[i] = any.v[i] && !nord.v[i];
        }
        nah = dilate4(any, 3);
    }

    /// The tile network's sketch features of the cells [x0, x1) x [y0, y1),
    /// computed in tiles with a margin (each value depends on the sketch
    /// within 2 cells only, and comes out the same on any window), so large
    /// areas need no network pass over all of them at once.
    void sketchFeaturesInto(int x0, int y0, int x1, int y1) { sketchFeaturesInto(x0, y0, x1, y1, pool); }
    void sketchFeaturesInto(int x0, int y0, int x1, int y1, nn::Pool& pl) {
        constexpr int T = 128, R = 4;
        std::vector<int32_t> a, b;
        for (int ty = y0; ty < y1; ty += T)
            for (int tx = x0; tx < x1; tx += T) {
                const int ox1 = std::min(x1, tx + T), oy1 = std::min(y1, ty + T);
                const int cx0 = std::max(0, tx - R), cy0 = std::max(0, ty - R);
                const int cx1 = std::min(w, ox1 + R), cy1 = std::min(h, oy1 + R);
                const int cw = cx1 - cx0, ch = cy1 - cy0;
                a.resize(size_t(cw) * ch);
                b.resize(size_t(cw) * ch);
                for (int y = 0; y < ch; ++y)
                    for (int x = 0; x < cw; ++x) {
                        a[size_t(y) * cw + x] = sw.at(cx0 + x, cy0 + y);
                        b[size_t(y) * cw + x] = sb.at(cx0 + x, cy0 + y);
                    }
                const nn::Act f = m.tiles.sketchFeatures(ch, cw, a.data(), b.data(), pl);
                pl.run(f.c, [&](int c) {
                    for (int y = ty; y < oy1; ++y)
                        std::memcpy(sketchFeat.ch(c) + size_t(y) * w + tx, f.ch(c) + size_t(y - cy0) * cw + (tx - cx0),
                                    sizeof(float) * size_t(ox1 - tx));
                });
            }
    }

    /// The sketch changed at the cells of `changed` (all inside [x0, x1] x
    /// [y0, y1]): recompute the features within 2 cells of them, by 64-cell
    /// blocks that hold such a cell.
    void sketchChanged(int x0, int y0, int x1, int y1, const Mask& changed) {
        timing::Scope tm("net: sketch features");
        constexpr int B = 64;
        const int ax0 = std::max(0, x0 - 2), ay0 = std::max(0, y0 - 2);
        const int ax1 = std::min(w, x1 + 3), ay1 = std::min(h, y1 + 3);
        for (int by = ay0 / B * B; by < ay1; by += B)
            for (int bx = ax0 / B * B; bx < ax1; bx += B) {
                const int ox0 = std::max(ax0, bx), oy0 = std::max(ay0, by);
                const int ox1 = std::min(ax1, bx + B), oy1 = std::min(ay1, by + B);
                bool any = false;
                for (int y = std::max(0, oy0 - 2); y < std::min(h, oy1 + 2) && !any; ++y)
                    for (int x = std::max(0, ox0 - 2); x < std::min(w, ox1 + 2) && !any; ++x) any = changed.at(x, y);
                if (any) sketchFeaturesInto(ox0, oy0, ox1, oy1);
            }
    }

    /// The window around the cells (rounded to multiples of 4) and the network's features there.
    struct Window {
        int x0, y0, ww, wh;
        nn::Act feat;
    };
    Window window(const Grid<int32_t>& g, const std::vector<int>& cells, int rim, nn::Pool& pl) const {
        int miny = h, minx = w, maxy = -1, maxx = -1;
        for (int c : cells) {
            miny = std::min(miny, c / w);
            maxy = std::max(maxy, c / w);
            minx = std::min(minx, c % w);
            maxx = std::max(maxx, c % w);
        }
        Window win;
        win.y0 = std::max(miny - rim, 0) / 4 * 4;
        win.x0 = std::max(minx - rim, 0) / 4 * 4;
        const int y1 = std::min(h, (maxy + 1 + rim + 3) / 4 * 4), x1 = std::min(w, (maxx + 1 + rim + 3) / 4 * 4);
        win.wh = y1 - win.y0;
        win.ww = x1 - win.x0;
        std::vector<int32_t> t(size_t(win.ww) * win.wh);
        nn::Act p(4, win.wh, win.ww), s(sketchFeat.c, win.wh, win.ww);
        for (int y = 0; y < win.wh; ++y)
            for (int x = 0; x < win.ww; ++x) {
                const size_t src = size_t(win.y0 + y) * w + (win.x0 + x), dst = size_t(y) * win.ww + x;
                t[dst] = g.v[src];
                for (int c = 0; c < 4; ++c) p.ch(c)[dst] = pos.ch(c)[src];
                for (int c = 0; c < s.c; ++c) s.ch(c)[dst] = sketchFeat.ch(c)[src];
            }
        timing::Scope tm("net: tile network");
        win.feat = m.tiles.features(win.wh, win.ww, t.data(), p, s, pl);
        return win;
    }

    /// Probabilities of the cells (rows of V), the wall tiles weighted by the sketch.
    void probabilities(const Window& win, const std::vector<int>& cells, double temperature, std::vector<double>& out,
                       nn::Pool& pl) const {
        std::vector<int> idx(cells.size());
        for (size_t i = 0; i < cells.size(); ++i)
            idx[i] = (cells[i] / w - win.y0) * win.ww + (cells[i] % w - win.x0);
        std::vector<float> logits;
        {
            timing::Scope tm("net: project");
            m.tiles.project(win.feat, idx, logits, pl);
        }
        timing::Scope tm("net: softmax + weights");
        out.resize(cells.size() * size_t(V));
        pl.run(static_cast<int>(cells.size()), [&](int i) {
            double* p = &out[size_t(i) * V];
            softmax(&logits[size_t(i) * V], V, temperature, p);
            const int c = cells[size_t(i)];
            const double f = (nah.v[size_t(c)] ? 1.0 : .01) * (must.v[size_t(c)] ? kWallBoost : 1.0) *
                             (nord.v[size_t(c)] ? northBoost * force : (must.v[size_t(c)] ? force : 1.0));
            for (int j : m.wallIdx) p[j] *= f;
            if (rock) {   // Felsmaler.gewichte: tiles after the lava plan and the base patterns
                const int v = plan.v[size_t(c)];
                const double fr = v == extra::kLava ? 2e-3 : 1.0;
                const double fl = (v == extra::kLava || v == extra::kSeam) ? 1.0 : 2e-3;
                const double fs = v == extra::kSeam ? 6.0 : 2e-3;
                for (int j : kindIdx[extra::kRock]) p[j] *= fr;
                for (int j : kindIdx[extra::kLava]) p[j] *= fl;
                for (int j : kindIdx[extra::kSeam]) p[j] *= fs;
                for (int n = 0; n < 5; ++n)
                    if (!areas[size_t(n)].v[size_t(c)])
                        for (int j : partIdx[n]) p[j] *= .03;
            }
            double s = 0;
            for (int j = 0; j < V; ++j) s += p[j];
            for (int j = 0; j < V; ++j) p[j] /= s;
        });
    }

    /// erlaubt: tiles that fit all neighbours already set, as bits.
    void allowed(const Grid<int32_t>& g, int x, int y, std::vector<uint64_t>& e) const {
        const int W = m.words;
        e.assign(size_t(W), ~uint64_t(0));
        if (V % 64) e.back() = (uint64_t(1) << (V % 64)) - 1;
        auto andRow = [&](const std::vector<uint64_t>& t, int a) {
            for (int k = 0; k < W; ++k) e[size_t(k)] &= t[size_t(a) * W + k];
        };
        if (x > 0 && g.at(x - 1, y) < V) andRow(*tRight, g.at(x - 1, y));
        if (x < w - 1 && g.at(x + 1, y) < V) andRow(*tLeft, g.at(x + 1, y));
        if (y > 0 && g.at(x, y - 1) < V) andRow(*tDown, g.at(x, y - 1));
        if (y < h - 1 && g.at(x, y + 1) < V) andRow(*tUp, g.at(x, y + 1));
    }

    /// fuelle: fills the open cells, certain ones first; reopens dead ends.
    /// `fixed(c)`: cell c must not be reopened. Only the open cells inside `r`
    /// are filled (callers keep every open cell there; dead ends are only
    /// reopened where not fixed). With a pool of its own (`pl`) it runs as a
    /// piece of a parallel stage: no progress, no cancelling.
    template <class Fixed>
    void fill(Grid<int32_t>& g, Rng& rng, int rounds, double temperature, Fixed fixed, int rim = 20,
              double from = -1, double to = -1, Rect r = {}, nn::Pool* own = nullptr) {
        if (r.x1 < 0) r = Rect{0, 0, w, h};
        nn::Pool& pl = own ? *own : pool;
        auto collect = [&](std::vector<int>& cs) {
            cs.clear();
            for (int y = r.y0; y < r.y1; ++y)
                for (int x = r.x0; x < r.x1; ++x)
                    if (g.v[size_t(y) * w + x] == open) cs.push_back(y * w + x);
        };
        std::vector<int> cells;
        collect(cells);
        const int n0 = static_cast<int>(cells.size());
        std::vector<double> pmax, rows;
        std::vector<uint64_t> e;
        for (int round = 1; round <= rounds * 2; ++round) {
            collect(cells);
            if (cells.empty()) return;
            if (!own) check();
            const double t = std::min(1.0, double(round) / rounds);
            const int n = static_cast<int>(cells.size());
            const int count = t >= 1 ? n : std::max(1, n - static_cast<int>(n0 * std::cos(kPi / 2 * t)));
            const Window win = window(g, cells, rim, pl);
            // Certainty of every open cell; only the chosen ones need their full row.
            pmax.assign(size_t(n), 0);
            for (int s = 0; s < n; s += 2048) {
                const std::vector<int> part(cells.begin() + s, cells.begin() + std::min(n, s + 2048));
                probabilities(win, part, temperature, rows, pl);
                for (size_t i = 0; i < part.size(); ++i)
                    pmax[size_t(s) + i] = *std::max_element(rows.begin() + long(i) * V, rows.begin() + long(i + 1) * V);
            }
            std::vector<double> sure(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) sure[size_t(i)] = nn::detLog(pmax[size_t(i)] + 1e-9) + gumbel(rng) * 1.2 * (1 - t);
            std::vector<int> order(static_cast<size_t>(n));
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sure[size_t(a)] > sure[size_t(b)]; });
            order.resize(size_t(count));
            std::vector<int> chosen(order.size());
            for (size_t i = 0; i < order.size(); ++i) chosen[i] = cells[size_t(order[i])];
            for (size_t s = 0; s < chosen.size(); s += 2048) {
                const std::vector<int> part(chosen.begin() + long(s), chosen.begin() + long(std::min(chosen.size(), s + 2048)));
                probabilities(win, part, temperature, rows, pl);
                for (size_t i = 0; i < part.size(); ++i) {
                    const int c = part[i], y = c / w, x = c % w;
                    allowed(g, x, y, e);
                    const double* p = &rows[i * size_t(V)];
                    double total = 0;
                    for (int j = 0; j < V; ++j)
                        if ((e[size_t(j) / 64] >> (j % 64)) & 1) total += p[j];
                    if (total < 1e-12) {
                        for (int yy = std::max(0, y - 1); yy <= std::min(h - 1, y + 1); ++yy)
                            for (int xx = std::max(0, x - 1); xx <= std::min(w - 1, x + 1); ++xx)
                                if (!fixed(yy * w + xx)) g.at(xx, yy) = open;
                        continue;
                    }
                    const double u = rng.uniform() * total;
                    double cum = 0;
                    int pick = V - 1;
                    for (int j = 0; j < V; ++j) {
                        if ((e[size_t(j) / 64] >> (j % 64)) & 1) cum += p[j];
                        if (cum > u) { pick = j; break; }
                    }
                    g.at(x, y) = std::min(pick, V - 1);
                }
            }
            if (from >= 0 && !own) done = from + (to - from) * t;
        }
        collect(cells);
        if (cells.empty()) return;
        const Window win = window(g, cells, rim, pl);
        probabilities(win, cells, temperature, rows, pl);
        for (size_t i = 0; i < cells.size(); ++i) {
            const int c = cells[i], y = c / w, x = c % w;
            allowed(g, x, y, e);
            const double* p = &rows[i * size_t(V)];
            int best = -1, any = -1;
            for (int j = 0; j < V; ++j) {
                if (any < 0 || p[j] > p[any]) any = j;
                if (((e[size_t(j) / 64] >> (j % 64)) & 1) && (best < 0 || p[j] > p[best])) best = j;
            }
            g.at(x, y) = best >= 0 ? best : any;
        }
    }

    /// fill over map chunks (fillChunk > 0): the open cells chunk by chunk,
    /// in four phases of chunks that do not touch, each phase's chunks in
    /// parallel with their own random stream and a share of the threads. A
    /// chunk works on itself grown by `fillOverlap` cells: it fills the open
    /// cells there and may reopen dead ends there, also in the chunks painted
    /// before it, so a wall reaching the seam can still be mended on both
    /// sides. It reads at most overlap + rim + 3 cells beyond itself; chunks
    /// of one phase lie a chunk apart (2 overlap + rim + 3 < chunk), so the
    /// result depends neither on the thread count nor on timing.
    template <class Fixed>
    void fillChunked(Grid<int32_t>& g, Rng& rng, int rounds, double temperature, Fixed fixed, int rim = 20,
                     double from = -1, double to = -1) {
        const int S = fillChunk, M = fillOverlap;
        if (S <= 0 || 2 * M + rim + 3 >= S) {
            fill(g, rng, rounds, temperature, fixed, rim, from, to);
            return;
        }
        const uint64_t key = (++pieceKey) << 20;
        const int cw = (w + S - 1) / S, ch = (h + S - 1) / S;
        std::vector<uint8_t> has(size_t(cw) * ch, 0);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                if (g.v[size_t(y) * w + x] == open) has[size_t(y / S) * cw + x / S] = 1;
        for (int phase = 0; phase < 4; ++phase) {
            std::vector<int> todo;
            for (int cy = 0; cy < ch; ++cy)
                for (int cx = 0; cx < cw; ++cx)
                    if ((cy % 2) * 2 + cx % 2 == phase && has[size_t(cy) * cw + cx]) todo.push_back(cy * cw + cx);
            check();
            // At most fillLive chunks at once (each holds a network window):
            // the memory does not grow with the thread count.
            const int n = static_cast<int>(todo.size()), live = std::max(1, std::min(n, fillLive));
            std::atomic<int> next{0};
            // The threads split over the live chunks, the rest one each to
            // the first ones (15 threads, 8 live: 2,2,...,2,1), so every
            // thread count uses all its threads.
            const int T = pool.threads();
            pool.run(live, [&](int i) {
                timing::Mute mute;
                nn::Pool own(std::max(1, T / live + (i < T % live ? 1 : 0)));
                own.follow(pool);
                for (int j; (j = next.fetch_add(1)) < n;) {
                    const int c = todo[size_t(j)], cx = c % cw, cy = c / cw;
                    const Rect r{std::max(0, cx * S - M), std::max(0, cy * S - M), std::min(w, (cx + 1) * S + M),
                                 std::min(h, (cy + 1) * S + M)};
                    Rng cr = stream(seed, key + 1 + uint64_t(c));
                    fill(g, cr, rounds, temperature, [&](int q) {
                        const int x = q % w, y = q / w;
                        return x < r.x0 || x >= r.x1 || y < r.y0 || y >= r.y1 || fixed(q);
                    }, rim, -1, -1, r, &own);
                }
            });
            if (from >= 0) done = from + (to - from) * (phase + 1) / 4;
        }
    }

    /// falsch: cells with a neighbour pair no training map has, inside [x0, x1) x [y0, y1).
    Mask wrong(const Grid<int32_t>& g, int x0 = 0, int y0 = 0, int x1 = -1, int y1 = -1) const {
        if (x1 < 0) { x1 = w; y1 = h; }
        Mask b(w, h, 0);
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x) {
                if (x + 1 < x1 && !seenRight(g.at(x, y), g.at(x + 1, y))) b.at(x, y) = b.at(x + 1, y) = 1;
                if (y + 1 < y1 && !seenDown(g.at(x, y), g.at(x, y + 1))) b.at(x, y) = b.at(x, y + 1) = 1;
            }
        return b;
    }

    /// wrong(g, x0, y0, x1, y1).count(), looking at the rectangle only.
    size_t wrongCount(const Grid<int32_t>& g, int x0, int y0, int x1, int y1) const {
        const int rw = x1 - x0;
        std::vector<uint8_t> b(size_t(std::max(0, rw)) * size_t(std::max(0, y1 - y0)), 0);
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x) {
                const size_t i = size_t(y - y0) * rw + (x - x0);
                if (x + 1 < x1 && !seenRight(g.at(x, y), g.at(x + 1, y))) b[i] = b[i + 1] = 1;
                if (y + 1 < y1 && !seenDown(g.at(x, y), g.at(x, y + 1))) b[i] = b[i + size_t(rw)] = 1;
            }
        size_t n = 0;
        for (uint8_t v : b) n += v;
        return n;
    }

    /// Unknown pairs with a cliff tile on either side, inside [x0, x1) x [y0, y1):
    /// they show as a cliff cut off along a tile edge (oml#18).
    size_t wallWrongCount(const Grid<int32_t>& g, int x0, int y0, int x1, int y1) const {
        size_t n = 0;
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x) {
                const int a = g.at(x, y);
                if (x + 1 < x1) {
                    const int b = g.at(x + 1, y);
                    n += (m.vocabWall[size_t(a)] || m.vocabWall[size_t(b)]) && !seenRight(a, b);
                }
                if (y + 1 < y1) {
                    const int b = g.at(x, y + 1);
                    n += (m.vocabWall[size_t(a)] || m.vocabWall[size_t(b)]) && !seenDown(a, b);
                }
            }
        return n;
    }

    /// The cells of those pairs, over the whole map.
    Mask wallWrong(const Grid<int32_t>& g) const {
        Mask b(w, h, 0);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const int a = g.at(x, y);
                if (x + 1 < w) {
                    const int c = g.at(x + 1, y);
                    if ((m.vocabWall[size_t(a)] || m.vocabWall[size_t(c)]) && !seenRight(a, c)) b.at(x, y) = b.at(x + 1, y) = 1;
                }
                if (y + 1 < h) {
                    const int c = g.at(x, y + 1);
                    if ((m.vocabWall[size_t(a)] || m.vocabWall[size_t(c)]) && !seenDown(a, c)) b.at(x, y) = b.at(x, y + 1) = 1;
                }
            }
        return b;
    }

    /// A spot: its cells (row-major, ascending) and their bounding box (inclusive).
    struct Spot {
        std::vector<int> cells;
        int minx, miny, maxx, maxy;
    };
    /// The labelled spots of mask `b` grown by 2 (label8 order).
    std::vector<Spot> spotsOf(const Mask& b) const {
        Grid<int32_t> labels;
        const int n = label8(dilate4(b, 2), labels);
        std::vector<Spot> out(static_cast<size_t>(n));
        for (auto& s : out) { s.minx = w; s.miny = h; s.maxx = 0; s.maxy = 0; }
        for (size_t i = 0; i < b.v.size(); ++i)
            if (b.v[i]) {
                Spot& s = out[size_t(labels.v[i]) - 1];
                const int c = static_cast<int>(i), x = c % w, y = c / w;
                s.cells.push_back(c);
                s.minx = std::min(s.minx, x); s.maxx = std::max(s.maxx, x);
                s.miny = std::min(s.miny, y); s.maxy = std::max(s.maxy, y);
            }
        return out;
    }

    /// The spot's cells grown by `d` (dilate4), as a mask over the rectangle `r` it returns.
    Mask grown(const Spot& z, int d, Rect& r) const {
        r = Rect{std::max(0, z.minx - d), std::max(0, z.miny - d), std::min(w, z.maxx + 1 + d), std::min(h, z.maxy + 1 + d)};
        Mask mm(r.x1 - r.x0, r.y1 - r.y0, 0);
        for (int c : z.cells) mm.at(c % w - r.x0, c / w - r.y0) = 1;
        return dilate4(mm, d);
    }

    /// Runs `run(spot, rng, pool)` for every non-empty spot. Without map
    /// chunks (spotChunk 0, maps up to 128 cells a side) in list order with
    /// the one random stream `rng`. Otherwise every spot has a random stream
    /// of its own (seed, call, spot) and one thread, and starts as soon as
    /// every earlier spot near it is done: a spot reads at most `reach` cells
    /// and writes at most `write` cells beyond its box, so two spots whose
    /// boxes lie more than reach + write cells apart cannot see each other,
    /// and nearer ones keep their list order. The result is that of running
    /// the spots one after another in list order, on any thread count and
    /// with any timing. Of the spots ready at a time the largest go first.
    /// (Until oml#14 the spots went by 64-cell map chunks in four phases, and
    /// the heaviest chunk held up each phase: about 7 chunks ran at once.)
    template <class Run>
    void forSpots(const std::vector<Spot>& list, Rng& rng, int reach, int write, Run run) {
        if (spotChunk <= 0) {
            for (const Spot& z : list)
                if (!z.cells.empty()) run(z, rng, nullptr);
            return;
        }
        const uint64_t key = (++pieceKey) << 20;
        std::vector<int> ids;
        for (size_t i = 0; i < list.size(); ++i)
            if (!list[i].cells.empty()) ids.push_back(static_cast<int>(i));
        const int n = static_cast<int>(ids.size());
        if (n == 0) return;
        // Which earlier spots each spot waits for: boxes not more than
        // reach + write cells apart (per axis, the larger gap counts). Found
        // through 64-cell buckets that hold the spots' boxes.
        const int gap = reach + write, B = 64, bw = (w + B - 1) / B, bh = (h + B - 1) / B;
        std::vector<std::vector<int>> bucket(size_t(bw) * bh), after(static_cast<size_t>(n));
        std::vector<int> wait(size_t(n), 0), seen(size_t(n), -1);
        std::vector<int64_t> cost(static_cast<size_t>(n));
        {
            timing::Scope tm("spots: order");
            for (int k = 0; k < n; ++k) {
                const Spot& z = list[size_t(ids[size_t(k)])];
                cost[size_t(k)] = int64_t(z.maxx - z.minx + 1 + 2 * write) * (z.maxy - z.miny + 1 + 2 * write);
                const int qx0 = std::max(0, z.minx - gap) / B, qx1 = std::min(w - 1, z.maxx + gap) / B;
                const int qy0 = std::max(0, z.miny - gap) / B, qy1 = std::min(h - 1, z.maxy + gap) / B;
                for (int by = qy0; by <= qy1; ++by)
                    for (int bx = qx0; bx <= qx1; ++bx)
                        for (int j : bucket[size_t(by) * bw + bx]) {
                            if (seen[size_t(j)] == k) continue;
                            seen[size_t(j)] = k;
                            const Spot& o = list[size_t(ids[size_t(j)])];
                            const int dx = std::max({0, o.minx - z.maxx, z.minx - o.maxx});
                            const int dy = std::max({0, o.miny - z.maxy, z.miny - o.maxy});
                            if (std::max(dx, dy) > gap) continue;
                            after[size_t(j)].push_back(k);
                            ++wait[size_t(k)];
                        }
                for (int by = z.miny / B; by <= z.maxy / B; ++by)
                    for (int bx = z.minx / B; bx <= z.maxx / B; ++bx) bucket[size_t(by) * bw + bx].push_back(k);
            }
        }
        // Ready spots in a heap, the largest box on top (then the earlier one).
        auto lower = [&](int a, int b) { return cost[size_t(a)] != cost[size_t(b)] ? cost[size_t(a)] < cost[size_t(b)] : a > b; };
        std::vector<int> ready;
        for (int k = 0; k < n; ++k)
            if (wait[size_t(k)] == 0) ready.push_back(k);
        std::make_heap(ready.begin(), ready.end(), lower);
        std::mutex mu;
        std::condition_variable cv;
        int left = n;
        bool stop = false;
        const std::thread::id caller = std::this_thread::get_id();
        timing::Scope tm("spots: parallel");
        pool.run(pool.threads(), [&](int) {
            timing::Mute mute;
            nn::Pool own(1);
            own.follow(pool);
            const bool main = std::this_thread::get_id() == caller;
            std::unique_lock<std::mutex> lk(mu);
            for (;;) {
                cv.wait(lk, [&] { return stop || left == 0 || !ready.empty(); });
                if (stop || left == 0) return;
                std::pop_heap(ready.begin(), ready.end(), lower);
                const int k = ready.back();
                ready.pop_back();
                lk.unlock();
                // Only the generating thread asks whether to go on.
                if (main && progress && !progress(done)) {
                    lk.lock();
                    stop = true;
                    cv.notify_all();
                    return;
                }
                Rng r = stream(seed, key + 1 + uint64_t(ids[size_t(k)]));
                run(list[size_t(ids[size_t(k)])], r, &own);
                lk.lock();
                --left;
                int woken = 0;
                for (int s : after[size_t(k)])
                    if (--wait[size_t(s)] == 0) {
                        ready.push_back(s);
                        std::push_heap(ready.begin(), ready.end(), lower);
                        ++woken;
                    }
                if (left == 0 || woken > 1) cv.notify_all();
                else if (woken == 1) cv.notify_one();
            }
        });
        if (stop) throw Cancelled();
    }

    /// flicke: repaints unknown tile pairs, spot by spot.
    void patch(Grid<int32_t>& g, Rng& rng, int times = 6) {
        times = std::min(times, tuneKnob("OM_Q_PATCH", times));
        for (int k = 0; k < times; ++k) {
            const Mask b = wrong(g);
            if (!b.any()) break;
            const int d = 1 + k / 2;
            std::vector<Spot> spots;
            { timing::Scope tm("spots: find"); spots = spotsOf(b); }
            forSpots(spots, rng, d + 14, d, [&](const Spot& z, Rng& r, nn::Pool* own) {
                const int y0 = std::max(z.miny - 8, 0), x0 = std::max(z.minx - 8, 0);
                const int y1 = std::min(h, z.maxy + 9), x1 = std::min(w, z.maxx + 9);
                Rect mr;
                const Mask mm = grown(z, d, mr);
                const size_t before = wrongCount(g, x0, y0, x1, y1), wallBefore = wallWrongCount(g, x0, y0, x1, y1);
                std::vector<std::pair<int, int32_t>> saved;
                for (int y = mr.y0; y < mr.y1; ++y)
                    for (int x = mr.x0; x < mr.x1; ++x)
                        if (mm.at(x - mr.x0, y - mr.y0)) {
                            const int c = y * w + x;
                            saved.emplace_back(c, g.v[size_t(c)]);
                            g.v[size_t(c)] = open;
                        }
                auto inside = [&](int c) {
                    const int x = c % w - mr.x0, y = c / w - mr.y0;
                    return x >= 0 && y >= 0 && x < mm.w && y < mm.h && mm.at(x, y);
                };
                fill(g, r, spotRounds, 1.0, [&](int c) { return !inside(c); }, spotRim, -1, -1, mr, own);
                // kept if no more unknown pairs, and none more of them at a cliff (oml#18)
                if (wrongCount(g, x0, y0, x1, y1) > before || wallWrongCount(g, x0, y0, x1, y1) > wallBefore)
                    for (const auto& [c, v] : saved) g.v[size_t(c)] = v;
            });
        }
    }

    /// loecher: sketch wall cells without any wall tile, at full size.
    Mask holes(const Grid<int32_t>& g) const {
        Mask b(w, h, 0);
        for (int y = 0; y + 1 < h; y += 2)
            for (int x = 0; x + 1 < w; x += 2) {
                if (sw.at(x, y) <= 0) continue;
                bool any = false;
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) any = any || m.vocabWall[size_t(g.at(x + dx, y + dy))];
                if (!any)
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx) b.at(x + dx, y + dy) = 1;
            }
        return b;
    }

    /// holes(g) cells inside [x0, x1) x [y0, y1), looking at the rectangle only.
    size_t holesCount(const Grid<int32_t>& g, int x0, int y0, int x1, int y1) const {
        size_t n = 0;
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x) {
                const int bx = x & ~1, by = y & ~1;
                if (by + 1 >= h || bx + 1 >= w || sw.at(bx, by) <= 0) continue;
                bool any = false;
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) any = any || m.vocabWall[size_t(g.at(bx + dx, by + dy))];
                n += !any;
            }
        return n;
    }

    /// luecken_zu: repaints holes in the sketched walls spot by spot; the
    /// network tends to skip thin north edges, and a long cliff falls apart.
    /// A repainted spot is kept if it has fewer holes and no more unknown pairs.
    void closeGaps(Grid<int32_t>& g, Rng& rng, int times = 4) {
        times = std::min(times, tuneKnob("OM_Q_GAPS", times));
        for (int k = 0; k < times; ++k) {
            const Mask b = holes(g);
            if (!b.any()) break;
            check();
            force = 3.0 * double(1 << k);
            std::vector<Spot> spots;
            { timing::Scope tm("spots: find"); spots = spotsOf(b); }
            forSpots(spots, rng, 2 + 14, 2, [&](const Spot& z, Rng& r, nn::Pool* own) {
                Rect mr;
                const Mask mm = grown(z, 2, mr);
                const int y0 = std::max(z.miny - 8, 0) / 2 * 2, x0 = std::max(z.minx - 8, 0) / 2 * 2;
                const int y1 = std::min(h, z.maxy + 9), x1 = std::min(w, z.maxx + 9);
                const size_t holesBefore = holesCount(g, x0, y0, x1, y1), wrongBefore = wrongCount(g, x0, y0, x1, y1);
                const size_t wallBefore = wallWrongCount(g, x0, y0, x1, y1);
                std::vector<std::pair<int, int32_t>> saved;
                for (int y = mr.y0; y < mr.y1; ++y)
                    for (int x = mr.x0; x < mr.x1; ++x)
                        if (mm.at(x - mr.x0, y - mr.y0)) {
                            const int c = y * w + x;
                            saved.emplace_back(c, g.v[size_t(c)]);
                            g.v[size_t(c)] = open;
                        }
                auto inside = [&](int c) {
                    const int x = c % w - mr.x0, y = c / w - mr.y0;
                    return x >= 0 && y >= 0 && x < mm.w && y < mm.h && mm.at(x, y);
                };
                fill(g, r, spotRounds, .9, [&](int c) { return !inside(c); }, spotRim, -1, -1, mr, own);
                if (!(holesCount(g, x0, y0, x1, y1) < holesBefore && wrongCount(g, x0, y0, x1, y1) <= wrongBefore &&
                      wallWrongCount(g, x0, y0, x1, y1) <= wallBefore))
                    for (const auto& [c, v] : saved) g.v[size_t(c)] = v;
            });
            force = 1.0;
        }
    }

    /// Small gaps in north cliffs (oml#23): a north cliff (cell type 8) ends
    /// and, after at most 2 columns of end cap (cliff cells without north),
    /// 1 to 4 columns without any cliff in the rows y-1..y+1 and at most 2
    /// columns of cap, another north cliff goes on in those rows (as
    /// north_gaps in quality_learned), while the sketch has a north edge
    /// (NW, N, NE) under every free column. holes() misses most of them: a
    /// 2x2 block with a tile of the end cap counts as wall. Looks at
    /// [x0, x1) x [y0, y1) only; returns their number, `mark` gets the cells of
    /// the free columns in the rows y-1..y+1.
    size_t northGaps(const Grid<int32_t>& g, int x0, int y0, int x1, int y1, Mask* mark) const {
        auto cell = [&](int x, int y) {
            const int v = g.at(x, y);
            return v >= 0 && v < V ? int(m.mapCell[size_t(m.vocabMapping[size_t(v)])]) : 0;
        };
        auto isNorth = [](int v) { return v == 6 || v == 7 || v == 8; };
        size_t n = 0;
        for (int y = y0; y < y1; ++y) {
            const int r0 = std::max(y0, y - 1), r1 = std::min(y1, y + 2);
            auto col = [&](int x, bool north) {
                for (int r = r0; r < r1; ++r) {
                    const int t = cell(x, r);
                    if (north ? t == 8 : (t >= 8 && t <= 10)) return true;
                }
                return false;
            };
            for (int x = x0; x + 1 < x1; ++x) {
                if (cell(x, y) != 8 || col(x + 1, true)) continue;
                int xx = x + 1;
                for (int k = 0; k < 2 && xx < x1 && col(xx, false) && !col(xx, true); ++k) ++xx;
                const int g0 = xx;
                while (xx < x1 && xx - g0 <= 4 && !col(xx, false)) ++xx;
                const int g1 = xx;
                if (g1 - g0 < 1 || g1 - g0 > 4) continue;
                for (int k = 0; k < 2 && xx < x1 && col(xx, false) && !col(xx, true); ++k) ++xx;
                if (xx >= x1 || !col(xx, true)) continue;
                bool sketch = true;
                for (int c = g0; c < g1 && sketch; ++c) {
                    bool any = false;
                    for (int r = std::max(0, y - 1); r < std::min(h, y + 2); ++r) any = any || isNorth(sw.at(c, r));
                    sketch = any;
                }
                if (!sketch) continue;
                ++n;
                if (mark)
                    for (int r = r0; r < r1; ++r)
                        for (int c = g0; c < g1; ++c) mark->at(c, r) = 1;
            }
        }
        return n;
    }

    /// nordluecken_bruecken (oml#23): repaints the small north gaps spot by spot,
    /// pulling harder towards wall tiles each round as closeGaps. A spot is
    /// kept with fewer such gaps in its box and no more holes, unknown pairs
    /// or unknown pairs at a cliff (oml#18).
    void bridgeNorthGaps(Grid<int32_t>& g, Rng& rng, int times = 3) {
        for (int k = 0; k < times; ++k) {
            Mask b(w, h, 0);
            if (northGaps(g, 0, 0, w, h, &b) == 0) break;
            check();
            force = 3.0 * double(1 << k);
            std::vector<Spot> spots;
            { timing::Scope tm("spots: find"); spots = spotsOf(b); }
            forSpots(spots, rng, 2 + 14, 2, [&](const Spot& z, Rng& r, nn::Pool* own) {
                const int y0 = std::max(z.miny - 8, 0), x0 = std::max(z.minx - 8, 0);
                const int y1 = std::min(h, z.maxy + 9), x1 = std::min(w, z.maxx + 9);
                const size_t gapsBefore = northGaps(g, x0, y0, x1, y1, nullptr);
                if (gapsBefore == 0) return;
                const size_t holesBefore = holesCount(g, x0, y0, x1, y1), wrongBefore = wrongCount(g, x0, y0, x1, y1);
                const size_t wallBefore = wallWrongCount(g, x0, y0, x1, y1);
                Rect mr;
                const Mask mm = grown(z, 2, mr);
                std::vector<std::pair<int, int32_t>> saved;
                for (int y = mr.y0; y < mr.y1; ++y)
                    for (int x = mr.x0; x < mr.x1; ++x)
                        if (mm.at(x - mr.x0, y - mr.y0)) {
                            const int c = y * w + x;
                            saved.emplace_back(c, g.v[size_t(c)]);
                            g.v[size_t(c)] = open;
                        }
                auto inside = [&](int c) {
                    const int x = c % w - mr.x0, y = c / w - mr.y0;
                    return x >= 0 && y >= 0 && x < mm.w && y < mm.h && mm.at(x, y);
                };
                fill(g, r, spotRounds, .9, [&](int c) { return !inside(c); }, spotRim, -1, -1, mr, own);
                if (!(northGaps(g, x0, y0, x1, y1, nullptr) < gapsBefore && holesCount(g, x0, y0, x1, y1) <= holesBefore &&
                      wrongCount(g, x0, y0, x1, y1) <= wrongBefore && wallWrongCount(g, x0, y0, x1, y1) <= wallBefore))
                    for (const auto& [c, v] : saved) g.v[size_t(c)] = v;
            });
            force = 1.0;
        }
    }

    /// Klippennaehte (oml#18): an unknown pair at a cliff tile shows as a cliff
    /// cut off along a tile edge, the pieces offset. patch leaves some, mostly
    /// where the sketch runs a wall on into another ground and no cliff tiles
    /// join the two. Each such spot is repainted three times, wider each time;
    /// then up to four times more with the sketch wall dropped there (grown
    /// by 2, 4, 6, 8), so the cliff ends with its end tiles instead. A spot is
    /// kept only with fewer such pairs and no more unknown pairs in its box,
    /// else its tiles and sketch go back; each step draws up to mendTries
    /// times (oml#27). Dropping changes the sketch, its
    /// masks and features only within 3 cells of the spot, so the spots run
    /// in parallel as in patch (forSpots).
    void mendWalls(Grid<int32_t>& g, Rng& rng) {
        constexpr int kGrow[] = {3, 4, 6, 8};   // round 0 repaints, the others drop the sketch wall
        for (int k = 0; k < 4; ++k) {
            const Mask b = wallWrong(g);
            if (!b.any()) break;
            check();
            const bool drop = k > 0;
            const int d = kGrow[k];
            std::vector<Spot> spots;
            { timing::Scope tm("spots: find"); spots = spotsOf(b); }
            // Reads: the box +-9, the network window (d + rim + 3), the sketch
            // features' input (d + 2 + 4). Writes: tiles and sketch within d,
            // masks within d + 3, features within d + 2.
            forSpots(spots, rng, d + 14, d + 3, [&](const Spot& z, Rng& r, nn::Pool* own) {
                const int y0 = std::max(z.miny - 8, 0), x0 = std::max(z.minx - 8, 0);
                const int y1 = std::min(h, z.maxy + 9), x1 = std::min(w, z.maxx + 9);
                const size_t wallBefore = wallWrongCount(g, x0, y0, x1, y1);
                if (wallBefore == 0) return;   // an earlier spot mended this one
                const size_t before = wrongCount(g, x0, y0, x1, y1);
                Rect mr;
                const Mask mm = grown(z, d, mr);
                std::vector<std::pair<int, int32_t>> saved, savedSketch;
                for (int y = mr.y0; y < mr.y1; ++y)
                    for (int x = mr.x0; x < mr.x1; ++x)
                        if (mm.at(x - mr.x0, y - mr.y0)) {
                            const int c = y * w + x;
                            saved.emplace_back(c, g.v[size_t(c)]);
                            g.v[size_t(c)] = open;
                            if (drop && sw.v[size_t(c)] > 0) savedSketch.emplace_back(c, sw.v[size_t(c)]);
                        }
                nn::Pool& pl = own ? *own : pool;
                // the masks within 3 cells of the spot, to put back
                const Rect mk{std::max(0, mr.x0 - 3), std::max(0, mr.y0 - 3), std::min(w, mr.x1 + 3), std::min(h, mr.y1 + 3)};
                std::vector<uint8_t> keepMasks;
                if (!savedSketch.empty()) {
                    for (int y = mk.y0; y < mk.y1; ++y)
                        for (int x = mk.x0; x < mk.x1; ++x) {
                            keepMasks.push_back(nah.at(x, y));
                            keepMasks.push_back(nord.at(x, y));
                            keepMasks.push_back(must.at(x, y));
                        }
                    dropSketch(savedSketch, mr, mk, pl);
                }
                auto inside = [&](int c) {
                    const int x = c % w - mr.x0, y = c / w - mr.y0;
                    return x >= 0 && y >= 0 && x < mm.w && y < mm.h && mm.at(x, y);
                };
                for (int t = 0; t < mendTries; ++t) {
                    if (t)
                        for (const auto& cv : saved) g.v[size_t(cv.first)] = open;
                    fill(g, r, spotRounds, .9, [&](int c) { return !inside(c); }, spotRim, -1, -1, mr, own);
                    if (wallWrongCount(g, x0, y0, x1, y1) < wallBefore && wrongCount(g, x0, y0, x1, y1) <= before) return;
                }
                for (const auto& [c, v] : saved) g.v[size_t(c)] = v;
                if (!savedSketch.empty()) {
                    for (const auto& [c, v] : savedSketch) sw.v[size_t(c)] = v;
                    size_t i = 0;
                    for (int y = mk.y0; y < mk.y1; ++y)
                        for (int x = mk.x0; x < mk.x1; ++x) {
                            nah.at(x, y) = keepMasks[i++];
                            nord.at(x, y) = keepMasks[i++];
                            must.at(x, y) = keepMasks[i++];
                        }
                    sketchFeaturesInto(std::max(0, mr.x0 - 2), std::max(0, mr.y0 - 2), std::min(w, mr.x1 + 2),
                                       std::min(h, mr.y1 + 2), pl);
                }
            });
        }
    }

    /// The sketch wall at `cells` (inside `mr`) goes, as in dropScraps: the
    /// masks are made again within `mk` (mr grown by 3: nah reaches 3 cells),
    /// the dropped cells no longer near a wall, and the features within 2 cells.
    void dropSketch(const std::vector<std::pair<int, int32_t>>& cells, const Rect& mr, const Rect& mk, nn::Pool& pl) {
        for (const auto& cv : cells) sw.v[size_t(cv.first)] = 0;
        for (int y = mk.y0; y < mk.y1; ++y)
            for (int x = mk.x0; x < mk.x1; ++x) {
                const int v = sw.at(x, y);
                nord.at(x, y) = isNorth(v);
                must.at(x, y) = v > 0 && !isNorth(v);
                // nah = dilate4(any, 3): a wall within 3 steps (4-neighbour)
                bool near = false;
                for (int dy = -3; dy <= 3 && !near; ++dy)
                    for (int dx = std::abs(dy) - 3; dx <= 3 - std::abs(dy) && !near; ++dx) {
                        const int xx = x + dx, yy = y + dy;
                        near = xx >= 0 && yy >= 0 && xx < w && yy < h && sw.at(xx, yy) > 0;
                    }
                nah.at(x, y) = nah.at(x, y) && near;
            }
        for (const auto& cv : cells) nah.v[size_t(cv.first)] = 0;
        sketchFeaturesInto(std::max(0, mr.x0 - 2), std::max(0, mr.y0 - 2), std::min(w, mr.x1 + 2), std::min(h, mr.y1 + 2), pl);
    }

    /// Felsmaler.grundmuster: lays pure rock and lava tiles in their brush
    /// pattern, as the original editors did, only where all four neighbours fit.
    void basePattern(Grid<int32_t>& g, Rng& rng, double keep = .25) {
        std::vector<int> vocabOf(m.mapCell.size(), -1);
        for (int i = 0; i < V; ++i) vocabOf[size_t(m.vocabMapping[size_t(i)])] = i;   // last wins, as Python's dict
        Grid<int32_t> target(w, h, -1);
        std::vector<uint8_t> skip(size_t(w) * h);
        for (auto& s : skip) s = rng.uniform() < keep;
        for (int n = 0; n < 5; ++n) {
            const extra::Pattern& pt = extra::kPatterns[n];
            const int8_t want = pt.lava ? extra::kLava : extra::kRock;
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    const size_t i = size_t(y) * w + x;
                    if (vkind[size_t(g.v[i])] != want || !areas[size_t(n)].v[i] || skip[i]) continue;
                    const int t = pt.first + (y % pt.width) * pt.width + x % pt.width;
                    target.v[i] = size_t(t) < vocabOf.size() ? vocabOf[size_t(t)] : -1;
                }
        }
        for (int round = 0; round < 4; ++round) {
            const Grid<int32_t> before = g;
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    const int z = target.at(x, y);
                    if (z < 0 || z == before.at(x, y) || (y + x) % 2 != round % 2) continue;
                    bool ok = true;
                    if (x > 0) ok = ok && seenRight(before.at(x - 1, y), z);
                    if (x < w - 1) ok = ok && seenRight(z, before.at(x + 1, y));
                    if (y > 0) ok = ok && seenDown(before.at(x, y - 1), z);
                    if (y < h - 1) ok = ok && seenDown(z, before.at(x, y + 1));
                    if (ok) g.at(x, y) = z;
                }
        }
    }

    /// reste_weg: paints tiny wall bits over with ground.
    void dropScraps(Grid<int32_t>& g, Rng& rng, int minCells = 10) {
        for (int r = 0; r < 4; ++r) {
            Mask wall(w, h);
            for (size_t i = 0; i < g.v.size(); ++i) wall.v[i] = m.vocabWall[size_t(g.v[i])];
            Grid<int32_t> labels;
            const int n = label8(wall, labels);
            std::vector<int> size(size_t(n) + 1, 0), limit(size_t(n) + 1, minCells);
            for (int32_t l : labels.v) size[size_t(l)] += 1;
            // At the map border a wall continues off the map.
            for (int x = 0; x < w; ++x) limit[size_t(labels.at(x, 0))] = limit[size_t(labels.at(x, h - 1))] = 4;
            for (int y = 0; y < h; ++y) limit[size_t(labels.at(0, y))] = limit[size_t(labels.at(w - 1, y))] = 4;
            Mask small(w, h);
            for (size_t i = 0; i < small.v.size(); ++i)
                small.v[i] = wall.v[i] && size[size_t(labels.v[i])] < limit[size_t(labels.v[i])];
            if (!small.any()) break;
            Mask mm = dilate4(small, 1 + r / 2);
            int x0 = w, y0 = h, x1 = -1, y1 = -1;
            for (size_t i = 0; i < mm.v.size(); ++i) {
                if (wall.v[i] && !small.v[i]) mm.v[i] = 0;
                if (!mm.v[i]) continue;
                const int x = static_cast<int>(i) % w, y = static_cast<int>(i) / w;
                x0 = std::min(x0, x); y0 = std::min(y0, y); x1 = std::max(x1, x); y1 = std::max(y1, y);
                sw.v[i] = 0;
            }
            const Mask oldNah = nah;
            masks();
            for (size_t i = 0; i < nah.v.size(); ++i) nah.v[i] = oldNah.v[i] && !mm.v[i] && nah.v[i];
            if (x1 >= 0) sketchChanged(x0, y0, x1, y1, mm);
            for (size_t i = 0; i < mm.v.size(); ++i) if (mm.v[i]) g.v[i] = open;
            fillChunked(g, rng, tuneKnob("OM_Q_SCRAP", 5), .8, [&](int c) { return !mm.v[size_t(c)]; });
        }
        masks();
    }

    /// bauplatz: cells covered by a free 7x7 square, and the squares' corners.
    void buildSquares(const Grid<int32_t>& g, Mask& covered, Mask& corner) const {
        const int n = kBuildSquare;
        std::vector<int64_t> s(size_t(w + 1) * (h + 1), 0);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                s[size_t(y + 1) * (w + 1) + x + 1] = m.vocabFree[size_t(g.at(x, y))] + s[size_t(y) * (w + 1) + x + 1] +
                                                     s[size_t(y + 1) * (w + 1) + x] - s[size_t(y) * (w + 1) + x];
        covered = Mask(w, h, 0);
        corner = Mask(std::max(0, w - n + 1), std::max(0, h - n + 1), 0);
        for (int y = 0; y + n <= h; ++y)
            for (int x = 0; x + n <= w; ++x) {
                const int64_t v = s[size_t(y + n) * (w + 1) + x + n] - s[size_t(y) * (w + 1) + x + n] -
                                  s[size_t(y + n) * (w + 1) + x] + s[size_t(y) * (w + 1) + x];
                if (v != n * n) continue;
                corner.at(x, y) = 1;
                for (int dy = 0; dy < n; ++dy)
                    for (int dx = 0; dx < n; ++dx) covered.at(x + dx, y + dy) = 1;
            }
    }

    /// bergstufen: finds building ground inside a mountain on the finished map,
    /// draws a terrace there and repaints only that spot. Never on sand.
    void terraces(Grid<int32_t>& g, const Mask& mountain, double density, Rng& rng) {
        const int rounds = static_cast<int>(std::nearbyint(14 * density * density));
        const double goal = .16 - .12 * density;
        const size_t shortest = density < .8 ? 5 : 3;
        int gap = 3;
        const int hh = h / 2, hw = w / 2, mid = kBuildSquare / 2;
        const size_t mountainCells = mountain.count();
        for (int it = 0; it < rounds; ++it) {
            check();
            Mask covered, corner;
            buildSquares(g, covered, corner);
            if (!mountainCells) break;
            size_t inside = 0;
            for (size_t i = 0; i < covered.v.size(); ++i) inside += covered.v[i] && mountain.v[i];
            if (double(inside) <= goal * double(mountainCells)) break;
            Mask wall(w, h);
            for (size_t i = 0; i < g.v.size(); ++i) wall.v[i] = m.vocabWall[size_t(g.v[i])];
            const Mask near = dilate4(wall, gap);
            std::vector<int> walls;
            for (size_t i = 0; i < wall.v.size(); ++i) if (wall.v[i]) walls.push_back(static_cast<int>(i));
            Mask painted(w, h, 0);
            Grid<int32_t> sw2 = sw;
            std::vector<int> spots;
            for (int y = 0; y < corner.h; ++y)
                for (int x = 0; x < corner.w; ++x)
                    if (corner.at(x, y) && mountain.at(x + mid, y + mid)) spots.push_back((y + mid) * w + (x + mid));
            shuffle(spots, rng);
            for (int c : spots) {
                const int y = c / w, x = c % w;
                if (sb.at(x, y) == kSand) continue;
                bool busy = false;
                for (int yy = std::max(0, y - 7); yy < std::min(h, y + 8) && !busy; ++yy)
                    for (int xx = std::max(0, x - 7); xx < std::min(w, x + 8) && !busy; ++xx) busy = painted.at(xx, yy);
                if (busy) continue;
                int r = static_cast<int>(rng.integers(0, 5));
                if (!walls.empty()) {
                    int best = walls[0], bd = 1 << 30;
                    for (int q : walls) {
                        const int d = std::abs(q / w - y) + std::abs(q % w - x);
                        if (d < bd) { bd = d; best = q; }
                    }
                    const int v = sw.v[size_t(best)];
                    if (v && !isNorth(v)) r = v - 1;
                }
                std::map<std::pair<int, int>, int> line;   // keyed like the Python dict; order does not matter here
                for (const int sense : {-1, 1}) {
                    double tx = kDirY[r] * sense, ty = -kDirX[r] * sense;
                    double fy = y / 2.0, fx = x / 2.0;
                    const double turn = rng.normal() * .10;
                    const int steps = static_cast<int>(rng.integers(3, 9));
                    for (int k = 0; k < steps; ++k) {
                        const int py = static_cast<int>(fy), px = static_cast<int>(fx);
                        if (!(py >= 0 && py < hh && px >= 0 && px < hw) || !mountain.at(2 * px, 2 * py)) break;
                        bool close = false;
                        for (int dy = 0; dy < 2; ++dy)
                            for (int dx = 0; dx < 2; ++dx) close = close || near.at(2 * px + dx, 2 * py + dy);
                        if (close) break;
                        line[{py, px}] = fallDirection(tx * sense, ty * sense) + 1;
                        const double ang = std::atan2(ty, tx) + turn;
                        tx = std::cos(ang);
                        ty = std::sin(ang);
                        fx += tx;
                        fy += ty;
                    }
                }
                if (line.size() < shortest) continue;
                for (const auto& [q, v] : line)
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx) {
                            sw2.at(2 * q.second + dx, 2 * q.first + dy) = v;
                            painted.at(2 * q.second + dx, 2 * q.first + dy) = 1;
                        }
            }
            if (!painted.any()) {
                --gap;
                if (density < .8 || gap < 0) break;
                continue;
            }
            int x0 = w, y0 = h, x1 = -1, y1 = -1;
            Mask changed(w, h, 0);
            for (size_t i = 0; i < sw.v.size(); ++i)
                if (sw.v[i] != sw2.v[i]) {
                    changed.v[i] = 1;
                    const int x = static_cast<int>(i) % w, y = static_cast<int>(i) / w;
                    x0 = std::min(x0, x); y0 = std::min(y0, y); x1 = std::max(x1, x); y1 = std::max(y1, y);
                }
            sw = std::move(sw2);
            masks();
            if (x1 >= 0) sketchChanged(x0, y0, x1, y1, changed);
            Mask mm = dilate4(painted, 4);
            for (size_t i = 0; i < mm.v.size(); ++i) {
                if (wall.v[i] && !painted.v[i]) mm.v[i] = 0;
                if (mm.v[i]) g.v[i] = open;
            }
            fillChunked(g, rng, 10, .9, [&](int c) { return !mm.v[size_t(c)]; });
        }
    }
};

// ---------------------------------------------------------------------------
// Finishing (_Nacharbeit)

struct Finisher {
    const LearnedModel& m;
    Canvas& c;
    BlendMap& bm;
    Rng& rng;
    const GeneratorData& gd;
    std::vector<uint8_t> wall, transition, object;
    std::vector<int> pure;                       ///< ground of plain tiles, -1 otherwise (rein)
    std::vector<std::vector<int>> fillTiles;     ///< per ground (fuell)
    std::vector<int> probe, kindOnly;              ///< groundTile's scratch, kept to spare allocations
    bool lavaRock = false;                       ///< keep rock and lava rock apart
    int rockGround = -2;

    Finisher(const LearnedModel& model, Canvas& canvas, BlendMap& blend, Rng& r)
        : m(model), c(canvas), bm(blend), rng(r), gd(canvas.profile.generator) {
        const size_t n = m.mapCell.size();
        wall.resize(n);
        transition.resize(n);
        object.resize(n);
        pure.assign(n, -1);
        fillTiles.resize(c.profile.grounds.size());
        for (size_t t = 0; t < n; ++t) {
            const int ct = m.mapCell[t], g = m.mapGround[t], f = m.mapFlags[t];
            wall[t] = isCliff(ct);
            transition[t] = (f & LearnedModel::kTransition) != 0;
            const bool fill = g >= 0 && (f & LearnedModel::kPlaceable);
            object[t] = (((f & LearnedModel::kDetail) && !fill) || ct == kImpassable1 || ct == kImpassable2) && !wall[t] &&
                        !transition[t];
            if (g >= 0 && !transition[t] && !wall[t]) pure[t] = g;
        }
        for (size_t t = 0; t < n; ++t) {
            const int g = m.mapGround[t];
            if (g >= 0 && size_t(g) < fillTiles.size() && (m.mapFlags[t] & LearnedModel::kPlaceable) && !wall[t] &&
                !transition[t] && !object[t])
                fillTiles[size_t(g)].push_back(static_cast<int>(t));
        }
    }

    void put(int x, int y, int t) {
        c.put(x, y, t, m.mapCell[size_t(t)]);
        bm.setTile(x, y, t);
    }

    /// _passt: does tile k fit the neighbours (pairs seen in the original maps)?
    bool fits(int x, int y, int k) const {
        auto ok = [&](bool horizontal, int a, int b) {
            const uint32_t pa = c.packedOfMapping[size_t(a)], pb = c.packedOfMapping[size_t(b)];
            return !gd.known(horizontal, pa) || gd.seen(horizontal, pa, pb);
        };
        if (x > 0 && !ok(true, c.tiles.at(x - 1, y), k)) return false;
        if (x < c.w - 1 && !ok(true, k, c.tiles.at(x + 1, y))) return false;
        if (y > 0 && !ok(false, c.tiles.at(x, y - 1), k)) return false;
        if (y < c.h - 1 && !ok(false, k, c.tiles.at(x, y + 1))) return false;
        return true;
    }

    /// _boden: a fill tile of `ground` that fits, else the first candidate.
    void groundTile(int x, int y, int ground) {
        if (ground < 0 || size_t(ground) >= fillTiles.size() || fillTiles[size_t(ground)].empty()) return;
        probe.assign(fillTiles[size_t(ground)].begin(), fillTiles[size_t(ground)].end());
        if (lavaRock && ground == rockGround) {   // rock and lava rock do not mix
            int lava = 0, rk = 0;
            for (int yy = std::max(0, y - 2); yy < std::min(c.h, y + 3); ++yy)
                for (int xx = std::max(0, x - 2); xx < std::min(c.w, x + 3); ++xx) {
                    const int k = extra::tileKind(c.tiles.at(xx, yy));
                    lava += k == extra::kLava;
                    rk += k == extra::kRock;
                }
            const int8_t want = lava > rk ? extra::kLava : extra::kRock;
            kindOnly.clear();
            for (int t : probe) if (extra::tileKind(t) == want) kindOnly.push_back(t);
            if (!kindOnly.empty()) probe.swap(kindOnly);
        }
        shuffle(probe, rng);
        probe.resize(std::min<size_t>(40, probe.size()));
        for (int k : probe)
            if (fits(x, y, k)) {
                put(x, y, k);
                return;
            }
        put(x, y, probe[0]);
    }

    /// _familie: ground per cell; walls and objects take their neighbour's.
    Grid<int32_t> grounds() const {
        Grid<int32_t> f(c.w, c.h);
        for (size_t i = 0; i < f.v.size(); ++i) {
            const int t = c.tiles.v[i];
            f.v[i] = object[size_t(t)] ? -1 : pure[size_t(t)];
        }
        const int d[4][2] = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}};
        for (int it = 0; it < 24; ++it) {
            bool empty = false;
            for (int32_t v : f.v) empty = empty || v < 0;
            if (!empty) break;
            for (const auto& dd : d) {
                const Grid<int32_t> before = f;
                for (int y = 0; y < c.h; ++y)
                    for (int x = 0; x < c.w; ++x) {
                        const int sy = y - dd[0], sx = x - dd[1];
                        if (f.at(x, y) < 0 && sy >= 0 && sy < c.h && sx >= 0 && sx < c.w && before.at(sx, sy) >= 0)
                            f.at(x, y) = before.at(sx, sy);
                    }
            }
        }
        return f;
    }

    size_t objectCount() const {
        size_t n = 0;
        for (int32_t t : c.tiles.v) n += object[size_t(t)];
        return n;
    }

    Mask objectMask() const {
        Mask o(c.w, c.h);
        for (size_t i = 0; i < o.v.size(); ++i) o.v[i] = object[size_t(c.tiles.v[i])];
        return o;
    }

    /// objekte: removes whole objects, only the share `keep` stays.
    void objects(double keep) {
        Grid<int32_t> labels;
        const int n = label8(objectMask(), labels);
        std::vector<uint8_t> gone(size_t(n) + 1, 0);
        for (int i = 1; i <= n; ++i) gone[size_t(i)] = rng.uniform() >= keep;
        // An object at a cliff stays (oml#18): plain ground next to the cliff
        // tile would leave a pair no map has, the cliff looking cut off.
        for (int y = 0; y < c.h; ++y)
            for (int x = 0; x < c.w; ++x) {
                const int l = labels.at(x, y);
                if (!l || !gone[size_t(l)]) continue;
                if ((x > 0 && wall[size_t(c.tiles.at(x - 1, y))]) || (x + 1 < c.w && wall[size_t(c.tiles.at(x + 1, y))]) ||
                    (y > 0 && wall[size_t(c.tiles.at(x, y - 1))]) || (y + 1 < c.h && wall[size_t(c.tiles.at(x, y + 1))]))
                    gone[size_t(l)] = 0;
            }
        const Grid<int32_t> fam = grounds();
        for (int pass = 0; pass < 2; ++pass)
            for (int y = 0; y < c.h; ++y)
                for (int x = 0; x < c.w; ++x)
                    if (gone[size_t(labels.at(x, y))] && object[size_t(c.tiles.at(x, y))]) groundTile(x, y, fam.at(x, y));
    }

    /// sprenkel: tiny patches of a foreign ground dissolve into the surrounding ground.
    void specks(int big = 30) {
        std::vector<int> fams;
        for (const char* id : {"mud", "roc", "san"}) {
            const int g = c.profile.findGround(id);
            if (g >= 0) fams.push_back(g);
        }
        for (int pass = 0; pass < 2; ++pass)
            for (const int f : fams) {
                Mask foreign(c.w, c.h);
                for (size_t i = 0; i < foreign.v.size(); ++i) {
                    const int t = c.tiles.v[i];
                    foreign.v[i] = pure[size_t(t)] != f && !wall[size_t(t)];
                }
                Grid<int32_t> labels;
                const int n = label8(foreign, labels);
                std::vector<int> size(size_t(n) + 1, 0);
                for (int32_t l : labels.v) size[size_t(l)] += 1;
                size[0] = big;
                std::vector<uint8_t> border(size_t(n) + 1, 0);
                for (int x = 0; x < c.w; ++x) border[size_t(labels.at(x, 0))] = border[size_t(labels.at(x, c.h - 1))] = 1;
                for (int y = 0; y < c.h; ++y) border[size_t(labels.at(0, y))] = border[size_t(labels.at(c.w - 1, y))] = 1;
                for (int i = 0; i <= n; ++i) if (border[size_t(i)]) size[size_t(i)] += 12;
                // groups in order of their first cell; their cells in one array
                // (start[l] .. start[l + 1]), ascending
                std::vector<int> order, start(size_t(n) + 2, 0), cells;
                for (size_t i = 0; i < labels.v.size(); ++i) {
                    const int l = labels.v[i];
                    if (l > 0 && size[size_t(l)] < big) {
                        if (!start[size_t(l) + 1]) order.push_back(l);
                        ++start[size_t(l) + 1];
                    }
                }
                for (int l = 1; l <= n + 1; ++l) start[size_t(l)] += start[size_t(l) - 1];
                cells.resize(size_t(start[size_t(n) + 1]));
                {
                    std::vector<int> at(start.begin(), start.end() - 1);
                    for (size_t i = 0; i < labels.v.size(); ++i) {
                        const int l = labels.v[i];
                        if (l > 0 && size[size_t(l)] < big) cells[size_t(at[size_t(l)]++)] = static_cast<int>(i);
                    }
                }
                for (const int l : order) {
                    struct {
                        const int *b, *e;
                        const int* begin() const { return b; }
                        const int* end() const { return e; }
                        size_t size() const { return size_t(e - b); }
                    } const z{cells.data() + start[size_t(l)], cells.data() + start[size_t(l) + 1]};
                    bool other = false;
                    for (int p : z) {
                        const int t = c.tiles.v[size_t(p)];
                        other = other || transition[size_t(t)] ||
                                (pure[size_t(t)] >= 0 && pure[size_t(t)] != f &&
                                 std::find(fams.begin(), fams.end(), pure[size_t(t)]) != fams.end());
                    }
                    if (!other) continue;   // objects only
                    int y0 = c.h, x0 = c.w, y1 = 0, x1 = 0;
                    for (int p : z) {
                        y0 = std::min(y0, p / c.w); y1 = std::max(y1, p / c.w);
                        x0 = std::min(x0, p % c.w); x1 = std::max(x1, p % c.w);
                    }
                    y0 = std::max(0, y0 - 1); x0 = std::max(0, x0 - 1);
                    y1 = std::min(c.h, y1 + 2); x1 = std::min(c.w, x1 + 2);
                    int same = 0;
                    for (int yy = y0; yy < y1; ++yy)
                        for (int xx = x0; xx < x1; ++xx) same += pure[size_t(c.tiles.at(xx, yy))] == f;
                    const int around = (y1 - y0) * (x1 - x0) - static_cast<int>(z.size());
                    if (same < .6 * std::max(1, around)) continue;
                    for (int p : z) groundTile(p % c.w, p / c.w, f);
                }
            }
    }

    /// felsen: last resort, impassable rocks where one could still build inside
    /// a mountain or gorge. Never on sand.
    void rocks(Mask tight, double goal = .04) {
        std::vector<const Stamp*> stamps;
        for (const Stamp& s : c.profile.generator.details) {
            if (std::max(s.w, s.h) > 4) continue;
            bool blocks = false;
            for (const StampTile& t : s.tiles) {
                int ct = t.cellType;
                if (ct < 0) {
                    const int mp = stampMapping(c, t);
                    if (mp >= 0 && size_t(mp) < m.mapCell.size()) ct = m.mapCell[size_t(mp)];
                }
                blocks = blocks || ct == kImpassable1 || ct == kImpassable2;
            }
            if (blocks) stamps.push_back(&s);
        }
        const int sand = c.profile.findGround("san");
        const Grid<int32_t> fam = grounds();
        for (size_t i = 0; i < tight.v.size(); ++i) if (fam.v[i] == sand && sand >= 0) tight.v[i] = 0;
        const int n = kBuildSquare, mid = n / 2, w = c.w, h = c.h;
        const size_t tightCells = tight.count();
        int fails = 0;
        while (!stamps.empty() && tightCells && fails < 60) {
            std::vector<int64_t> s(size_t(w + 1) * (h + 1), 0);
            Grid<uint8_t> types(w, h);
            for (size_t i = 0; i < types.v.size(); ++i) types.v[i] = static_cast<uint8_t>(c.cells.v[i] & 31);
            const Mask free = passableMask(types);
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    s[size_t(y + 1) * (w + 1) + x + 1] = free.at(x, y) + s[size_t(y) * (w + 1) + x + 1] +
                                                         s[size_t(y + 1) * (w + 1) + x] - s[size_t(y) * (w + 1) + x];
                }
            std::vector<std::pair<int, int>> spots;
            for (int y = 0; y + n <= h; ++y)
                for (int x = 0; x + n <= w; ++x) {
                    const int64_t v = s[size_t(y + n) * (w + 1) + x + n] - s[size_t(y) * (w + 1) + x + n] -
                                      s[size_t(y + n) * (w + 1) + x] + s[size_t(y) * (w + 1) + x];
                    if (v == n * n && tight.at(x + mid, y + mid)) spots.emplace_back(y + mid, x + mid);
                }
            if (double(spots.size()) <= goal * double(tightCells) / 4) break;
            shuffle(spots, rng);
            spots.resize(std::min<size_t>(40, spots.size()));
            std::vector<std::pair<int, int>> placed;
            for (const auto& [y, x] : spots) {
                bool close = false;
                for (const auto& [a, b] : placed) close = close || (std::abs(y - a) < 8 && std::abs(x - b) < 8);
                if (close) continue;
                const Stamp& b = *stamps[size_t(rng.integers(0, int64_t(stamps.size())))];
                const int y0 = y - b.h / 2, x0 = x - b.w / 2;
                if (y0 < 0 || x0 < 0 || y0 + b.h > h || x0 + b.w > w) continue;
                bool walls = false;
                for (int yy = y0; yy < y0 + b.h; ++yy)
                    for (int xx = x0; xx < x0 + b.w; ++xx) walls = walls || wall[size_t(c.tiles.at(xx, yy))];
                if (walls || !seamFits(c, b, x0, y0)) continue;
                if (!placeStamp(c, bm, b, x0, y0)) continue;
                placed.emplace_back(y, x);
            }
            fails = placed.empty() ? fails + 1 : 0;
        }
    }
};

/// vulkane: stamps the volcanoes on their reserved sites; around a site the
/// frame's single foreign tiles take the most common base tile. Returns the centres.
std::vector<Point> stampVolcanoes(const Sketch& sk, Canvas& c, BlendMap& bm, Finisher& fin) {
    const int w = c.w, h = c.h;
    Grid<int8_t> kind(w, h);
    for (size_t i = 0; i < kind.v.size(); ++i) kind.v[i] = extra::tileKind(c.tiles.v[i]);
    std::vector<Point> out;
    const char* names[3][2] = {{"rocvolc2", nullptr}, {"rocvolc3", "rocvolc1"}, {"rocvolc4", nullptr}};
    for (const Sketch::Site& s : sk.volcanoes) {
        std::vector<const char*> order;
        for (const char* n : names[s.size]) if (n) order.push_back(n);
        if (s.size == 1 && !s.lava) std::reverse(order.begin(), order.end());
        for (const char* name : order) {
            const Stamp* st = nullptr;
            for (const Stamp& v : c.profile.generator.volcanoes) if (v.name == name) st = &v;
            if (!st) continue;
            const int8_t want = (std::string(name) == "rocvolc3" || std::string(name) == "rocvolc4") ? extra::kLava : extra::kRock;
            const int bw = st->w, bh = st->h;
            bool found = false;
            double bestFit = -1;
            int bestNear = 0, by = 0, bx = 0;
            for (int dy = -6; dy <= 6; ++dy)
                for (int dx = -6; dx <= 6; ++dx) {
                    const int y0 = 2 * s.y + 1 - bh / 2 + dy, x0 = 2 * s.x + 1 - bw / 2 + dx;
                    if (y0 < 2 || x0 < 2 || y0 + bh + 2 > h || x0 + bw + 2 > w) continue;
                    int same = 0, all = 0;
                    bool blocked = false;
                    for (int y = y0 - 1; y < y0 + bh + 1; ++y)
                        for (int x = x0 - 1; x < x0 + bw + 1; ++x) {
                            same += kind.at(x, y) == want;
                            all += 1;
                            blocked = blocked || fin.wall[size_t(c.tiles.at(x, y))];
                        }
                    const double fit = std::nearbyint(100.0 * same / all) / 100.0;
                    if (blocked || double(same) / all < .85) continue;
                    const int near = -(std::abs(dy) + std::abs(dx));
                    if (!found || fit > bestFit || (fit == bestFit && near > bestNear)) {
                        found = true; bestFit = fit; bestNear = near; by = y0; bx = x0;
                    }
                }
            if (!found) continue;
            // The most common base tile of that kind on the map.
            std::map<int, int> count;
            for (size_t i = 0; i < kind.v.size(); ++i) if (kind.v[i] == want) count[c.tiles.v[i]] += 1;
            int base = -1, most = 0;
            for (const auto& [t, n] : count) if (n > most) { most = n; base = t; }
            if (base >= 0)
                for (int y = by - 1; y < by + bh + 1; ++y)
                    for (int x = bx - 1; x < bx + bw + 1; ++x)
                        if (kind.at(x, y) != want) {
                            fin.put(x, y, base);
                            kind.at(x, y) = want;
                        }
            if (!placeStamp(c, bm, *st, bx, by)) continue;
            for (int y = by; y < by + bh; ++y)
                for (int x = bx; x < bx + bw; ++x) kind.at(x, y) = extra::kOther;
            out.emplace_back(bx + bw / 2, by + bh / 2);
            break;
        }
    }
    return out;
}

/// deko.verzieren: craters, cracks and debris from the game's tile groups,
/// each on its own ground and only where its seam fits; debris comes as crash sites.
void decorate(Canvas& c, BlendMap& bm, const LearnedModel& m, const Params& p, Mask& blocked, Rng& rng) {
    const int w = c.w, h = c.h;
    const char* kinds[3] = {"crater", "crack", "debris"};
    const double density[3] = {36, 16, 7};
    const double strength[3] = {p.craters, p.cracks, p.debris};
    const int rockGround = c.profile.findGround("roc");
    auto place = [&](const Stamp& s, int x, int y) {
        if (y < 1 || x < 1 || y + s.h + 1 > h || x + s.w + 1 > w) return false;
        for (int yy = y - 1; yy < y + s.h + 1; ++yy)
            for (int xx = x - 1; xx < x + s.w + 1; ++xx) {
                if (blocked.at(xx, yy)) return false;
                const int t = c.tiles.at(xx, yy);
                if (s.ground == rockGround ? extra::tileKind(t) != extra::kRock : m.mapGround[size_t(t)] != s.ground) return false;
            }
        if (!seamFits(c, s, x, y) || !placeStamp(c, bm, s, x, y)) return false;
        for (int yy = y; yy < y + s.h; ++yy)
            for (int xx = x; xx < x + s.w; ++xx) blocked.at(xx, yy) = 1;
        return true;
    };
    for (int k = 0; k < 3; ++k) {
        std::vector<const Stamp*> list;
        for (const Stamp& s : c.profile.generator.decorations) if (s.kind == kinds[k]) list.push_back(&s);
        const int target = static_cast<int>(std::nearbyint(density[k] * std::max(0.0, strength[k]) * w * h / (128.0 * 128.0)));
        int n = 0;
        for (int tries = 0; tries < target * 40 && n < target && !list.empty(); ++tries) {
            if (k == 2) {
                // A crash site: a centre with pieces around it.
                if (w < 17 || h < 17) break;
                const int cy = static_cast<int>(rng.integers(8, h - 8)), cx = static_cast<int>(rng.integers(8, w - 8));
                const int fam = m.mapGround[size_t(c.tiles.at(cx, cy))];
                std::vector<const Stamp*> parts;
                for (const Stamp* s : list) if (fam >= 0 && s->ground == fam) parts.push_back(s);
                if (parts.empty()) continue;
                int placed = 0;
                const int pieces = static_cast<int>(rng.integers(4, 9)) * 6;
                for (int q = 0; q < pieces; ++q) {
                    const Stamp& s = *parts[size_t(rng.integers(0, int64_t(parts.size())))];
                    const int y = cy + static_cast<int>(rng.normal() * 3.5) - s.h / 2;
                    const int x = cx + static_cast<int>(rng.normal() * 3.5) - s.w / 2;
                    placed += place(s, x, y);
                    int busy = 0, all = 0;
                    for (int yy = std::max(0, cy - 6); yy < std::min(h, cy + 7); ++yy)
                        for (int xx = std::max(0, cx - 6); xx < std::min(w, cx + 7); ++xx) { busy += blocked.at(xx, yy); ++all; }
                    if (busy > .35 * all) break;
                }
                n += placed >= 2;
            } else {
                const Stamp& s = *list[size_t(rng.integers(0, int64_t(list.size())))];
                if (h - s.h - 1 <= 1 || w - s.w - 1 <= 1) continue;
                const int y = static_cast<int>(rng.integers(1, h - s.h - 1)), x = static_cast<int>(rng.integers(1, w - s.w - 1));
                n += place(s, x, y);
            }
        }
    }
}

}  // namespace

/// Map chunks of the painting, from the map size only (never from the thread
/// count): spots are repaired in parallel once a side exceeds 128 cells
/// (up to 128 x 128 one after another, as before), open areas are filled in
/// 128-cell chunks once a side exceeds 256 cells.
static void chunkSizes(int w, int h, int& spot, int& fill, int& overlap) {
    const char* e = std::getenv("OM_MAPGEN_CHUNKS");   // measuring only: "spot,fill[,overlap]"
    if (e && *e) {
        spot = std::atoi(e);
        const char* c = std::strchr(e, ',');
        fill = c ? std::atoi(c + 1) : 0;
        const char* o = c ? std::strchr(c + 1, ',') : nullptr;
        if (o) overlap = std::atoi(o + 1);
        return;
    }
    spot = std::max(w, h) > 128 ? 64 : 0;
    fill = std::max(w, h) > 256 ? 128 : 0;
}

Result paintMap(const Profile& profile, const LearnedModel& m, const Params& p, const Sketch& sk, int quality,
                nn::Pool& pool, const ProgressFn& progress) {
    Rng rng = stream(p.seed, 62);
    std::optional<timing::Scope> stage;
    stage.emplace("paint: setup");
    Painter painter(profile, m, sk, p, pool, progress);
    const int w = painter.w, h = painter.h;
    chunkSizes(w, h, painter.spotChunk, painter.fillChunk, painter.fillOverlap);
    painter.fillOverlap = tuneKnob("OM_Q_OVERLAP", painter.fillOverlap);
    // A repaired spot sees this many cells around it. Fast uses 6 (oml#15: about
    // 16 % less work, no measurable loss of quality), good keeps 10.
    painter.spotRim = tuneKnob("OM_Q_SPOT_RIM", quality >= 2 ? 10 : 6);
    if (const char* e = std::getenv("OM_MAPGEN_LIVE")) painter.fillLive = std::max(1, std::atoi(e));   // measuring only
    Grid<int32_t> g(w, h, painter.open);
    stage.emplace("paint: fill");
    painter.fillChunked(g, rng, tuneKnob("OM_Q_FILL", quality >= 2 ? 24 : 6), .95, [](int) { return false; },
                        tuneKnob("OM_Q_RIM", 20), 0.0, .6);
    painter.done = .6;
    stage.emplace("paint: patch");
    painter.patch(g, rng);
    stage.emplace("paint: close gaps");
    if (p.coherence > 0) painter.closeGaps(g, rng);
    stage.emplace("paint: walls (scraps, terraces)");
    painter.done = .75;
    const double density = std::clamp(p.mountainDensity, 0.0, 1.0);
    const int rest = p.coherence > 0 ? 24 : 10;
    std::optional<timing::Scope> part;
    part.emplace("walls: scraps");
    painter.dropScraps(g, rng, rest);
    // With the large shape the mountain already has terraces; single steps only
    // if it is to become fully tight.
    if (p.coherence <= 0 || density >= .8) {
        Mask mountain(w, h);
        for (size_t i = 0; i < mountain.v.size(); ++i) mountain.v[i] = sk.zones.v[i] == 1;
        part.emplace("walls: terraces");
        painter.terraces(g, mountain, density, rng);
    }
    painter.done = .88;
    part.emplace("walls: scraps");
    painter.dropScraps(g, rng, rest);
    part.reset();
    stage.emplace("paint: patch");
    painter.patch(g, rng, 8);
    stage.emplace("paint: mend cliffs");
    painter.mendWalls(g, rng);
    stage.emplace("paint: north gaps");
    painter.bridgeNorthGaps(g, rng, tuneKnob("OM_Q_NGAPS", 3));
    stage.emplace("paint: base pattern");
    if (painter.rock) painter.basePattern(g, rng);
    painter.done = .95;
    painter.check();
    const double unknownPairs = double(painter.wrongCount(g, 0, 0, w, h));

    // --- finishing
    stage.emplace("finish: blend, objects, volcanoes");
    Canvas c(profile, w, h);
    for (size_t i = 0; i < g.v.size(); ++i) {
        const int t = m.vocabMapping[size_t(g.v[i])];
        c.tiles.v[i] = t;
        c.cells.v[i] = m.mapCell[size_t(t)];
    }
    const std::vector<om_mapping> table = standardTable(profile);
    std::vector<uint16_t> init(c.tiles.v.begin(), c.tiles.v.end());
    BlendMap bm(profile, w, h, table.data(), static_cast<int>(table.size()), init.data());
    part.emplace("finish: specks");
    Finisher fin(m, c, bm, rng);
    fin.lavaRock = p.lavaRock > 0;
    fin.rockGround = profile.findGround("roc");
    fin.specks();
    const double goal = p.details * .06;
    const double share = double(fin.objectCount()) / double(w * h);
    part.emplace("finish: objects, rocks");
    fin.objects(share > 0 ? std::min(1.0, goal / share) : 0.0);
    if (p.learnedRocks) {
        Mask tight(w, h);
        for (size_t i = 0; i < tight.v.size(); ++i) tight.v[i] = sk.zones.v[i] == 1 || sk.zones.v[i] == 4;
        fin.rocks(tight);
    }
    const int more = static_cast<int>(std::nearbyint((goal - double(fin.objectCount()) / double(w * h)) * w * h));
    part.emplace("finish: details");
    if (more > 0 && goal > share) {
        Field fam(w, h);
        for (size_t i = 0; i < fam.v.size(); ++i) fam.v[i] = static_cast<int16_t>(m.mapGround[size_t(c.tiles.v[i])]);
        Mask wallNear(w, h);
        for (size_t i = 0; i < wallNear.v.size(); ++i) wallNear.v[i] = fin.wall[size_t(c.tiles.v[i])];
        Mask blocked = dilate4(wallNear, 1);
        for (size_t i = 0; i < blocked.v.size(); ++i) blocked.v[i] |= sk.zones.v[i] == 3 || sk.zones.v[i] == 4;
        scatterDetails(c, bm, fam, rng, more, blocked, Sym::None);
    }
    // Volcanoes on their reserved sites, then craters, cracks and debris.
    part.emplace("finish: volcanoes");
    const std::vector<Point> volcanoes = stampVolcanoes(sk, c, bm, fin);
    part.emplace("finish: decorate");
    {
        Mask wallNear(w, h);
        for (size_t i = 0; i < wallNear.v.size(); ++i) wallNear.v[i] = fin.wall[size_t(c.tiles.v[i])];
        Mask blocked = dilate4(wallNear, 1);
        const Mask obj = fin.objectMask();
        for (size_t i = 0; i < blocked.v.size(); ++i) blocked.v[i] |= obj.v[i];
        for (const Point& v : volcanoes)
            for (int y = std::max(0, v.second - 8); y < std::min(h, v.second + 9); ++y)
                for (int x = std::max(0, v.first - 8); x < std::min(w, v.first + 9); ++x) blocked.at(x, y) = 1;
        Rng r69 = stream(p.seed, 69);
        decorate(c, bm, m, p, blocked, r69);
    }

    part.reset();
    Result r;
    for (const Point& v : volcanoes) {
        std::vector<Point> zone;
        for (const Point& q : lavaZone(v, w, h, p.lavaZoneTiles, rng))
            if (!fin.wall[size_t(c.tiles.at(q.first, q.second))]) zone.push_back(q);
        if (!zone.empty()) r.lavaZones.push_back(std::move(zone));
    }
    r.volcanoes = volcanoes;
    r.tiles = c.tiles;
    r.cells = Grid<uint8_t>(w, h);
    for (size_t i = 0; i < r.cells.v.size(); ++i) r.cells.v[i] = static_cast<uint8_t>(c.cells.v[i] & 31);
    const Grid<uint8_t>& cells = r.cells;

    // --- report (_bericht)
    stage.emplace("finish: report, spawns");
    MountainReport& z = r.zones;
    zoneReport(cells, sk.plan, z);
    const Mask open = passableMask(cells);
    z.gorgesPassable = 0;
    for (const Cut& e : sk.plan.gorges) {
        Mask area = dilate4(e.area, 5);
        for (size_t i = 0; i < area.v.size(); ++i) area.v[i] = area.v[i] && open.v[i];
        const Mask a = dilate4(e.endA, 5), b = dilate4(e.endB, 5);
        // 4-neighbour flood from the first end
        Mask reach(w, h, 0);
        std::vector<int> stack;
        for (size_t i = 0; i < a.v.size(); ++i)
            if (a.v[i] && area.v[i]) { reach.v[i] = 1; stack.push_back(static_cast<int>(i)); }
        while (!stack.empty()) {
            const int q = stack.back();
            stack.pop_back();
            const int x = q % w, y = q / w;
            const int nb[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            for (const auto& d : nb) {
                const int nx = x + d[0], ny = y + d[1];
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                const size_t ni = size_t(ny) * w + nx;
                if (area.v[ni] && !reach.v[ni]) { reach.v[ni] = 1; stack.push_back(static_cast<int>(ni)); }
            }
        }
        bool through = false;
        for (size_t i = 0; i < b.v.size(); ++i) through = through || (b.v[i] && reach.v[i]);
        z.gorgesPassable += through;
    }
    const Mask area = largestArea(open);
    Mask zone1(w, h), zone2(w, h);
    for (size_t i = 0; i < zone1.v.size(); ++i) {
        zone1.v[i] = sk.zones.v[i] == 1;
        zone2.v[i] = sk.zones.v[i] == 2;
    }
    z.mountains = static_cast<int>(components(zone1).size());
    z.leaky = 0;
    const auto plateaus = components(zone2);
    z.plateaus = static_cast<int>(plateaus.size());
    z.unreachable = 0;
    for (const auto& e : plateaus) {
        size_t in = 0;
        for (int i : e) in += area.v[size_t(i)];
        z.unreachable += double(in) < .3 * double(e.size());
    }

    // --- spawns: with symmetry only where the mirror image is free too
    Grid<uint8_t> forSpawns = cells;
    if (p.symmetry != Sym::None) {
        Mask all = open;
        auto andImage = [&](bool fx, bool fy) {
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    if (!open.at(fx ? w - 1 - x : x, fy ? h - 1 - y : y)) all.at(x, y) = 0;
        };
        if (p.symmetry == Sym::MirrorX || p.symmetry == Sym::Quad) andImage(true, false);
        if (p.symmetry == Sym::MirrorY || p.symmetry == Sym::Quad) andImage(false, true);
        if (p.symmetry == Sym::Rot180 || p.symmetry == Sym::Quad) andImage(true, true);
        for (size_t i = 0; i < all.v.size(); ++i) if (!all.v[i]) forSpawns.v[i] = kImpassable1;
    }
    r.spawns = pickSpawns(forSpawns, p, rng);
    const double cellsAll = double(w) * h;
    r.passableShare = double(open.count()) / cellsAll;
    r.unknownPairs = unknownPairs;
    r.connected = connected(cells, r.spawns);
    size_t cliff = 0;
    for (uint8_t ct : cells.v) cliff += isCliff(ct);
    r.plateauShare = double(cliff) / cellsAll;
    r.detailShare = double(fin.objectCount()) / cellsAll;
    r.familyShare.assign(profile.grounds.size(), 0.0);
    for (int32_t t : c.tiles.v) {
        const int gr = m.mapGround[size_t(t)];
        if (gr >= 0 && size_t(gr) < r.familyShare.size()) r.familyShare[size_t(gr)] += 1.0 / cellsAll;
    }
    r.sketchWall = sk.wall;
    r.sketchGround = sk.ground;
    painter.done = 1.0;
    if (progress) progress(1.0);
    return r;
}

}  // namespace om::gen

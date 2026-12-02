// Stage timings of the learned generator, for measuring only: with the
// environment variable OM_MAPGEN_TIMES set (to anything but "0"), each stage
// adds its wall time, and om_mapgen_generate_learned prints a table to stderr
// at the end: seconds per stage, calls, and on Linux the peak resident memory
// of the process while the stage ran (the stages directly under "total"). Off by default; then a stage costs one branch.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace om::gen::timing {

inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("OM_MAPGEN_TIMES");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    return v;
}

/// Peak resident memory in MB since the last reset (Linux; 0 elsewhere).
inline double peakMb() {
#ifdef __linux__
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    double kb = 0;
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, "VmHWM:", 6) == 0) kb = std::atof(line + 6);
    std::fclose(f);
    return kb / 1024.0;
#else
    return 0;
#endif
}

/// Starts a new peak measurement (Linux: clear_refs 5 resets VmHWM to the current size).
inline void resetPeak() {
#ifdef __linux__
    if (FILE* f = std::fopen("/proc/self/clear_refs", "w")) {
        std::fputs("5", f);
        std::fclose(f);
    }
#endif
}

struct Entry {
    std::string name;
    double seconds = 0, peak = 0;
    int calls = 0;
    int depth = 0;
};

inline std::mutex& lock() {
    static std::mutex m;
    return m;
}
inline std::vector<Entry>& table() {
    static std::vector<Entry> t;
    return t;
}
inline int& depth() {
    static int d = 0;
    return d;
}
/// Highest peak of the finished stages since the outermost scope began.
inline double& runPeak() {
    static double p = 0;
    return p;
}

/// True while a thread runs a piece of a parallel stage (map chunks): its
/// scopes are not counted (the stage itself is timed on the generating thread).
inline bool& muted() {
    thread_local bool m = false;
    return m;
}
struct Mute {
    bool before = muted();
    Mute() { muted() = true; }
    ~Mute() { muted() = before; }
};

/// Times its lifetime under `name`; the outermost scope and the stages directly
/// in it also measure peak memory.
/// Only from the generating thread (or muted).
class Scope {
public:
    explicit Scope(const char* name) : name_(on() && !muted() ? name : nullptr) {
        if (!name_) return;
        const int d = depth()++;
        top_ = d <= 1;
        if (d == 0) runPeak() = 0;
        if (top_) {
            runPeak() = std::max(runPeak(), peakMb());
            resetPeak();
        }
        t0_ = std::chrono::steady_clock::now();
    }
    ~Scope() {
        if (!name_) return;
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
        const int d = --depth();
        double pk = 0;
        if (top_) {
            pk = peakMb();
            runPeak() = std::max(runPeak(), pk);
            if (d == 0) pk = runPeak();
        }
        std::lock_guard<std::mutex> lk(lock());
        for (Entry& e : table())
            if (e.name == name_) {
                e.seconds += s;
                e.calls += 1;
                if (pk > e.peak) e.peak = pk;
                return;
            }
        table().push_back(Entry{name_, s, pk, 1, d});
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    const char* name_;
    bool top_ = false;
    std::chrono::steady_clock::time_point t0_;
};

/// Prints and clears the table (stderr), with an optional note line under the
/// title. Flushes stderr: without a console (a GUI program on Windows) the
/// C runtime buffers it fully, and the table would only appear at exit.
inline void report(const char* title, const std::string& note = {}) {
    if (!on()) return;
    std::lock_guard<std::mutex> lk(lock());
    std::fprintf(stderr, "== %s\n", title);
    if (!note.empty()) std::fprintf(stderr, "  %s\n", note.c_str());
    for (const Entry& e : table()) {
        std::fprintf(stderr, "  %*s%-*s %9.3f s %6d x", e.depth * 2, "", 36 - e.depth * 2, e.name.c_str(), e.seconds, e.calls);
        if (e.peak > 0) std::fprintf(stderr, "  peak %7.1f MB", e.peak);
        std::fprintf(stderr, "\n");
    }
    table().clear();
    std::fflush(stderr);
}

}  // namespace om::gen::timing

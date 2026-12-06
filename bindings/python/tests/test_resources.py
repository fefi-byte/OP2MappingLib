"""Resource placement tests (oml#25), run from the repository root after building:

    python -I bindings/python/tests/test_resources.py

1. The golden sites of tests/vectors/resources.json (shared with the C++
   tests): GeneratedMap.place_resources gives the same sites as
   om_mapgen_place_resources.
2. The rules, checked here on their own: every building window buildable,
   free, off the spawns' ground and reachable from every spawn (4-connected,
   world maps wrap in x); determinism; settings.
3. The ground rule (user, 06.12.): magma vents and both cells of their Magma
   Well on rock or lava rock only, fumaroles and their Geothermal Plant never
   on sand. The grounds per tile are worked out here straight from
   profiles/op2.json (tiles, cliff families, tileset fallback) and compared
   with tile_grounds().

Exit code: 0 if all checks pass, 1 if any fail.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "bindings" / "python"))

from op2maplib import (MapGenerator, Op2MapLibError, Profile, Regions, ResourceGround, ResourceKind,  # noqa: E402
                       place_resources, tile_grounds)

FAILURES = 0
BUILDABLE = {0, 2, 3, 4, 5, 7, 21}


def check(cond: bool, what: str) -> None:
    global FAILURES
    if not cond:
        FAILURES += 1
        print("  FAILED:", what)


def site_hash(sites) -> str:
    h = 1469598103934665603
    for s in sites:
        for v in (s.kind, s.x, s.y, s.yield_, s.variant, s.sides, s.spawn):
            h ^= v & 0xFFFFFFFF
            h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


GROUND_BIT = {"mud": 1, "roc": 2, "san": 4, "lav": 8, "veg": 16, "sno": 32}


def json_grounds(profile_json: dict) -> list[int]:
    """Ground bits per standard mapping index, read straight from the profile."""
    names = [t.lower() for t in profile_json["tilesets"]]
    by_tile, per_set = {}, {}
    for t in profile_json["tiles"]:
        b = GROUND_BIT.get(t.get("ground", ""), 0) if t["role"] != "transition" else \
            GROUND_BIT.get(t["a"], 0) | GROUND_BIT.get(t["b"], 0)
        by_tile[(t["ts"], t["img"])] = b
        per_set[t["ts"]] = per_set.get(t["ts"], 0) | b
    for t in profile_json.get("cliffs", {}).get("tiles", []):
        b = GROUND_BIT.get(t["family"], 0)
        by_tile.setdefault((t["ts"], t["img"]), b)
        per_set[t["ts"]] = per_set.get(t["ts"], 0) | b
    assert len(names) == len(set(names))
    return [by_tile.get((ts, img), per_set.get(ts, 0)) for ts, img in profile_json["standardMapping"]]


def ground_breaks(m, sites, std_grounds) -> int:
    """Vents / fumaroles whose building cells break the ground rule."""
    bad = 0
    for s in sites:
        if s.kind < ResourceKind.MAGMA_VENT:
            continue
        for b in (0, 1):
            if not s.sides & (1 << b):
                continue
            for x in ((s.x - 1, s.x) if b == 0 else (s.x, s.x + 1)):
                g = std_grounds[m.tiles[s.y * m.width + x % m.width]]
                if s.kind == ResourceKind.MAGMA_VENT:
                    ok = g != 0 and g & ~(ResourceGround.ROCK | ResourceGround.LAVA_ROCK) == 0
                else:
                    ok = g != 0 and not g & ResourceGround.SAND
                bad += 0 if ok else 1
    return bad


def verify(m, sites, clearance=6, margin=2) -> int:
    w, h = m.width, m.height
    wrap = w >= 512
    reg = Regions.find(w, h, m.cell_types, flags=2 if wrap else 0)   # 4-connected
    main = reg.region_at(*m.spawns[0]) if m.spawns else 0
    blocked = set()
    for zone in m.lava_zones:
        blocked.update(zone)
    for vx, vy in m.volcanoes:
        blocked.update((vx + dx, vy + dy) for dx in range(-2, 3) for dy in range(-2, 3))
    bad = 0
    owner = {}
    for i, s in enumerate(sites):
        if s.sides not in (1, 2, 3):
            bad += 1
            continue
        for b in (0, 1):
            if not s.sides & (1 << b):
                continue
            x0 = s.x - 2 if b == 0 else s.x - 1
            for y in range(s.y - 1, s.y + 2):
                for x in range(x0, x0 + 4):
                    if not (margin <= y <= h - 1 - margin) or (not wrap and not margin <= x <= w - 1 - margin):
                        bad += 1
                        continue
                    xx = x % w
                    c = m.cell_types[y * w + xx]
                    ok = (c in BUILDABLE and (xx, y) not in blocked and reg.region_at(xx, y) == main)
                    for sx, sy in m.spawns:
                        dx = abs(xx - sx)
                        if wrap:
                            dx = min(dx, w - dx)
                        ok = ok and dx * dx + (y - sy) ** 2 > clearance * clearance
                    if owner.get((xx, y), i) != i:
                        ok = False
                    owner[(xx, y)] = i
                    bad += 0 if ok else 1
    reg.close()
    return bad


def main() -> int:
    prof_text = (REPO / "profiles" / "op2.json").read_text()
    prof = Profile(prof_text)
    std_grounds = json_grounds(json.loads(prof_text))
    lib_grounds = tile_grounds(prof, prof.standard_mapping())
    check(lib_grounds == std_grounds, "tile_grounds matches the profile JSON")
    print("tile grounds:", sum(1 for g in std_grounds if g), "of", len(std_grounds), "known,",
          sum(1 for g in std_grounds if g & ResourceGround.SAND), "with sand")

    # 1. Golden sites, shared with the C++ tests.
    vec = json.loads((REPO / "tests" / "vectors" / "resources.json").read_text())
    mp = vec["map"]
    g = MapGenerator(mp["template"], width=mp["width"], height=mp["height"], spawns=mp["spawns"], seed=mp["seed"])
    m = g.generate(prof)
    sites, stats = m.place_resources(prof, seed=vec["resource_seed"])
    print("golden", site_hash(sites), "expected", vec["hash"])
    check(site_hash(sites) == vec["hash"], "golden hash")
    check(verify(m, sites) == 0, "golden map rules")
    check(ground_breaks(m, sites, std_grounds) == 0, "golden ground rule")
    check(stats["missing"] == 0 and stats["fair_missing"] == 0, "golden counts")

    # 2. Rules on a few maps, determinism, settings.
    for tpl, w, h, n, mountains in (("plains", 64, 64, 2, 0), ("canyon", 128, 128, 4, 0.12),
                                    ("plains", 512, 256, 4, 0), ("ice", 256, 128, 2, 0.1),
                                    ("desert", 256, 128, 2, 0), ("newterra", 128, 128, 2, 0)):
        g = MapGenerator(tpl, width=w, height=h, spawns=n, seed=4)
        if mountains:
            g.set("mountains", mountains)
        m = g.generate(prof)
        sites, stats = m.place_resources(prof, seed=4, ore_cluster=0.8, vents_count=6, fumaroles_count=6)
        again, _ = m.place_resources(prof, seed=4, ore_cluster=0.8, vents_count=6, fumaroles_count=6)
        check(site_hash(sites) == site_hash(again), f"{tpl} {w}x{h}: deterministic")
        check(verify(m, sites) == 0, f"{tpl} {w}x{h}: rules")
        check(ground_breaks(m, sites, std_grounds) == 0, f"{tpl} {w}x{h}: ground rule")
        check(stats["missing"] == 0, f"{tpl} {w}x{h}: nothing missing")
        kinds = [sum(1 for s in sites if s.kind == k) for k in range(4)]
        check(sum(1 for s in sites if s.spawn >= 0) == 3 * n, f"{tpl} {w}x{h}: 3 fair sites per spawn")
        print(f"  {tpl:8} {w}x{h}: {len(sites)} sites {kinds}, missing {stats['missing']:.0f}")

    # All sand: ore yes, no vent and no fumarole (reported as missing).
    sand = [ResourceGround.SAND] * (64 * 64)
    sites, stats = place_resources(64, 64, [0] * 4096, [(32, 32)], grounds=sand, fair=0, seed=2)
    check(stats["placed_common"] > 0 and stats["placed_vents"] == 0 and stats["placed_fumaroles"] == 0,
          "sand: no vents or fumaroles")
    check(stats["missing"] == stats["wanted_vents"] + stats["wanted_fumaroles"] > 0, "sand: reported missing")
    sites, _ = place_resources(32, 32, [0] * 1024, [(16, 16)], fair=0, ore_count=40, ore_yield_by_mission=1)
    check(all(s.yield_ == -1 and s.variant == -1 for s in sites), "yield left to the mission")
    check(all(s.kind != ResourceKind.MAGMA_VENT or s.yield_ == -1 for s in sites), "vents have no yield")
    try:
        place_resources(8, 8, [0] * 64, nonsense=1)
        check(False, "unknown setting raises")
    except Op2MapLibError:
        pass

    if FAILURES:
        print(f"{FAILURES} check(s) FAILED")
        return 1
    print("all resource checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

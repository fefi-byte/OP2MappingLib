"""Preview pictures of the resource placement (oml#25), not a test.

    python -I tools/resources_preview.py <output folder> [--learned]

Generates a few maps (classic, and with --learned the learned generator),
places resources with om_mapgen_place_resources' rules (through the Python
binding) and draws them over the cell types and grounds: dark = impassable,
dark grey = cliff, red = lava-possible/blocked, passable ground by its ground (sand
pale yellow, rock grey-blue, lava rock dark violet, mud brown, snow white-ish,
vegetation green; the ground rule of vents and fumaroles); spawns white with their free circle; common ore
yellow, rare ore magenta, magma vents orange, fumaroles cyan, each with its
building window(s) outlined; fair sites have a white dot. Needs Pillow.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bindings" / "python"))

from PIL import Image, ImageDraw  # noqa: E402

from op2maplib import LearnedModel, LearnedQuality, MapGenerator, Profile, tile_grounds  # noqa: E402

sys.path.insert(0, str(REPO / "bindings" / "python" / "tests"))
from test_resources import ground_breaks, json_grounds, verify  # noqa: E402  (the rules, checked independently)

PASSABLE = {0, 2, 3, 4, 5, 7, 21, 22, 26, 27, 28, 29, 30, 31}
KIND_COLOUR = {0: (255, 220, 0), 1: (230, 0, 230), 2: (255, 110, 0), 3: (0, 230, 255)}


GROUND_COLOUR = [(4, (200, 185, 120)), (8, (70, 40, 80)), (2, (110, 115, 130)), (32, (215, 215, 225)),
                 (16, (70, 110, 55)), (1, (115, 90, 60))]   # first matching bit wins (sand before rock)


def cell_colour(c: int, g: int) -> tuple[int, int, int]:
    if c in (8, 9, 10):
        return (80, 80, 80)                 # cliffs
    if c == 25:
        return (200, 40, 0)                 # lava
    if c in PASSABLE:
        f = 1.0 if c in (0, 7, 21) else 0.85   # slow and medium ground a little darker
        for bit, col in GROUND_COLOUR:
            if g & bit:
                return tuple(int(v * f) for v in col)
        return (150, 150, 0)                # unknown ground
    return (35, 32, 30)                     # impassable


def draw(m, sites, stats, path: Path, title: str, grounds) -> None:
    w, h = m.width, m.height
    s = max(1, min(6, 768 // max(w, h)))
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = cell_colour(m.cell_types[y * w + x], grounds[m.tiles[y * w + x]])
    for zone in m.lava_zones:
        for x, y in zone:
            px[x, y] = (150, 50, 30)
    img = img.resize((w * s, h * s), Image.NEAREST)
    d = ImageDraw.Draw(img)
    for i, (x, y) in enumerate(m.spawns):
        r = 6 * s
        d.ellipse([(x + .5) * s - r, (y + .5) * s - r, (x + .5) * s + r, (y + .5) * s + r], outline=(255, 255, 255))
        d.rectangle([x * s - s, y * s - s, x * s + 2 * s, y * s + 2 * s], fill=(255, 255, 255))
    for site in sites:
        col = KIND_COLOUR[site.kind]
        for b in (0, 1):
            if site.sides & (1 << b):
                x0 = site.x - 2 if b == 0 else site.x - 1
                d.rectangle([x0 * s, (site.y - 1) * s, (x0 + 4) * s - 1, (site.y + 2) * s - 1], outline=col)
        d.rectangle([site.x * s, site.y * s, site.x * s + s - 1, site.y * s + s - 1], fill=col)
        if site.spawn >= 0 and s >= 3:
            d.point([(site.x + .5) * s, (site.y + .5) * s], fill=(255, 255, 255))
    d.text((4, 4), title, fill=(255, 255, 255))
    d.text((4, 16), "missing %d, fair spread %d" % (stats["missing"], stats["fair_spread"]), fill=(255, 255, 255))
    img.save(path)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    prof_text = (REPO / "profiles" / "op2.json").read_text()
    prof = Profile(prof_text)
    grounds = tile_grounds(prof, prof.standard_mapping())
    std_grounds = json_grounds(__import__("json").loads(prof_text))
    jobs = [
        ("klassisch_plains_128_2sp", "plains", 128, 128, 2, {}, {}),
        ("klassisch_canyon_128_4sp_quad", "canyon", 128, 128, 4, {"symmetry": 4, "cliffs": 0.25}, {}),
        ("klassisch_berge_256x128", "plains", 256, 128, 2, {"mountains": 0.14, "plateaus": 1}, {}),
        ("klassisch_felder_256x128", "plains", 256, 128, 2, {"mountains": 0.14},
         {"ore_cluster": 0.9, "ore_count": 14}),
        ("klassisch_verstreut_256x128", "plains", 256, 128, 2, {"mountains": 0.14},
         {"ore_cluster": 0.0, "ore_count": 14}),
        ("klassisch_welt_512x256_4sp", "plains", 512, 256, 4, {"mountains": 0.1}, {}),
        ("klassisch_1024x512_8sp", "plains", 1024, 512, 8, {}, {}),
        ("klassisch_wueste_256x128_viele_schlote", "desert", 256, 128, 2, {}, {"vents_count": 8, "fumaroles_count": 8}),
        ("klassisch_newterra_256_viele_schlote", "newterra", 256, 256, 4, {}, {"vents_count": 8, "fumaroles_count": 8}),
    ]
    learned = "--learned" in sys.argv
    model = LearnedModel.from_file(REPO / "profiles" / "op2-net.bin") if learned else None
    if learned:
        jobs += [
            ("gelernt_128_2sp_s3", "learned", 128, 128, 2, {}, {}),
            ("gelernt_128_4sp_s5", "learned", 128, 128, 4, {}, {}),
            ("gelernt_256x128_2sp_s7", "learned", 256, 128, 2, {}, {}),
        ]
    for name, tpl, w, h, n, ms, rs in jobs:
        seed = int(name.rsplit("_s", 1)[1]) if "_s" in name and name.rsplit("_s", 1)[1].isdigit() else 3
        g = MapGenerator(tpl, width=w, height=h, spawns=n, seed=seed)
        for k, v in ms.items():
            g.set(k, v)
        m = g.generate_learned(prof, model, LearnedQuality.FAST) if tpl == "learned" else g.generate(prof)
        sites, stats = m.place_resources(prof, seed=seed, **rs)
        title = f"{name} seed {seed}: {len(sites)} sites"
        draw(m, sites, stats, out / f"{name}.png", title, grounds)
        print(title, "missing", int(stats["missing"]), "fair_missing", int(stats["fair_missing"]),
              "connected", int(stats["spawns_connected"]), "rule breaks", verify(m, sites),
              "ground breaks", ground_breaks(m, sites, std_grounds))
    return 0


if __name__ == "__main__":
    sys.exit(main())

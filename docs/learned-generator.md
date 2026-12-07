# The learned map generator

`om_mapgen_generate_learned` makes maps in the style of the original Outpost 2
maps. It is fefi-byte's learned generator from op2-codegen-editor
(`mapview/mapgen_netz.py` and its parts `mapgen_netz_waende.py`,
`mapgen_netz_gross.py`, `mapgen_netz_fels.py`, `mapgen_netz_deko.py`, version
0.12.0), ported to C++ with a small inference engine of its own, so the library
still has no dependencies.

## What it does

Two small neural networks, trained by fefi-byte on 61 maps (the campaign and
multiplayer maps plus OPU's maps):

1. **Sketch network** (0.7 million weights). Lays out walls and grounds on a
   half-resolution grid: per sketch cell a wall (none, or the direction it
   falls towards: E, SE, S, SW, W, NW, N, NE) and a ground (mud, rock, sand,
   vegetation). It is guided by zones:
   - *tight*: mountains and gorges, where no building should fit;
   - *building ground*: plateaus, valleys, and large free areas whose share
     follows the `cliffs` setting;
   - *any*: the rest.
2. **Tile network** (1.3 million weights). Paints the map tile by tile from
   the sketch, choosing among 1442 tiles. Only tile pairs that occur side by
   side in the training maps are placed.

The zones come from the mountain planner (`mountains`, `mountain_density`,
`gorges`, `valleys`, `plateaus`; see `src/mapgen/mountains.cpp`), planned on a
world 32 cells larger than the map on every side, so walls run off the map edge
as in the originals.

Steps (`src/mapgen/learned_sketch.cpp`, `learned_tiles.cpp`, `learned_extra.cpp`):

1. **Zones** on the larger world, then the zone guide per sketch cell, and one
   ground per mountain (mud, sand in 6 % of cases as in the originals).
   **Large shape** (`coherence`): the sketch network only sees its
   surroundings, so a height plan of the whole map is made first — uplands and
   basins from soft noise, rastered coarsely so their rims run in straight
   steps as in the originals. The rims become fixed wall cells the network has
   to draw around; small uplands stay closed, large ones get ramps. Mountains
   get nested terraces, and small closed hills are added. `calm_terrain` makes
   the plan larger-scale, drops short cliffs and leaves more building ground
   away from the large lines. A **gradient** biases the network's ground choice
   per place and moves mountains, uplands and basins to the rugged end; on the
   flat end large-shape lines and the network's own cliffs are thinned out.
2. **Sketch**: 16 rounds, cells drawn in random order (most-certain-first would
   leave the map empty: "no wall" is the safest guess almost everywhere). Zones
   are strengthened by comparing with a run without zones; the ground shares
   are steered towards the terrain mix. On maps up to 128x128 two sketches are
   drawn and the one closer to the wanted wall share is kept. With
   `biome_calm` a draft comes first: its grounds are merged into large areas by
   a diffusion that walls block (so borders snap to cliffs), weights corrected
   until the shares match again, then bent with soft noise away from walls; the
   real sketch is drawn on these grounds.
3. **Wall clean-up**: wall cells are joined into chains, short gaps are closed,
   snippets dropped, chains extended inside tight zones; parallel north edges
   (one cell thick) are thinned; every wall and its rim get one ground (with
   `biome_calm` only the wall's own 4x4 blocks are put on dirt or sand, since
   in the originals almost a third of the biome borders run along a cliff).
4. **Symmetry** mirrors the sketch, turning wall directions with it. Then the
   volcano sites are reserved (rock for small volcanoes, a lava core for medium
   and large ones; in the base half and mirrored) and the **lava cores** are
   planned in the rock areas (`lava_rock`: chance and size per area as in the
   originals, following the area's shape). Then the sketch is cut out of the
   world.
5. **Painting**: open cells are filled over several rounds, certain ones first,
   each from the tile network's probabilities, restricted to tiles that fit the
   neighbours already set; dead ends are reopened. With lava rock the tile
   probabilities follow the lava plan (rock, lava rock, the transition tiles at
   the core's rim) and the five base patterns' areas, and rock never touches
   lava rock without a transition tile. Unknown tile pairs are repainted spot
   by spot; with the large shape, sketch walls left without a wall tile (the
   network likes to skip thin north edges) are repainted with a growing pull
   towards wall tiles. Tiny wall bits are painted over, and building ground
   left inside mountains gets an extra terrace (with the large shape only from
   `mountain_density` 0.8). Unknown pairs left at a cliff tile (they show as
   a cliff cut off along a tile edge, the pieces offset) are mended last:
   repainted wider, else the sketch wall is dropped there so the cliff ends
   properly (see "Cliff seams"). Rock and lava rock are finally laid in the
   brush patterns of the original editors.
6. **Finishing**: specks of a foreign ground dissolve, scatter objects are
   thinned to the `details` setting, rocks and craters close the last building
   spots in mountains and gorges (`learned_rocks`). The volcanoes are stamped
   on their sites (single foreign tiles in the frame become the most common
   base tile), then craters, cracks and debris from the game's tile groups
   (profile section `generator.decorations`), each only on its ground and where
   its seam fits; debris comes as crash sites. Thinning keeps objects that
   touch a cliff tile (plain ground there would cut the cliff off). Lava-possible
   zones, spawn points.

Quality levels: *sketch* stops after step 4 (for a quick preview), *fast*
paints in 6 rounds, *good* in 24 (fewer odd spots, about 1.5x slower).
A repaired spot (patch, close gaps) sees a rim of 6 cells around it in
*fast* and 10 in *good*: the smaller rim saves about 16 % of the work at no
measurable loss of quality (oml#15: 256x256, seeds 1-6, profile distance to
the originals 0.385 against 0.382, unknown pairs within the noise).
*Sketch* and *fast* run the networks in int8 (see "int8 networks"), *good*
keeps the float networks.

## Large maps: painting in chunks

On large maps the painting runs in map chunks, so that the threads have
independent work and the network never runs over the whole map at once
(`src/mapgen/learned_tiles.cpp`, `chunkSizes`, `fillChunked`, `forSpots`):

- **Filling** (the first painting, and the repainting after dropping wall
  scraps and drawing terraces) goes chunk by chunk in 128x128-cell chunks
  once a side is longer than 256 cells. The chunks are painted in four
  phases (chunk column and row even/odd); the chunks of one phase do not
  touch, so they run in parallel. A chunk works on itself grown by 24 cells
  (the overlap): it fills the open cells there and may reopen dead ends
  there, also in chunks of earlier phases, which it otherwise sees as fixed
  neighbours. So its border tiles fit theirs, and a wall that ends at the
  seam can still be mended on both sides. A chunk reads at most 47 cells
  beyond itself (overlap 24, window rim 20, rounded); two chunks of the same
  phase lie a chunk (128 cells) apart, more than both their reaches.
- **Repairs** (unknown tile pairs, holes in the sketched walls) go by spot
  as before; once a side is longer than 128 cells the spots run in parallel
  (`forSpots`, since oml#14). A spot reads at most `reach` cells beyond its
  box (patching: grow + 14, closing gaps: 16, mending cliffs: grow + 14) and
  writes at most its grow (1-4 cells, closing gaps 2, mending cliffs grow + 3:
  a dropped sketch wall changes the masks within 3 cells and the sketch
  features within 2). Two spots whose boxes lie more than read +
  write reach apart cannot see each other; nearer ones keep their list
  order: a spot starts as soon as every earlier spot near it is done (a
  dependency graph built over 64-cell buckets). Every spot draws from a
  random stream of its own (seed, call, spot) and runs on one thread; of
  the ready spots the largest box goes first. The map is the one the spots
  would give one after another in list order, on any thread count and with
  any timing. Until oml#14 the spots were grouped into 64x64-cell chunks in
  four phases of chunks that do not touch; each phase waited for its
  heaviest chunk, so on average only about 7 chunks ran at once (oml#7) and
  more than 8 threads hardly helped.
- Every fill chunk draws from a random stream of its own (seed, call, chunk), and
  the chunk layout follows the map size only, never the thread count or the
  CPU. Each chunk gets a share of the threads; the network gives the same
  numbers on any thread count. So the map stays the same for any thread
  count (`tests/vectors/mapgen_learned_chunks.json`, 320x64, checked with
  1, 3 and 29 threads).
- Maps up to 128x128 stay one piece and are the same maps as before the
  chunks (the golden maps of 64x64 and 128x128 are unchanged). Small maps
  gain little from chunks (the repairs are a third of the time, the chunks of
  a 128x128 map would be four), and the editor's tests keep their hashes.
  Up to 256x256 only the repairs are chunked: a 256x256 map filled in
  128-cell chunks would run one chunk per phase, with a fifth more network
  work for the rims and no parallelism to win it back.

- At most 8 fill chunks (32-bit builds: 4) are painted at the same time
  (`fillLive`); each gets its share of the threads, the rest of the
  division one more each for the first chunks (15 threads, 8 live: seven
  with 2, one with 1), so every thread count uses all its threads. Every chunk holds a
  network window of its own (about 40 MB at 128 cells plus rims), so the
  peak memory does not grow with the thread count (1024x512: about 830 MB
  during the fill with 8, 670 MB with 4). One chunk uses its threads only
  poorly (small network layers, the sampling per cell is serial), so more
  chunks side by side are faster: 1024x512, 8 threads, fill 34 s with 4,
  27 s with 8 at once (oml#7). Which chunks run together does not change
  the map.

`OM_MAPGEN_CHUNKS=spot,fill[,overlap]` (spot: 0 = repairs one after another, any other
value = in parallel; fill: chunk size, `0,0` = no chunks)
overrides the sizes for measuring, `OM_MAPGEN_LIVE=n` the number of fill
chunks at the same time.

### Memory and the sketch

- Large network buffers (1 MiB and more) come straight from the system and
  go back to it (Linux: `mmap`, `src/mapgen/net.cpp`, `bigAlloc`). The C
  library would keep freed blocks in one heap per thread, so with 29 threads
  the process held on to far more than it used. Freed blocks are kept for
  reuse (fresh mappings cost page faults, about a fifth more time), up to
  256 bytes per map cell (16 to 128 MiB); they are returned at the end of
  each generator run.
- Network outputs that are written in full are not zeroed first.
- The tile network's sketch features (first computed for the whole map,
  then again where wall scraps are dropped or terraces drawn) are computed
  in 128-cell tiles, and after a change only in the 64-cell blocks near the
  changed cells. Each feature depends on the sketch within 2 cells only, so
  the values are the same as over the whole map.
- The sketch itself is not cut into chunks: its network normalises over the
  whole map (group norm), so chunks would change the large-scale shape of
  mountains and valleys. Its network instead runs faster (no zeroing, the
  per-cell softmax and the stride convolutions' rearranging in parallel);
  the maps stay the same.

All of this leaves every map as it was (same hashes). 1024x512, fast, seed 3:

| | 8 threads | 16 threads | 29 threads |
|---|---|---|---|
| time before | 95.6 s | 83.6 s | 81.7 s |
| time after | 88.5 s | 77.7 s | 75.2 s |
| peak memory before | 1133 MB | 1354 MB | 1614 MB |
| peak memory after | 767 MB | 760 MB | 769 MB |

512x512: 43.8 / 37.8 / 36.5 s, 529 / 547 / 548 MB (before 709 / 772 /
756 MB); 256x256: 15.4 / 15.3 / 16.1 s, 215 / 232 / 267 MB (as before).
Of the sketch of 1024x512 (about 20 s at 29 threads, before 30 s), the
network rounds take 12 s and the world plan (`planWorld`) 5 s; the world
plan's valley and gorge search now runs on the pool and takes about 0.5 s
(see "Speed on Windows" below).

Quality with and without chunks (`tools/quality_learned`, fast, 4 spawns,
8 threads; seeds 1-9 at 512x512, 1-12 at 256x256; figures per map):

| | unknown pairs | cliff pieces /10k cells | pieces under 30 cells | median piece |
|---|---|---|---|---|
| 256x256 one piece | 25.4 | 6.40 | 9.2 | 65.5 |
| 256x256 repairs chunked | 20.4 | 6.46 | 10.0 | 65.0 |
| 512x512 one piece | 79.6 | 5.08 | 19.7 | 85.4 |
| 512x512 chunks, no overlap | 88.9 | 5.52 | 24.1 | 76.6 |
| 512x512 chunks, overlap 24 | 80.9 | 5.18 | 23.0 | 85.9 |

Passable, plateau and build ground share, connected start positions and
tight mountains do not change. The extra unknown pairs and small cliff
pieces do not gather at the seams (about as many lie within 4 cells of a
chunk border as anywhere else); more likely the network seeing a chunk's
window instead of the whole map (group norm statistics) makes walls a
little more broken. The spread between seeds is large: per seed, overlap 24
gives +0.10 +- 0.11 pieces per 10k cells and +3 +- 2 small pieces against
one piece.

## Cliff seams (oml#18)

A cliff cut off along a straight tile edge, going on offset, is one tile pair
that does not fit. Two sources, neither from chunks or threads (the map is
the same on any thread count, see "Same map everywhere"):

- **Unknown pairs left at a cliff tile.** Patching repaints a spot and keeps
  it if the spot's box holds no more unknown pairs; where it cannot do better
  the last one stays, often in the middle of a cliff. Most of them sit where
  the sketch runs a wall on into another ground (mud into sand): no cliff
  tiles join two grounds. `mendWalls` repaints each such spot once more (grow
  3), then drops the sketch wall there (grow 4, 6, 8, as tiny wall bits are
  dropped) so the cliff ends with its end tiles. A spot is kept only with
  fewer unknown pairs at cliff tiles and no more unknown pairs. Patching and
  closing gaps no longer keep a spot that has more of them than before, and
  thinning keeps the objects at a cliff.
- **Pairs the training maps hold by a slip.** The network may set any pair
  of its training maps; 39 cliff pairs there show a clear jump in the tile
  graphics across the edge (mean RGB step over the 32 pixels of the edge
  more than 25 above the steps beside it) and occur in no map of the original
  game. `kBlockedPairs` (src/mapgen/learned_blocked.hpp) takes them out of
  the painter's pair tables.

Measured (template settings, threads 16; "cuts" = unknown pairs at a cliff
tile + blocked pairs, the first number before is the unknown pairs; "steps" =
tile edges at a cliff with a step over 25, per 1000 such edges; the original
maps have 0-3.4, mostly about 1.7):

| | cuts before | cuts after | steps before | steps after |
|---|---|---|---|---|
| 256x128, seeds 1-8, fast | 28 + 133 | 5 | 3.25 | 1.92 |
| 256x128, seeds 1-4, good | 30 + 60 | 1 | 3.65 | 1.94 |
| 1024x512, seed 3, fast | 128 + 273 | 17 | 2.92 | 1.71 |

Cost: mending takes about 2.3 s on 1024x512 fast (16 threads), the map
about 3 s more in all (74.4 -> 77.5 s, three runs each); 256x128 within
the noise.

## Short thin cliffs (oml#23)

Level north edges sometimes came out as short thin cliff pieces (one tile
high) with small gaps between them, often hanging at the ends of west/east
walls. Sources found in the sketch:

- **Thinning by chain length.** `thinNorthEdges` (parallel north edges 2-3
  cells apart: the shorter gives way) measured an edge by the length of its
  wall chain. A zigzag of short pieces, joined over diagonal cells, made a
  long chain and won over a long straight edge, even a line of the large
  shape; what stayed was the zigzag. Removing cell by cell also punched short
  holes into lines and left short remnants. Now the length is the run of
  north cells in the row, large-shape lines (`fixedWalls`) never give way, a
  north cell directly above or below another one counts as a parallel double
  too, and along each chain holes of up to 2 cells between kept cells are
  filled again and kept runs under 3 cells next to a removed part go.
- **Slanted cells on a level edge.** The blurred rim of the large shape gives
  a level top edge as NW NW N N NE NE; the network paints each slanted cell as
  a step with a short cliff blob. `straightenNorth` sets the cells inside a
  run of north cells in a row to N (large-shape lines before the network,
  network walls after tidying); NW/NE stay at the ends.
- **Gaps and bits.** `closeNorthGaps` fills up to 2 free sketch cells (rows
  y-1..y+1 without any wall) between two north edges of one line;
  `dropNorthBits` drops groups of at most 2 north cells (8-neighbour, = up to
  4 tiles) that are not part of a large-shape line.

The sketch is the place for this (the network then paints the line in one
piece); the tile stages showed that gaps and short pieces come from the first
fill, scraps removes many, patching, closing gaps and mending (oml#18) add
none. On the tiles one repair follows (second part, below).

Measured with `tools/quality_learned` (new columns `north_short/10k`,
`north_gaps/10k`; template settings as the editor's "netz", fast, threads 16):
north pieces (cell type 8, 8-neighbour) shorter than 4 tiles, and gaps of 1-4
free columns between two north pieces in the same or the next row (end caps
allowed, steps of slanted walls do not count). The 39 original maps have 8.3
short pieces and 1.7 gaps per 10k cells (short north pieces as such are
normal there: corners and steps). "breaks" = the step measure of oml#18
(tile edges at a cliff with an RGB step over 25), summed:

| | short before | short after | gaps before | gaps after | breaks before | breaks after |
|---|---|---|---|---|---|---|
| 256x128, seeds 1-16 | 860 (16.4/10k) | 774 (14.8/10k) | 124 | 123 | 365 | 348 |
| 1024x512, seeds 1-8 | 6858 (16.4/10k) | 5941 (14.2/10k) | 961 | 1029 | 3436 | 3370 |

Short pieces drop by 10-13 %, the breaks of oml#18 do not get worse; the
gaps stay. About half of the remaining gaps lie under a continuous north edge
of the sketch: the network leaves them while filling, and closing gaps does
not see them: `holes` looks for 2x2 blocks without any wall tile, and next
to a gap of 1-3 tiles the block mostly holds a tile of the end cap (6
instead of 4 rounds: no change).

**Second part: bridging north gaps on the tiles.** `bridgeNorthGaps` runs as
the last painting step, after mending (so it sees the final cliffs): it finds
the gaps with the same rule as `north_gaps` (`northGaps`), but only where the
sketch has a north edge (NW, N, NE) under every free column, and repaints
each spot (grown by 2) like closing gaps, pulling towards wall tiles 3, 6
and 12 times harder in its 3 rounds. A spot is kept with fewer such gaps in
its box and no more holes, unknown pairs or unknown pairs at a cliff
(oml#18), else its tiles go back. `OM_Q_NGAPS` sets the rounds (measuring
only). Gaps without a north edge in the sketch stay; looked at, they are
mostly tangles where several walls meet, not a level line torn apart.
Template settings, fast, against the first part:

| | short first part | short now | gaps first part | gaps now | breaks first part | breaks now |
|---|---|---|---|---|---|---|
| 256x128, seeds 1-16 | 774 | 744 | 123 | 76 | 348 | 344 |
| 1024x512, seeds 1-8 | 5941 | 5621 | 1029 | 484 | 3370 | 3382 |

The gaps drop by 40-53 % (1024x512: 2.45 -> 1.15 per 10k cells, the originals
1.7), short pieces by another 4-5 %, the breaks stay within noise (-1 %,
+0.4 %). The step costs about 1.5 s of about 95 s at 1024x512 seed 3; the
good quality is unchanged (its golden hash too).

## Cliffs across a ground change (oml#27)

Seed 3, 256x128 (editor template "netz"), around tile (123,107): a cliff ran
from mud into sand and changed from mud cliff tiles to sand cliff tiles at a
tile edge, a hard straight cut across the cliff. The sketch wall has one
ground (sand), but with `biome_calm` only the wall's own blocks get it; the
ground below the cliff changed from mud to sand there, and the network paints
the cliff in the family of that ground. No cliff tiles join the two families.

- **Mixed-family pairs are blocked.** Two cliff tiles of different families
  (profile `cliffs`: mud, sand) side by side occur in the maps of the original
  game once on one edge in all 39 maps; the training maps hold a few. The
  painter's pair tables no longer allow them (`blockPairs`, families per
  vocabulary tile from the profile), so such a pair counts as an unknown pair
  at a cliff and `mendWalls` treats it like the seams of oml#18.
- **More draws when mending.** Here the pair was unknown already and
  `mendWalls` left it: each step (repaint, then dropping the sketch wall grown
  by 4, 6, 8) drew once, and one draw seldom gives both pieces their end tiles.
  Now each step draws up to 6 times (`OM_Q_MEND`, measuring only) and keeps
  the first spot with fewer unknown pairs at a cliff and no more unknown pairs.
  The extra draws only happen on spots that still fail, so golden maps and
  most maps stay the same.

Measured (editor template "netz", fast; "switches" = tile edges between a mud
and a sand cliff tile, "open" = unknown pairs at a cliff left after mending,
"breaks" as in oml#18):

| | switches before | after | open before | after | breaks before | after |
|---|---|---|---|---|---|---|
| 256x128, seeds 1-16 | 4 | 0 | 32 | 9 | 342 | 340 |
| 1024x512, seeds 1-4 | 2 | 0 | | | 1659 | 1646 |

"open before" is with the blocked pairs and one draw. With 3 draws the 256x128 seeds left 2 switches and 21 open pairs. The time
is within the noise of the measurements (other jobs ran alongside).

## Using it

```c
om_mapgen_model* model = om_mapgen_model_load(net_bytes, net_len, err, sizeof err);   /* profiles/op2-net.bin */
om_mapgen_settings* s = om_mapgen_settings_create("learned");
om_mapgen_set(s, "width", 128);
om_mapgen_set(s, "height", 128);
om_mapgen_set(s, "spawns", 2);
om_mapgen_set_seed(s, 7);
om_mapgen_result* r = om_mapgen_generate_learned(profile, model, s, OM_LEARNED_FAST, 0, progress, user, err, sizeof err);
/* the usual result accessors: om_mapgen_get_tiles, om_mapgen_get_cell_types, om_mapgen_stat, ... */
om_mapgen_result_free(r);
```

```python
model = LearnedModel.from_file("profiles/op2-net.bin")
gen = MapGenerator("learned", width=128, height=128, seed=7, spawns=2)
preview = gen.generate_learned(profile, model, LearnedQuality.SKETCH)   # preview.sketch_walls / sketch_grounds
result = gen.generate_learned(profile, model, LearnedQuality.FAST, progress=lambda f: print(f"{f:.0%}"))
```

```csharp
using (var model = LearnedModel.LoadDefault())          // op2maplib\op2-net.bin next to the binding
using (var gen = new MapGenSettings("learned"))
{
    gen.Set("width", 128); gen.Set("height", 128); gen.Seed = 7;
    GeneratedMap map = gen.GenerateLearned(profile, model, LearnedQuality.Fast, 0, f => true);
}
```

The model can be shared between calls and threads. The progress callback gets
the painted share (0 while sketching) and can cancel. Width and height must be
multiples of 8. The settings that matter: `width`, `height`, the terrain mix
(mud, rock, sand, vegetation; snow and lava are not part of the training
style), `symmetry`, `spawns`, `spawn_clearance`, `cliffs`, `details`,
`mountains`, `mountain_density`, `gorges`, `valleys`, `plateaus`,
`learned_rocks`, `lava_zone_tiles`, and the learned generator's own:
`coherence`, `calm_terrain`, `biome_calm`, `lava_rock`, `volcanoes_small`,
`volcanoes_medium`, `volcanoes_large`, `craters`, `cracks`, `debris`,
`gradient`, `gradient_ground_start`/`_end`, `gradient_terrain_start`/`_end`
(meanings in `op2maplib.h`, `om_mapgen_set`). With all of these at 0 the
generator is the one of library versions before them. Features, `volcanoes`,
the landscape mode and roughness are not used. The template `learned` sets the
suggestions of the editor's template (mix of the training maps, mountains
0.10, density 0.5, two plateaus, cliffs 0.12, details 0.10, coherence 0.6,
calm terrain 0.5, calm biomes 0.5, lava rock 0.5, one small and one medium
volcano, craters 0.3, cracks 0.3, debris 0.15).

```python
gen = MapGenerator("learned", width=256, height=256, seed=7,
                   gradient=1, gradient_ground_start=2,          # north -> south, sand in the north
                   gradient_terrain_start=0.05, gradient_terrain_end=0.95)
```

### Sketch first, then the map

A program that shows the sketch at once and paints the map afterwards keeps
the sketch and paints from it, instead of calling `om_mapgen_generate_learned`
twice (the second call would draw the sketch again: at 1024x512 about 15-20 s,
7-15 % of the whole run). `om_mapgen_paint_learned` paints the same map as
`om_mapgen_generate_learned` with the sketch's settings and that quality, bit
for bit (tested against the golden maps, both qualities, on all build paths).

Quality fast paints from the int8 sketch (`OM_LEARNED_SKETCH`), quality good
from the float sketch (`OM_LEARNED_SKETCH_GOOD`, about 1.5x the int8 sketch time). A
sketch of the other kind is drawn again before painting, so the map stays the
same; `om_mapgen_sketch_quality` says which one a result holds. The settings
may be passed as NULL (the sketch keeps its own); settings passed must equal
the sketch's, else the call fails. The sketch result stays valid and can be
painted more than once (another quality, after a cancel).

```c
om_mapgen_result* sk = om_mapgen_generate_learned(profile, model, s, OM_LEARNED_SKETCH, 0, NULL, NULL, err, sizeof err);
/* show om_mapgen_get_sketch(sk, ...) */
om_mapgen_result* r = om_mapgen_paint_learned(profile, model, NULL, sk, OM_LEARNED_FAST, 0, progress, user, err, sizeof err);
om_mapgen_result_free(sk);
```

```python
with gen.sketch_learned(profile, model, LearnedQuality.FAST) as ks:   # GOOD: the float sketch
    show(ks.sketch.sketch_walls, ks.sketch.sketch_grounds)
    result = ks.paint(profile, model, progress=lambda f: True)
```

```csharp
using (LearnedSketch ks = gen.SketchLearned(profile, model, LearnedQuality.Fast))
{
    Show(ks.Sketch.SketchWalls, ks.Sketch.SketchGrounds);
    GeneratedMap map = ks.Paint(profile, model);
}
```

The result has the zone statistics of `om_mapgen_stat` (`build`,
`build_mountain`, `build_plateau`, `build_valley`, `build_gorge`,
`gorges_passable`, ...), and the sketch at half resolution
(`om_mapgen_sketch_size`, `om_mapgen_get_sketch`).

## Measurements

128x128, template `learned`, six seeds, against op2-codegen-editor 0.11.1 with
the same settings (measured with fefi-byte's map metrics):

| | library | editor | original maps (median) |
|---|---|---|---|
| wall share | 6.3 % | 6.4 % | 8.8 % |
| building ground | 85 % | 86 % | 74 % |
| wall runs per 10k cells | 12.8 | 10.1 | 8.9 |
| median wall run | 33 | 38 | 72 |

Building ground in mountains is 0–20 % of the mountain area, valleys and
plateaus are 95–100 % building ground, and gorges are passable.

With all additions (template `learned`, 128x128, seeds 101–108, the editor
0.12.0 with the same settings):

| | library | editor |
|---|---|---|
| wall share | 7.6 % | 7.4 % |
| wall pieces under 30 tiles | 4.4 | 3.6 |
| biome border within 4 tiles of a cliff | 33.6 % | 34.6 % |
| closed areas (20–2500 tiles) | 3.9 | 2.4 |
| lava rock patches | 2.6 | 2.0 |
| volcanoes | 1.9 | 1.9 |

Gradient north to south, sand and flat in the north, rugged in the south
(256x256, six seeds), per quarter from north to south:

| | library | editor |
|---|---|---|
| sand | 100, 74, 25, 11 % | 100, 88, 39, 7 % |
| cliffs | 0.4, 2.2, 7.4, 9.7 % | 0.1, 1.8, 6.7, 11.0 % |

The additions cost no noticeable time: 256x256 with all of them takes about as
long as without (34 s against 35 s, fast, 8 threads).

Time and peak memory on a Ryzen AI Max+ 395 (GCC, Linux, AVX-512 variant;
fast, seed 3, 8 threads): 128x128 about 7 s (100 MB), 256x256 about 15 s
(215 MB), 512x512 about 44 s (530 MB), 1024x512 about 89 s (770 MB). One
thread: 256x256 43 s. The most time goes to the tile network (filling and
patching) and to the sketch; the most memory to the filling (four chunk
windows at once) and the tile network's sketch features of the whole map. The editor's former ONNX
Runtime path used fused multiply-add, which this library avoids so every
platform gets the same map.

### Speed on Windows

The Windows DLL (clang-cl, x64) was about twice as slow as the Linux build:
it had no AVX2 path and its standard library is slower at some things GCC's
does quickly. Changes, all with the same maps (same hashes):

- AVX2 variants of the hot network functions, chosen at run time by a CPUID
  check, with Clang and clang-cl (see "Same map everywhere");
- the world plan's valley and gorge search runs its candidate sites in
  parallel on the pool, by row bands with exact per-band sums, and evaluates
  the sine terms only near the chain (1024x512: 12.6 s GCC / 37 s Clang
  before, about 0.5 s now);
- the tile pairs seen in the original maps (`GeneratorData`) live in an
  open-addressing hash set instead of `std::unordered_map`, whose byte-wise
  hash in MSVC's library made every lookup slow;
- the rocks of the finishing step no longer build a one-cell grid and mask
  per map cell (two heap allocations per cell and round).

1024x512, fast, seed 3, 8 threads, the x64 DLL under 64-bit Wine: before
395 s, with AVX2 and the world plan 221 s; finishing (objects, rocks) then
26.5 s -> 1.1 s (Linux GCC 8.4 s -> 1.1 s). The machine was heavily loaded
by other work during these runs, so only the ratios count. The stages
`spots: order / parallel` (patching and closing gaps; before oml#14
`spots: by chunk / alone`), `walls: scraps /
terraces` and `finish: specks / objects, rocks / ...` show in the timing
table.

The sketch network did not get faster with more threads on Windows
(1024x512: about 34 s for the sketch with 8 and with 16 threads on an
8-core PC). Two causes, both fixed with the same maps:

- the cache of freed large buffers (`bigAlloc`/`bigKeep`) existed on Linux
  only. On Windows the C runtime hands blocks of a megabyte and more straight
  to the system and back, so every layer faulted in and zeroed its planes
  again (up to 64 MB each); page faults hardly scale with threads. The
  cache now works on every platform;
- each `Sep` block made about ten passes over planes far larger than the
  caches (copy, three for GroupNorm, padding, depthwise, two products, GELU,
  residual). GroupNorm now writes straight into the padded copy, and
  1x1 -> GELU -> 1x1 -> residual runs per strip of pixels with the
  2c-channel middle in the thread's cache.

x64 DLL under 64-bit Wine, 8 threads, loaded machine: sketch network
46.5 s -> 19.4 s, sketch 57.7 s -> 29.0 s (same hash 9da9d3bf460a81f7).

### Measuring

With the environment variable `OM_MAPGEN_TIMES=1`, `om_mapgen_generate_learned`
prints a table to stderr: seconds and calls per stage (sketch, filling,
patching, closing gaps, walls, finishing) and per network layer, and on Linux
the peak memory while each stage ran. `tools/bench_learned` (built with the
tests) times one map through the C API:

    OM_MAPGEN_TIMES=1 build/bin/bench_learned profiles/op2.json 1024 512 1 8

It prints the tile hash as the tests compute it; at quality 0 (sketch only, no
tiles) it hashes the sketch instead (`sketch hash`, one value wall + 16 *
ground per sketch cell).

For weighing speed against quality (oml#15) the round counts and windows can
be overridden through the environment, for measuring only (unset = the
built-in values; the map stays independent of threads and platform, only the
values change): `OM_Q_FILL` network rounds of the first fill (fast 6, good
24), `OM_Q_RIM` its window rim (20), `OM_Q_OVERLAP` the fill chunk overlap
(24), `OM_Q_SPOT` / `OM_Q_SPOT_RIM` rounds and rim of a repaired spot (4 / fast 6, good 10),
`OM_Q_PATCH` / `OM_Q_GAPS` at most this many patch / close-gaps passes (6 and
8 / 4), `OM_Q_SCRAP` rounds when scraps are painted over (5), `OM_Q_SKETCH`
the sketch network rounds (16), `OM_Q_CALM` the rounds of the calm-biomes
draft (10; 0 skips the draft), `OM_Q_CAND` sketch candidates on maps up to
128x128 (2).

## Same map everywhere

The map depends only on profile, model, settings and seed — not on the
platform, compiler or thread count (`tests/vectors/mapgen_learned.json`,
`mapgen_learned_full.json`, `mapgen_learned_chunks.json`, the sketch alone in
`mapgen_learned_sketch.json`; the chunks above
follow the map size only). The additions in `learned_extra.cpp` are plain
scalar code in one fixed order, with the library's own `exp` and `log`.
What keeps it so (`src/mapgen/net.cpp`):

- every output value is summed in one fixed order; threads only split
  independent outputs;
- no fused multiply-add: the build turns floating-point contraction off
  (`-ffp-contract=off`; MSVC does not contract by default);
- the vector paths (GCC/Clang vector types; SSE2 intrinsics for MSVC) do
  exactly the operations of the scalar code, which is also kept. Vectors run
  across pixels or cells, never across the terms of one sum. AVX2 variants
  are chosen at run time: GCC on Linux through `target_clones` (plus AVX-512
  for the matrix product), Clang everywhere - also clang-cl for the Windows
  DLL - through two copies of each hot function and a CPUID check. MSVC
  stays on SSE2. `OM_NO_AVX512=1` and (Clang) `OM_NO_AVX2=1` turn the
  variants off for comparing;
- k x k convolutions run as one matrix product over shifted rows of the
  padded input, with the terms in the same (channel, ky, kx) order;
- `exp`, `log` and `erf` are computed by the library, not taken from the C
  library (which differ in the last bit between platforms). They do not call
  the C library either: `floor`, `ldexp` and `frexp` are done on the bits of
  the number (the same results; the calls were slow on Windows, where the
  softmax of the tile network took twice as long as on Linux). The softmax
  takes its `exp` over whole rows, vectorised (`detExpRow`);
- sums over many values (GroupNorm) use eight fixed lanes, then the lanes in
  order.

## int8 networks

Quality *fast* and *sketch* run the networks' matrix products in integers;
*good* keeps the float networks of the sections above (its maps are the same
as before). The int8 maps differ from the float ones (other hashes) but are
just as deterministic: the same on every platform, compiler and thread count.

- Weights: int8 per output row, scale max |w| / 127, made from the float16
  weights when the network file is loaded (the file itself is unchanged).
- Inputs: int8 per pixel, scale max |x| / 127 over the pixel's input
  channels, made on the fly in small strips that stay in cache (no
  calibration data needed). The k x k input convolution takes one scale for
  its whole input.
- The sum of int8 x int8 products is an exact int32, so its order does not
  matter: scalar code, SSE2, AVX2, AVX-VNNI, AVX-512 BW and AVX-512 VNNI
  (`pmaddwd` / `vpdpwssd`) give the same integer, and after it every path
  does the same float steps `(float(sum) * scale_w) * scale_x + bias`.
- int8 covers all 1x1 and strided convolutions of both networks and the
  k x k input convolutions, including the two 1x1 products inside the fused
  Sep block (1x1 -> GELU -> 1x1 per strip of pixels; each pixel is
  quantised on its own, so the strip size does not change a value). Still float: the sketch part of the tile network
  (its values may not depend on the block they are computed in), the output
  projection, GroupNorm, depthwise convolutions and GELU.

The vector path is chosen at run time like the float one (Clang/clang-cl and
GCC: AVX2 / AVX-VNNI; GCC on Linux also AVX-512; MSVC: SSE2). The timing
table names it (`vector path: ...; int8: AVX2`). For comparing:
`OM_MAPGEN_INT8=0` or `1` overrides the choice by quality, `OM_INT8_SCALAR=1`
forces the scalar int8 code, `OM_NO_VNNI=1` turns the VNNI variants off;
`OM_NO_AVX2` and `OM_NO_AVX512` act on both paths.

Each kernel variant is compiled for exactly its own instruction set: the
variants without VNNI carry `target("avx2")` or `target("avx512f,avx512bw")`
only. With VNNI enabled the compiler may fuse `vpmaddwd` + `vpaddd` into
`vpdpwssd` by itself, which made the plain AVX2 path crash with an illegal
instruction (0xc000001d) on CPUs without AVX-VNNI (AMD before Zen 5, Intel
before Alder Lake).

Quality against the float networks (fast, 4 spawns, 12 seeds per size;
profile figures of the original maps' measuring tool, median over the seeds;
"distance" = mean distance of the profile figures to the 73 original maps,
smaller is closer):

| size | distance float / int8 | cliff share | cliff pieces per 10k | unknown pairs |
|---|---|---|---|---|
| 128x128 | 0.418 / 0.391 | 6.3 / 6.0 % | 5.8 / 7.3 | 0 / 2 |
| 256x256 | 0.403 / 0.411 | 7.2 / 6.9 % | 6.2 / 6.3 | 20 / 15 |
| 512x512 | 0.437 / 0.428 | 7.3 / 7.4 % | 5.0 / 5.2 | 51 / 59 |
| 1024x512 | 0.441 / 0.454 | 7.6 / 7.6 % | 5.0 / 5.2 | 57 / 80 |

All maps of both kinds: spawns connected, no leaky mountain; building
share in mountains, on plateaus and in valleys within a few percent of each
other. The differences are of the size of the seed-to-seed spread.

Speed: on an AVX2 machine path (`OM_NO_AVX512=1`, 256x256, 8 threads) 69 s
-> 40 s; the sketch network 12.1 -> 6.2 s, the 1x1 products 16.2 -> 6.2 s.
With AVX-512 (GCC on Linux) the float path was already fast and int8 gains
little. All these runs shared the machine with other work; only ratios
count.

Without VNNI (AVX2 only, e.g. AMD Zen 2/3, Intel before Alder Lake) int8
gains less than the products alone suggest: `vpmaddwd` + `vpaddd` do 16
multiply-adds in two instructions, the float path (`vmulps` + `vaddps`, no
FMA) 8 in two, and on cores with a single integer multiply pipe that ties.
The fused Sep block (`nn: 1x1, gelu, 1x1`) then also quantises its inputs
and keeps GELU in float. On n5 with the AVX2 path forced (1 thread, 128x128)
the Sep products went 10.6 s -> 6.5 s, the block 12.7 s -> 9.3 s; the
softmax of the tile network (`net: softmax + weights`, double precision,
the same for float and int8) was 3.1 s before its `exp` lost the C library
calls, 1.7 s after (Windows DLL under Wine: 7.2 s -> 1.1 s).

## GPU (prototype, oml#19)

An optional Vulkan compute path for the sketch network (`SketchNet::run`)
and the tile network's body (`TileNet::features`), int8 (quality fast and
sketch) only; project, softmax and the choices stay on the CPU. Built only with `-DOP2MAPLIB_GPU=ON` (needs the
Vulkan headers; the loader `libvulkan.so.1` / `vulkan-1.dll` is opened at run
time, so there is no link dependency). The setting `device` chooses: 0
automatic, 1 CPU, 2 GPU (0 and 2 use a GPU where the build and the machine
have one); `om_mapgen_gpu_name` tells which GPU is in use. The setting
applies per call, also to `om_mapgen_paint_learned` (taken from the settings
given there, not from the sketch; oml#22). `om_mapgen_device_used` (Python:
`GeneratedMap.device_used`, `gpu_runs`, `cpu_runs`) tells where the networks
of a call actually ran, and with `OM_MAPGEN_TIMES` the table has a line
`networks: N runs on the GPU, M on the CPU` (the stage lines such as
`nn: tile net on the GPU` miss the runs of the parallel threads, e.g. all
of fill on large maps). The environment overrides it for measuring: `OM_MAPGEN_GPU=0|1`, `OM_MAPGEN_GPU=check` (GPU
and CPU, stderr reports how many values differ; the CPU result is kept).
Without a loader, without a real GPU (llvmpipe is skipped) or without the
features below it runs on the CPU as before.

Self test: the first run of each network (sketch, tile) on the GPU also runs
on the CPU and the bits are compared; on a difference stderr says so and the
GPU is not used again in the process (that run keeps the CPU result). The GPU
copies of the weights are found by address and dropped when a model is freed.

Memory: an integrated GPU (n5) works in host-cached memory the CPU can read;
a discrete GPU keeps the tensors in device memory, with staging buffers and
copies in the command stream for data in and out (`OM_MAPGEN_GPU_MEM=dev|
cached|host` overrides). Buffers come from a pool in size classes (2^k
and 1.5 * 2^k bytes, so windows of many sizes share them); after each network
run, unused ones are freed while more than 512 MB is held
(`OM_MAPGEN_GPU_LIMIT` in MB) - the GPU is shared with other programs. GPU
memory peak on 1024x512 fast: 388 MB (n5), 444 MB with `OM_MAPGEN_GPU_MEM=dev`
(without the limit and the classes it was 2.4 GB).

Windows: the same source with clang-cl, e.g. `cmake -DCMAKE_TOOLCHAIN_FILE=
cmake/clang-cl.cmake -DOML_ARCH=x64 -DOP2MAPLIB_GPU=ON
-DOP2MAPLIB_VULKAN_INCLUDE=<dir with vulkan/ and vk_video/>` (only the
headers; `vulkan-1.dll` comes with every GPU driver). The DLL grows from
about 1.40 to 1.76 MB. Under Wine 10 (winevulkan on RADV) the x64 tests pass
with the GPU, and check mode finds no differing value.

The map must be the same with and without GPU, so the GPU gives the same
bits as the CPU (a 1-ULP difference in GELU changed ~90 % of the tiles, see
oml#19):

- shaders (`src/mapgen/gpu/*.comp`, SPIR-V in `gpu/shaders.inc`, rebuilt by
  `tools/gpu_shaders.sh` with glslangValidator) run with float controls:
  fp32 denormals kept, round to nearest even, signed zeros kept; every float
  temporary is `precise` (no FMA, source order). The device must offer
  `shaderDenormPreserveFloat32`, `shaderRoundingModeRTEFloat32`,
  `shaderSignedZeroInfNanPreserveFloat32`, `shaderFloat64` and push
  descriptors;
- the int8 products are exact integers (with `VK_KHR_shader_integer_dot_product`
  the packed `dot4`, else unpacked bytes);
- division (`m / 127`, `127 / m`, the GELU reciprocal) is made correctly
  rounded: the GPU quotient is moved to the nearest float by exact integer
  comparisons with the midpoints to its neighbours (`divRN`; fp64 fallback
  for denormal or extreme operands);
- float constants are given as bit patterns of the C++ values;
- GroupNorm's sums are a serial chain of double additions per lane (fixed
  order): `gstats.comp` (same lanes, same order), then `gfinal.comp` sums the
  lanes and groups in order and does the double division and square root
  correctly rounded with 64-bit integers (the GPU's own may be some ULP off;
  needs `shaderInt64`), and the float conversions likewise. So a network runs
  without waiting for the CPU. The fp64 chain is slow on large tensors: on an
  integrated GPU (tensors in host-cached memory) the CPU computes the
  statistics of tensors from 16384 cells with its own code (`groupStatsOf`).
  `OM_MAPGEN_GPU_STATS=cpu|gpu|<cells>`, `OM_MAPGEN_GPU_MEM=cached|dev` override;
- the input scale of the k x k int8 convolution (`m / 127`, `127 / m`) is
  computed on the GPU too (`scale.comp`, `divRN`).

The GPU does one network call at a time. The tile network runs for windows of
very different sizes: fill's large windows run on their own, waiting for the
GPU. The small ones (the spots of patch, close gaps and mend, which run in
parallel, one thread each) go in **batches**: a thread puts its window in a
queue; the first one finding no batch running takes all waiting windows (of
the same network) and runs them together, and the windows that come in
meanwhile go in the next batch. One call costs about the same number of
dispatches whatever its size (~100), so the batch shares that cost. The
shaders take a window table (binding 7 of every kernel, `common.glsl`: per
level of the body - 0, 1, 2 halvings - and window the offset, height and
width): a tensor holds the windows side by side in each channel plane, the
spatial kernels find their window and stay inside it, and every window gets
its own GroupNorm statistics and input scale - the same bits as one by one.
For these small tensors there are kernels with more threads per output:
`quantl.comp` (4 threads per pixel), `qgemm4` (4 outputs per thread instead of
16, below `OM_MAPGEN_GPU_QL` cells, default 32768) and `gnorm.comp` (all
GroupNorm statistics of a batch in one dispatch, one workgroup per window,
instead of gstats + gfinal twice; needs `shaderInt64`, without it a batch's
windows run one by one). Settings for measuring: `OM_MAPGEN_GPU_WAIT=<cells>`
from which a window runs alone (default 4096; batching fill's windows too was
slower), `OM_MAPGEN_GPU_BATCH=<n>` windows per batch at most (default 32;
0 = no batches: a small window runs on the CPU while the GPU is busy, as
before), `OM_MAPGEN_GPU_BATCH_CELLS` (default 65536), `OM_MAPGEN_GPU_MIN=
<cells>` keeps smaller windows on the CPU (default 0), `OM_MAPGEN_GPU_INFO=1`
prints the batches and GPU times at exit.

Measured on n5 (Radeon 8060S, RADV, Vulkan 1.4; 16 CPU threads; the other
agent and llama shared the machine): sketch network 1024x512 seed 3, 56 calls
of 512x256: CPU 4.9 s, GPU 2.7-2.9 s, same sketch hash a23c05cab5c6030a;
GPU memory peak 238 MB. `OM_MAPGEN_GPU_PROF=1` times each kernel kind (one
submit per kernel, so the sum is higher than the real run).

With the tile network (same machine, 1024x512 fast seed 3, 16 threads, hash
f154e88bbb219e7c both ways): CPU 77.3 s, GPU 57.6 s; fill 25.0 -> 12.9 s,
sketch network 5.1 -> 2.9 s, walls 6.2 -> 2.9 s, patch 21.8 -> 21.0 s and
close gaps 11.6 -> 10.2 s (small spots, see above). 256x256: 14.8 -> 10.3 s.
`OM_MAPGEN_GPU=check` over the test suite and on 192x192 with one thread
(1500 tile windows on the GPU): no value differs.

With batches (oml#19, run 4; same machine, the other agent running, load
5-15; one after another): 1024x512 fast seed 3 **GPU 42.7 s** (before the
batches 65.5 s, CPU 89.7 s), hash f154e88bbb219e7c all three; patch 23.6 ->
9.8 s, close gaps 11.3 -> 5.1 s, mend 2.5 -> 1.1 s, fill 14.9 -> 14.0 s. About
2300 batches of 7 windows on average, ~5 ms each. With
`OM_MAPGEN_GPU_MEM=dev` 41.2 s, same hash. GPU memory peak 388 MB (dev 446
MB). Check mode: test suite (1085 lines), 192x192 and 256x256 with cached,
host and device memory, without int8 dot and with GPU statistics, and the
x64 DLL under Wine: no value differs. More spot threads than CPU threads
(larger batches) gained nothing. fill is now the largest part: its ~560
windows of ~24000 cells take ~23 ms each on the GPU, one at a time.

Open: GroupNorm statistics of large tensors on a discrete GPU
are slow (gstats.comp, a serial fp64 chain: the sketch network takes 5.9 s
instead of 2.9 s with `OM_MAPGEN_GPU_MEM=dev` on n5); a test on a real
discrete GPU (RX 6950 XT, Windows); the editor setting.

## The network file

`profiles/op2-net.bin` (4.5 MB) holds both networks (weights as float16) and
the tables the generator needs: the tile vocabulary, the tile pairs seen in the
training maps, and per tile of the standard mapping table its cell type,
ground and role. `tools/export_learned_model.py` writes it from the files
op2-codegen-editor ships (`mapview/netz_skizze.onnx`, `netz_kacheln.onnx`,
`netz_tabellen.npz` and its tile model); the format is described there. Like
`profiles/op2.json`, it is derived from the Outpost 2 maps the networks were
trained on.

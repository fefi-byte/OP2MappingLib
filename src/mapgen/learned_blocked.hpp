// Tile pairs the learned generator never sets (oml#18).
//
// The tile network may only set pairs that occur in its training maps (the
// pair tables in op2-net.bin). A few cliff pairs occur there once or twice,
// in maps with a tiling slip, and look like it: the cliff is cut off along
// the tile edge and goes on offset. These are such pairs: one side a cliff
// tile, the colour step across the shared edge (mean over its 32 pixels, RGB
// 0..255) more than 25 above the steps beside it inside both tiles, and in no
// map of the original game (maps.vol). Measured on the tile graphics; the
// list holds only pairs the tables allow (39 of 21677 allowed cliff pairs).
// The step of each pair is given behind it.
#pragma once

namespace om::gen {

/// {direction (0: b right of a, 1: b below a), a, b}: standard mapping indices.
constexpr int kBlockedPairs[][3] = {
    {1, 12, 133},   // 26.2
    {1, 12, 215},   // 40.2
    {1, 19, 93},   // 41.6
    {1, 30, 101},   // 38.7
    {1, 81, 215},   // 26.5
    {1, 81, 226},   // 27.1
    {1, 84, 115},   // 28.6
    {1, 89, 89},   // 25.6
    {1, 89, 168},   // 40.1
    {1, 97, 97},   // 26.9
    {1, 101, 157},   // 38.3
    {1, 105, 22},   // 37.2
    {1, 113, 8},   // 30.3
    {1, 116, 21},   // 40.2
    {1, 117, 194},   // 32.5
    {1, 122, 32},   // 25.2
    {1, 133, 87},   // 29.0
    {1, 139, 212},   // 25.7
    {1, 141, 84},   // 25.4
    {1, 180, 93},   // 28.4
    {1, 197, 234},   // 27.5
    {1, 203, 203},   // 29.3
    {1, 218, 20},   // 31.0
    {1, 218, 164},   // 25.8
    {1, 223, 988},   // 62.2
    {1, 231, 203},   // 34.7
    {1, 234, 165},   // 26.2
    {1, 240, 29},   // 37.7
    {1, 442, 130},   // 27.7
    {1, 1740, 97},   // 38.3
    {0, 81, 2},   // 27.1
    {0, 81, 253},   // 26.3
    {0, 117, 165},   // 31.9
    {0, 133, 117},   // 25.5
    {0, 133, 219},   // 28.1
    {0, 145, 222},   // 34.8
    {0, 1356, 158},   // 26.8
    {0, 1362, 160},   // 31.3
    {0, 1857, 217},   // 31.9
};

}  // namespace om::gen

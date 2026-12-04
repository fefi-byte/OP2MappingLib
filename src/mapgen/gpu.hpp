// Optional GPU path of the learned generator (Vulkan compute, oml#19), a
// prototype: the sketch network (SketchNet::run) and the tile network's body
// (TileNet::features), int8 mode (quality fast and sketch) only.
//
// Built only with the CMake option OP2MAPLIB_GPU (defines OM_GPU). Vulkan is
// loaded at run time (libvulkan.so.1 / vulkan-1.dll), so the library has no
// link dependency on it; without a loader or a suitable device everything
// runs on the CPU as before.
//
// The GPU must give the same bits as the CPU (otherwise the same seed gives
// another map, see oml#19): the shaders keep the float steps of net.cpp in
// the same order (no FMA, fp32 denormals kept, exact division), the int8
// products are exact integers, and GroupNorm's statistics come from the CPU
// code itself, reading the GPU memory (or, OM_MAPGEN_GPU_STATS=gpu, from a
// shader with the same 8 double lanes - slow, a serial chain).
//
// Environment (prototype): OM_MAPGEN_GPU = 1 runs the sketch network on the
// GPU; = check runs it on both and reports differing values on stderr (the
// CPU result is used). OM_MAPGEN_GPU_DEVICE = n picks device n (e.g. the
// llvmpipe software device for a second implementation).
#pragma once

#include "net.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace om::nn::gpu {

/// 0 = off, 1 = GPU, 2 = check (from OM_MAPGEN_GPU).
int mode();
/// Runs the sketch network on the GPU. False (nothing written) when there is
/// no usable device or the size is not supported; the caller then uses the CPU.
bool sketchRun(const SketchNet& net, int h, int w, const int32_t* wall, const int32_t* ground, const int32_t* zone,
               Act& wallLogits, Act& groundLogits, Pool& pool);
/// The tile network's body (TileNet::features) on the GPU; false as above.
bool tileFeatures(const TileNet& net, int h, int w, const int32_t* tiles, const Act& pos, const Act& sketch, Act& out,
                  Pool& pool);
/// Name of the device in use ("" without one).
std::string deviceName();
/// Highest GPU memory held at once (bytes) since start.
size_t peakBytes();

}  // namespace om::nn::gpu

#pragma once

#include "activation.cuh"
#include "linear.h"

#include <cstddef>

namespace instinct::kernel::cuda {
// Applies the epilogue to one (token, row) result and stores it. The carrier's
// semantics live here once: the warp tile, the narrow row-split kernel and
// alternate arms (which fold the epilogue into their store) all call it, so a
// new Epilogue kind cannot drift between paths. `index` is the destination's
// linear index and `row` is the output row for the bias/scale vectors.
__device__ __forceinline__ void store_epilogue(float total, std::size_t index,
                                               int row, EpilogueArgs epilogue,
                                               float* y) {
    float value = total;
    switch (epilogue.kind) {
        case Epilogue::None:
            break;
        case Epilogue::Residual:
            value += epilogue.data[index];
            break;
        case Epilogue::SiluMul:
            value *= silu_value(epilogue.data[index]);
            break;
        case Epilogue::Sigmoid:
            value = sigmoid_value(value);
            break;
        case Epilogue::SoftplusAffine:
            value = softplus_value(value + epilogue.bias[row]) *
                    epilogue.scale[row];
            break;
    }
    y[index] = value;
}
}  // namespace instinct::kernel::cuda

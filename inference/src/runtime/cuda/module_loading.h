#pragma once

namespace instinct::runtime::cuda {
// Asks the driver to load every module when the primary context is created
// instead of on each function's first launch. The kernel plan's arm modules
// would otherwise load inside the first timed prefill; eager loading moves
// that work into the untimed model load. A CUDA_MODULE_LOADING value already
// present in the process environment is left alone. Call before the first CUDA
// call: the driver reads the setting when it creates the context.
void prefer_eager_module_loading();
}  // namespace instinct::runtime::cuda

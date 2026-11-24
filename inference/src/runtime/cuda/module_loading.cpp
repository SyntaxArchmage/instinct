#include "runtime/cuda/module_loading.h"

#include <cstdlib>

namespace instinct::runtime::cuda {
void prefer_eager_module_loading() {
    // overwrite=0 keeps a value the launching environment set explicitly.
    (void)setenv("CUDA_MODULE_LOADING", "EAGER", 0);
}
}  // namespace instinct::runtime::cuda

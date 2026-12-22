#pragma once

#include <arborenv/export.hpp>

namespace arbenv {

// what to do if GPUs are exhausted
enum struct gpu_assignment {
    // further ranks get none
    partial,
    // fail
    total,
    // or wrap around
    wrap,
};

template <typename Comm>
ARB_ARBORENV_API int find_private_gpu(Comm comm, gpu_assignment mode=gpu_assignment::partial);

} // namespace arbenv


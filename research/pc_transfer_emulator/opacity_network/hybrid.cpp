// Retain the complete learned collision and expose two traversal schemes with
// a common per-cell absorbed inventory across a boundary between exposure batches.
#include <array>
#include <cstdint>
static thread_local int prefix_override = -1;
static thread_local int current_prefix = 0;
extern "C" void set_prefix_override(int requested) { prefix_override = requested; }
extern "C" int last_prefix_count() { return current_prefix; }

#define pc_packed_reference original_learned_packed
#include "packed.cpp"
#undef pc_packed_reference

#define PC_SPARSE_HAS_PACKED_INCLUDE
#define PC_SPARSE_COLLISION(p,h,k) neural_absorption(p,h,k)
#define PC_SPARSE_BATCHES current_prefix
#include "../../pc_analytic/sparse_reference.cpp"

#define PC_SATURATED_HAS_PACKED
#define PC_SATURATED_FIRST_BATCH current_prefix
#define pc_packed_reference packed_suffix
#include "../../pc_analytic/packed_saturated.cpp"
#undef pc_packed_reference

extern "C" int pc_packed_reference(int n, int threads, const double* source, const double* weights,
        const double* capacity, const double* directions, double opacity, double tolerance,
        double* ions, long double* unresolved, double* escaped, int* crossings) {
    if (n<4 || n>128 || (n&(n-1))) return 1;
    if (prefix_override>=0) {
        if (prefix_override>32) return 3;
        current_prefix=prefix_override;
    } else {
        // The switch controls cost. It does not change the 32 emitted doses.
        long double atoms=0.L, photons=0.L;
        for (int i=0; i<n*n*n; ++i) { atoms+=capacity[i]; photons+=source[i]; }
        current_prefix=photons>0.L ? int(std::min(32.L,32.L*.30L*atoms/photons)) : 32;
    }
    if (current_prefix>0) {
        std::array<std::int64_t,3> stats{};
        int status=sparse_highz(n,source,weights,capacity,directions,opacity,tolerance,
                                ions,unresolved,escaped,stats.data());
        if (status) return status;
        *crossings+=int(stats[1]);
    }
    if (current_prefix==32) return 0;
    return packed_suffix(n,threads,source,weights,capacity,directions,opacity,tolerance,
                         ions,unresolved,escaped,crossings);
}

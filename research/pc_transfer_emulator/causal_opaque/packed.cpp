// Use identical causal propagation with an opaque interaction.
#define PC_PACKED_COLLISION(photons, atoms, depth) std::min<long double>(photons, atoms)
#include "../../pc_analytic/packed_reference.cpp"

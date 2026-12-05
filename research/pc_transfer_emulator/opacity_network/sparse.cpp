// Reuse the exact frozen ReLU opacity law on nonlocal, sparse source paths.
#include "packed.cpp"
#define PC_SPARSE_HAS_PACKED_INCLUDE
#define PC_SPARSE_COLLISION(photons, atoms, depth) neural_absorption(photons, atoms, depth)
#include "../../pc_analytic/sparse_reference.cpp"

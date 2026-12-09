// Fuse the fixed eight-tap multiplicatively gated convolution and cubic pooling.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {
using four = std::array<float, 4>;
using four_double = std::array<double, 4>;

int wrap(int index, int n) {
    const int rem = index % n;
    return rem < 0 ? rem + n : rem;
}
}

// All input volumes are periodic and C-contiguous. The last axis of source
// and gates holds the four gated feature channels. A fitted Python readout
// subsequently consumes the 18 cubic-invariant outputs for this stencil.
extern "C" void visibility_convolution(int n, int count, const int* offsets,
                                      const float* source, const double* gates,
                                      const float* prior, float* pooled,
                                      int threads) {
    const std::size_t plane = std::size_t(n) * n;
    const std::size_t volume = plane * n;
    // Offsets for the eight nodes of each direction are independent of
    // the fields. Adjacent output cells use the same lookup table.
    const std::size_t table_size = std::size_t(count) * 2 * 8 * n;
    std::vector<std::size_t> xs(table_size), ys(table_size), zs(table_size);
    for (int d = 0; d < count; ++d) {
        for (int side = 0; side < 2; ++side) {
            const int sign = side == 0 ? 1 : -1;
            for (int j = 0; j < 8; ++j) {
                const auto table = std::size_t((2 * d + side) * 8 + j) * n;
                for (int c = 0; c < n; ++c) {
                    xs[table+c] = std::size_t(wrap(c-sign*(j+1)*offsets[3*d], n))*plane;
                    ys[table+c] = std::size_t(wrap(c-sign*(j+1)*offsets[3*d+1], n))*n;
                    zs[table+c] = std::size_t(wrap(c-sign*(j+1)*offsets[3*d+2], n));
                }
            }
        }
    }
    // Each worker owns output rows. Adjacent z positions use adjacent donor
    // and gate values for a given direction, allowing cache-friendly sweeps.
    #pragma omp parallel num_threads(threads)
    {
        std::vector<four> acc(n), square(n), opposing(n);
        std::vector<four_double> maximum(n);
        std::vector<float> cross(n), near(n);
        #pragma omp for schedule(static)
        for (int row = 0; row < n*n; ++row) {
            const int x = row/n, y = row%n;
            std::fill(acc.begin(), acc.end(), four{});
            std::fill(square.begin(), square.end(), four{});
            std::fill(opposing.begin(), opposing.end(), four{});
            std::fill(maximum.begin(), maximum.end(), four_double{});
            std::fill(cross.begin(), cross.end(), 0.0f);
            std::fill(near.begin(), near.end(), 0.0f);
            for (int d = 0; d < count; ++d) {
                std::size_t start[2][8];
                const std::size_t* zoffset[2][8];
                for (int side = 0; side < 2; ++side) {
                    for (int j = 0; j < 8; ++j) {
                        const auto table = std::size_t((2*d+side)*8+j)*n;
                        start[side][j]=xs[table+x]+ys[table+y];
                        zoffset[side][j]=zs.data()+table;
                    }
                }
                for (int z = 0; z < n; ++z) {
                    four_double sides[2];
                    float neighbours[2];
                    for (int side = 0; side < 2; ++side) {
                        std::size_t nodes[8];
                        for (int j = 0; j < 8; ++j)
                            nodes[j]=start[side][j]+zoffset[side][j][z];
                        neighbours[side] = prior[nodes[0]];
                        for (int ch = 0; ch < 4; ++ch) {
                            double f1[4], g1[3];
                            for (int j = 0; j < 4; ++j) {
                                const auto lo=4*nodes[2*j]+ch, hi=4*nodes[2*j+1]+ch;
                                f1[j] = source[lo] + gates[lo] * source[hi];
                                if (j<3) g1[j] = gates[lo] * gates[hi];
                            }
                            const double first = f1[0] + g1[0]*f1[1];
                            const double second = f1[2] + g1[2]*f1[3];
                            const double f = std::log1p(first + (g1[0]*g1[1])*second);
                            sides[side][ch]=f;
                            acc[z][ch]=float(acc[z][ch]+f);
                            square[z][ch]=float(square[z][ch]+f*f);
                            maximum[z][ch]=std::max(maximum[z][ch],f);
                        }
                    }
                    for (int ch=0; ch<4; ++ch)
                        opposing[z][ch]=float(opposing[z][ch]+std::min(sides[0][ch],sides[1][ch]));
                    cross[z]=float(cross[z]+std::abs(sides[0][1]-sides[1][1])*std::abs(sides[0][3]-sides[1][3]));
                    near[z]+=std::min(neighbours[0],neighbours[1]);
                }
            }
            for (int z=0; z<n; ++z) {
                const auto i=std::size_t(row)*n+z;
                for (int ch=0; ch<4; ++ch) {
                    const float average=acc[z][ch]/(2*count);
                    pooled[ch*volume+i]=average;
                    pooled[(ch+4)*volume+i]=std::sqrt(std::max(0.0f,square[z][ch]/(2*count)-average*average));
                    pooled[(ch+8)*volume+i]=float(maximum[z][ch]);
                    pooled[(ch+12)*volume+i]=opposing[z][ch]/count;
                }
                pooled[16*volume+i]=cross[z]/count;
                pooled[17*volume+i]=near[z]/count;
            }
        }
    }
}

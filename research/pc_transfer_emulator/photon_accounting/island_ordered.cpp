// Ordered maximum-prefix pooling on a periodic voxel stencil.
// Each source-direction pair has at most one pending prefix. No pulse history,
// opacity solver, propagated intensity or teacher values are required.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "island_priority.hpp"

namespace {
struct alignas(64) Cell {
    double onset, rate, intercept;
    double near, direct, square, early;
    int position, page;
};

struct Extra {
    double distance, width, strongest, last;
};

// The first unfinalized maximum along a prefix can only decrease when an
// earlier threshold is inserted. Use one indexed heap entry per candidate.
class Order {
    std::vector<int> heap;
    Cell* cells;

  public:
    Order(int count, Cell* data) : cells(data) { heap.reserve(count); }
    bool empty() const { return heap.empty(); }

    void decrease(int id) {
        int i = cells[id].position;
        if (i < 0) {
            i = static_cast<int>(heap.size());
            heap.push_back(id);
        }
        while (i > 0) {
            const int parent = (i - 1) / 2, other = heap[parent];
            if (cells[id].onset >= cells[other].onset)
                break;
            heap[i] = other;
            cells[other].position = i;
            i = parent;
        }
        heap[i] = id;
        cells[id].position = i;
    }

    int pop() {
        const int id = heap.front(), tail = heap.back();
        heap.pop_back();
        cells[id].position = -2;
        if (heap.empty())
            return id;
        int i = 0;
        const int end = static_cast<int>(heap.size());
        while (2 * i + 1 < end) {
            int child = 2 * i + 1;
            if (child + 1 < end && cells[heap[child + 1]].onset < cells[heap[child]].onset)
                ++child;
            const int other = heap[child];
            if (cells[tail].onset <= cells[other].onset)
                break;
            heap[i] = other;
            cells[other].position = i;
            i = child;
        }
        heap[i] = tail;
        cells[tail].position = i;
        return id;
    }
};

struct Prefix {
    int donor, offset;
};
template <class Link> struct alignas(64) Page {
    Link entries[7];
    int next, used;
};
static_assert(sizeof(Page<Prefix>) == 64);

// At most one partial page per cell, plus one full page per seven prefixes.
// Recycle before advancing a page, so memory does not grow with path length.
template <class Link> class Pages {
    using Block = Page<Link>;
    std::unique_ptr<Block[]> pages;
    int fresh = 0, spare = -1;
    const int limit;

  public:
    explicit Pages(int bound) : pages(new Block[bound]), limit(bound) {}

    void add(int& head, Link prefix) {
        if (head < 0 || pages[head].used == 7) {
            const int id = spare >= 0 ? spare : fresh++;
            if (id >= limit)
                throw std::length_error("prefix pool");
            if (spare >= 0)
                spare = pages[id].next;
            pages[id] = Block{};
            pages[id].next = head;
            head = id;
        }
        Block& p = pages[head];
        p.entries[p.used++] = prefix;
    }

    Block take(int& head) {
        const int id = head;
        const auto p = pages[id];
        head = p.next;
        pages[id].next = spare;
        spare = id;
        return p;
    }
};

// All coordinates and offsets are in [0,n), n <= 128. Packed addition
// therefore cannot carry between bytes, including at periodic boundaries.
int pack(int x, int y, int z) { return (x << 16) + (y << 8) + z; }
}  // namespace

template <bool timing> static int compute(int n, int nd, int extended, double min_fraction,
                                   const int32_t* starts, const int32_t* offset,
                                   const double* weight, const double* source, const double* density,
                                   double* onset, double* moments, const int32_t* ranks, double* estimate,
                                   double depth, double* escaped, const double* chords) {
    if (n < 8 || n > 128 || (n & (n - 1)) || (nd != 96 && nd != 384) ||
        !(min_fraction >= 0 && min_fraction < 1))
        return 1;
    try {
        const int count = n * n * n, mask = n - 1;
        std::vector<Cell> cells(count);
        std::vector<Extra> extra(extended ? count : 0);
        std::vector<int> coords(count);
        Order order(count, cells.data());
        int donors = 0;
        for (int i = 0; i < count; ++i) {
            coords[i] = pack(i / (n * n), (i / n) & mask, i & mask);
            Cell& a = cells[i];
            a.position = a.page = -1;
            const bool strong = source[i] > min_fraction * density[i];
            donors += strong;
            a.rate = strong ? source[i] : 0;
            a.intercept = strong ? density[i] : density[i] - source[i];
            a.onset = a.rate > 0 ? a.intercept / a.rate : 2.0;
            if (a.onset < 1.0)
                order.decrease(i);
        }
        using Link = std::conditional_t<timing, priority::Link, Prefix>;
        std::vector<priority::Channel> incoming;
        std::vector<int> permutation;
        Pages<Link> pages(count + donors * nd / 7);
        std::vector<int> shifts(starts[nd]), direction(starts[nd]);
        for (int k = 0; k < nd; ++k)
            for (int j = starts[k]; j < starts[k + 1]; ++j) {
                shifts[j] = pack(offset[3 * j], offset[3 * j + 1], offset[3 * j + 2]);
                direction[j] = k;
            }

        while (!order.empty()) {
            const int id = order.pop();
            const double t = cells[id].onset;
            // For every retained prefix j, a_j is the maximum onset upstream.
            // Add u_j * max(t_i - a_j, 0) to the static threshold equation.
            // Only the first cell above this prefix maximum needs an update.
            auto advance = [&](int donor, int start, int k, bool direct, double ready) {
                const int xyz = coords[donor];
                const double rate = source[donor] * weight[k], gain = rate * (1.0 - t);
                for (int j = start; j < starts[k + 1]; ++j) {
                    const int v = xyz + shifts[j];
                    const int target =
                        (((v >> 16) & mask) * n + ((v >> 8) & mask)) * n + (v & mask);
                    Cell& a = cells[target];
                    if (a.position == -2 || a.onset <= t)
                        continue;
                    if constexpr (timing) {
                        pages.add(a.page, {donor, j, ready});
                        estimate[target] += rate * (1.0 - ready);
                    } else {
                        pages.add(a.page, {donor, j});
                    }
                    a.rate += rate;
                    a.intercept += rate * t;
                    // Clamp only rounding excursions of the weighted average.
                    a.onset = std::clamp(a.intercept / a.rate, t, a.onset);
                    if (a.onset < 1.0)
                        order.decrease(target);
                    a.square += gain * gain;
                    a.early += rate * std::max(0.0, 0.96875 - t);
                    if (j - starts[k] < 6)
                        a.near += gain;
                    if (direct)
                        a.direct += gain;
                    if (extended) {
                        Extra& e = extra[target];
                        e.distance += gain * (j - starts[k] + 1);
                        e.width += gain * (1.0 - t);
                        e.strongest = std::max(e.strongest, gain);
                        if (t > 0.96875)
                            e.last += gain;
                    }
                    return;
                }
                // Count only yields reaching the end of an 8L prefix.
                // The continuous channel is kept intact for the legacy inventory.
                if constexpr (timing) escaped[donor] += rate * (1.0 - ready);
                moments[7 * count + donor] += gain;
                if (extended)
                    moments[12 * count + donor] += rate;
            };
            if constexpr (timing) incoming.clear();
            while (cells[id].page >= 0) {
                const auto p = pages.take(cells[id].page);
                for (int j = 0; j < p.used; ++j) {
                    const auto link = p.entries[j];
                    const int k = direction[link.offset];
                    if constexpr (timing) {
                        incoming.push_back({link.donor, link.offset + 1, k,
                                            ranks[nd + link.offset], link.ready,
                                            source[link.donor] * weight[k],
                                            chords ? chords[nd + link.offset] : 0.});
                    } else {
                        advance(link.donor, link.offset + 1, k, false, t);
                    }
                }
            }
            const bool strong = source[id] > min_fraction * density[id];
            if constexpr (timing) {
                const auto external = incoming.size();
                if (strong)
                    for (int k = 0; k < nd; ++k)
                        incoming.push_back({id, starts[k], k, ranks[k], 0, source[id] * weight[k],
                                            chords ? chords[k] : 0.});
                priority::split(incoming, permutation, density[id] - (strong ? 0 : source[id]), depth);
                for (std::size_t j = 0; j < incoming.size(); ++j) {
                    const auto& a = incoming[j];
                    advance(a.donor, a.next, a.ray, j >= external, a.start);
                }
            } else if (strong) {
                for (int k = 0; k < nd; ++k)
                    advance(id, starts[k], k, true, t);
            }
        }

        for (int i = 0; i < count; ++i) {
            const Cell& a = cells[i];
            const bool strong = source[i] > min_fraction * density[i];
            const double incoming = std::max(0.0, a.rate - (strong ? source[i] : 0.0));
            const double excess = a.rate - a.intercept;
            const double gain = std::max(0.0, density[i] - source[i] + excess);
            onset[i] = std::min(a.onset, 1.1);
            moments[i] = gain;
            moments[count + i] = incoming;
            moments[2 * count + i] = a.early;
            moments[3 * count + i] = gain + incoming / 32.0;
            moments[4 * count + i] = a.near;
            moments[5 * count + i] = a.direct;
            moments[6 * count + i] = a.square;
            if (extended) {
                const Extra& e = extra[i];
                moments[8 * count + i] = e.distance;
                moments[9 * count + i] = e.width;
                moments[10 * count + i] = e.strongest;
                moments[11 * count + i] = e.last;
            }
        }
    } catch (const std::bad_alloc&) {
        return 2;
    } catch (const std::length_error&) {
        return 3;
    }
    return 0;
}


extern "C" int ordered_features_v2(int n, int nd, int extended, double min_fraction,
                                   const int32_t* starts, const int32_t* offset,
                                   const double* weight, const double* source, const double* density,
                                   double* onset, double* moments) {
    return compute<false>(n, nd, extended, min_fraction, starts, offset, weight, source, density,
                          onset, moments, nullptr, nullptr, 0., nullptr, nullptr);
}

extern "C" int ordered_priority_v3(int n, int nd, int extended, double min_fraction,
                                   const int32_t* starts, const int32_t* offset,
                                   const double* weight, const double* source, const double* density,
                                   double* onset, double* moments, const int32_t* ranks, double* estimate,
                                   double depth, double* escaped, const double* chords) {
    return compute<true>(n, nd, extended, min_fraction, starts, offset, weight, source, density,
                         onset, moments, ranks, estimate, depth, escaped, chords);
}

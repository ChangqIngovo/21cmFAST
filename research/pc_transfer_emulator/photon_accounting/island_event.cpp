// Compressed activation graph. A link stores one starting exposure for one
// source and direction. A site only resolves geometrical arrival ranks once.
// Normalize hydrogen to unit mean. No intensities or pulse histories are saved.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>
#include "island_priority.hpp"

namespace {
struct Link {
    int donor, j;
    double start;
};
struct Queue {
    int head = -1, tail = -1;
};
struct alignas(64) Site {
    // The unspent balance before activation is intercept - t * rate.
    double intercept, rate, need, batch, share, mass, depth;
    Queue waiting;
};
static_assert(sizeof(Site) == 64);

constexpr int chunk = 15;
struct alignas(64) Page {
    Link items[chunk];
    int used, next;
};
static_assert(sizeof(Page) == 256);

// FIFO lists preserve summation order. A link belongs to just one waiting
// site, rank bucket or deferred list. Allow one partial tail per list and
// a few in-flight pages during nested destructive traversals.
struct Pool {
    const int limit;
    std::unique_ptr<Page[]> pages;
    int fresh = 0, free_head = -1;
    explicit Pool(int bound) : limit(bound), pages(new Page[bound]) {}
    void add(Queue& q, const Link& link) {
        if (q.tail < 0 || pages[q.tail].used >= chunk) {
            int id = free_head;
            if (id < 0) {
                if (fresh == limit) throw std::length_error("activation queue overflow");
                id = fresh++;
            } else {
                free_head = pages[id].next;
            }
            Page& p = pages[id];
            p.used = 0;
            p.next = -1;
            if (q.tail < 0) q.head = id;
            else pages[q.tail].next = id;
            q.tail = id;
        }
        Page& p = pages[q.tail];
        p.items[p.used++] = link;
    }
    template <class F> void scan(const Queue& q, F f) {
        for (int id = q.head; id >= 0; id = pages[id].next) {
            const Page& p = pages[id];
            if (p.next >= 0) __builtin_prefetch(&pages[p.next]);
            for (int j = 0; j < p.used; ++j) f(p.items[j]);
        }
    }
    template <class F> void drain(Queue& q, F f) {
        while (q.head >= 0) {
            const int id = q.head;
            Page& p = pages[id];
            if (p.next >= 0) __builtin_prefetch(&pages[p.next]);
            for (int j = 0; j < p.used; ++j) f(p.items[j]);
            q.head = p.next;
            p.next = free_head;
            free_head = id;
        }
        q.tail = -1;
    }
};

// n <= 128. The sum of two residues fits in a byte, with no lane carry.
int pack(int x, int y, int z) { return (x << 16) + (y << 8) + z; }
}  // namespace

extern "C" int activation_v3(int n, int nd, int closure, double cutoff, double weak_limit,
                             const int* starts,
                             const int* offsets, const double* weights, const int* rank,
                             const double* source, const double* density,
                             double* x, double* info, const double* tau) {
    constexpr int intervals = 32;
    // Resolve the remaining finite-opacity tail only once at full exposure.
    constexpr double tail = 0.16;
    const bool carry = closure & 1;
    const bool resolve_all = closure & 2;
    const bool finite = closure & 4;
    const bool opaque = closure & 8;
    const bool freeze = closure & 16;
    if (closure < 0 || closure > 31 || (carry && !freeze) || (finite && opaque)) return 3;
    // Leave a positive remainder on each next-dose link. A zero-length
    // arrival would otherwise have to be scheduled in a later interval.
    constexpr double max_delay = 0.99 / intervals;
    const bool mixed = nd == 480;
    if (n < 8 || n > 128 || (n & (n - 1)) ||
        (mixed ? !(weak_limit > cutoff) : (nd != 96 && nd != 384)) ||
        !(cutoff >= 0 && cutoff < 1)) return 1;
    try {
        const int N = n * n * n, mask = n - 1, size = nd + starts[nd];
        const int nr = 1 + *std::max_element(rank, rank + size);
        std::vector<int> shift(size), dir(size), coords(N), next(size), touched;
        std::vector<Site> sites(N);
        std::vector<Queue> bucket(nr);
        // 0 pending, 1 resolving in this interval, 2 transparent to later links.
        std::vector<unsigned char> state(N);
        Queue deferred;
        double escaped = 0, compensation = 0, max_need = 0, overdraw = 0;
        int64_t links = 0, opened = 0, late = 0, events = 0, trial = 0, reaches = 0;
        // 0 for purely local absorption, 1 for 96 directions, 2 for 384.
        std::vector<unsigned char> family(N);
        for (int r = 0; r < nd; ++r) {
            dir[r] = r;
            next[r] = nd + starts[r];
            if (starts[r] >= starts[r + 1] || rank[r] < 0 || !(tau[r] > 0)) return 2;
            for (int j = starts[r]; j < starts[r + 1]; ++j) {
                // Advancing into a bucket that is being drained would corrupt it.
                int prev = j == starts[r] ? r : nd + j - 1;
                if (rank[nd + j] <= rank[prev] || !(tau[nd + j] > 0)) return 2;
                shift[nd + j] = pack(offsets[3 * j], offsets[3 * j + 1], offsets[3 * j + 2]);
                dir[nd + j] = r;
                next[nd + j] = (j + 1 == starts[r + 1] ? -1 : nd + j + 1);
            }
        }
        for (int i = 0; i < N; ++i) {
            coords[i] = pack(i / (n * n), (i / n) & mask, i & mask);
            const bool active = source[i] > density[i] * cutoff;
            if (active) {
                const bool coarse = nd == 96 || (mixed && source[i] <= weak_limit * density[i]);
                family[i] = coarse ? 1 : 2;
                links += coarse ? 96 : 384;
                info[coarse ? 10 : 11] += 1;
                if (coarse) info[12] += source[i];
            }
            sites[i].intercept = density[i] - (active ? 0 : source[i]);
            sites[i].rate = active ? source[i] : 0;
        }
        Pool pool(static_cast<int>(N + nr + links / chunk + 8));
        auto unpack = [&](int v) {
            return (((v >> 16) & mask) * n + ((v >> 8) & mask)) * n + (v & mask);
        };
        auto target = [&](const Link& l) { return unpack(coords[l.donor] + shift[l.j]); };
        auto rate = [&](const Link& l) { return source[l.donor] * weights[dir[l.j]]; };

        for (int step = 1; step <= intervals; ++step) {
            const double left = (step - 1.) / intervals, right = double(step) / intervals;
            const bool last = step == intervals;
            auto due = [&](const Site& a) {
                return a.rate > 0 && ((last && resolve_all) ||
                    a.intercept < right * a.rate + (last ? tail : 0));
            };
            auto activate = [&](int i, int cursor, int donor, int incoming) {
                ++opened;
                Site& a = sites[i];
                state[i] = 1;
                a.need = a.intercept - right * a.rate;
                double deferred_rate = 0.;
                // Freeze the prior neutral column before any current-rank
                // arrivals. A pending site's depth counts previously queued
                // links. Source chords always precede the FIFO waiting list.
                const double left_rate = freeze ? a.share : a.rate;
                const double h = freeze ? a.mass : std::max(0., a.intercept - left * a.rate);
                int old_links = static_cast<int>(a.depth);
                a.mass = a.batch = a.share = a.depth = 0.;
                auto enqueue = [&](Link l) {
                    const bool previous = freeze ? (l.j < nd || old_links-- > 0)
                                                 : (l.donor != donor || l.j != incoming);
                    if (rank[l.j] <= cursor) {
                        // The current rank already spent these photons.
                        // In the deferred list start stores the fraction
                        // eligible for a next-interval debit.
                        l.start = 1.;
                        if (!last) {
                            pool.add(deferred, l);
                            if (carry) deferred_rate += rate(l);
                        }
                        return;
                    }
                    // Newly arrived links retain their full transmitted
                    // fluence. Only old links can leak at the left edge.
                    if (previous && left_rate > 0 && l.start < left) {
                        const double t = tau[l.j];
                        const double past = t * left_rate * (left - l.start);
                        const double factor = finite && past <= 27 ? -std::expm1(-past) : 1.;
                        const double leak = opaque || t * h > 27 ? 0. :
                            std::log1p(std::exp(-t * h) * factor) / t;
                        l.start = left - std::min(left - l.start, leak / left_rate);
                    }
                    a.mass += rate(l) * (right - l.start);
                    pool.add(bucket[rank[l.j]], l);
                };
                if (family[i]) {
                    const int first = mixed && family[i] == 2 ? 96 : 0;
                    const int last_ray = family[i] == 1 ? 96 : nd;
                    for (int j = first; j < last_ray; ++j) enqueue({i, j, 0.});
                }
                pool.drain(a.waiting, enqueue);
                // The pre-activation line is retired. Reuse its two scalars
                // for rate committed to the next interval and delay per link.
                a.intercept = deferred_rate;
                a.rate = 0.;
                overdraw = std::max(overdraw, -a.need - a.mass);
                a.need = std::max(0., a.need + a.mass);
            };
            auto advance = [&](Link l, int cursor) {
                const int xyz = coords[l.donor];
                const double w = rate(l);
                for (int j = next[l.j]; j != -1; j = next[j]) {
                    ++trial;
                    const int i = unpack(xyz + shift[j]);
                    if (state[i] == 2) continue;
                    ++reaches;
                    l.j = j;
                    Site& a = sites[i];
                    if (state[i] == 1) {
                        a.mass += w * (right - l.start);
                        pool.add(bucket[rank[j]], l);
                    } else {
                        pool.add(a.waiting, l);
                        if (freeze) a.batch += 1.;
                        a.intercept += w * l.start;
                        a.rate += w;
                        if (cursor >= 0 && due(a)) {
                            ++late;
                            activate(i, cursor, l.donor, j);
                        }
                    }
                    return;
                }
                // Compensate sums over up to 384 * 128^3 escaping links.
                const double contribution = w * (1. - l.start) - compensation;
                const double sum = escaped + contribution;
                compensation = (sum - escaped) - contribution;
                escaped = sum;
            };
            for (int i = 0; i < N; ++i) {
                if (state[i]) continue;
                Site& a = sites[i];
                if (freeze) {
                    // These scalars become rank accumulators on activation.
                    a.mass = std::max(0., a.intercept - left * a.rate);
                    a.share = a.rate;
                    a.depth = a.batch;
                }
                if (due(a)) activate(i, -1, -1, -1);
            }

            for (int r = 0; r < nr; ++r) {
                Queue& q = bucket[r];
                if (q.head < 0) continue;
                touched.clear();
                pool.scan(q, [&](const Link& l) {
                    ++events;
                    int i = target(l);
                    if (state[i] == 2) return;
                    Site& a = sites[i];
                    if (a.batch == 0) touched.push_back(i);
                    const double amount = rate(l) * (right - l.start);
                    a.batch += amount;
                    a.depth += amount * tau[l.j];
                });
                for (int i : touched) {
                    Site& a = sites[i];
                    const double d = a.batch > 0 ? a.depth / a.batch : 110.;
                    double absorbed = priority::absorbed(a.batch, a.need, d);
                    const double room = d * (a.need - a.batch);
                    a.mass = std::max(0., a.mass - a.batch);
                    // Only fully absorbed, already deferred links can pay
                    // later. Unseen channels cannot finance current leakage.
                    if (!last) {
                        const double required = a.need - a.mass - max_delay * a.intercept;
                        absorbed = std::min(a.batch, std::max(absorbed, required));
                    }
                    // Round negligible transmission before deciding whether
                    // the channel is available for a subsequent debit.
                    if (freeze && a.batch - absorbed < 1.e-12 * a.batch) absorbed = a.batch;
                    a.share = a.batch > 0 ? absorbed / a.batch : 1.;
                    a.need = std::max(0., a.need - absorbed);
                    if (a.need < 1.e-14 * density[i]) {
                        a.need = 0.;
                        state[i] = 2;
                    }
                    // A binary decision based on tiny transmission can make
                    // a translated field spend a different future amount.
                    // Only use the opaque asymptote in priority::absorbed
                    // (optical margin > 36). Ramp the eligible rate from
                    // zero to full over five more optical depths.
                    a.depth = carry ? std::clamp((room - 36.) / 5., 0., 1.) : 0.;
                    a.batch = 0.;
                }
                pool.drain(q, [&](Link l) {
                    Site& a = sites[target(l)];
                    const double fraction = carry ?
                        std::clamp((right - l.start) * intervals, 0., 1.) : 0.;
                    l.start += a.share * (right - l.start);
                    if (a.share < 1. && l.start < right) advance(l, r);
                    else if (!last) {
                        // Weight a newly arrived link by its fraction
                        // of the current exposure, capped at one.
                        l.start = a.depth * fraction;
                        if (carry) a.intercept += rate(l) * l.start;
                        pool.add(deferred, l);
                    }
                });
                for (int i : touched) sites[i].share = sites[i].depth = 0.;
            }
            for (int i = 0; i < N; ++i) {
                if (state[i] != 1) continue;
                if (!last) {
                    Site& a = sites[i];
                    if (carry && a.intercept > 0 && a.need > 0) {
                        a.rate = std::min(max_delay, a.need / a.intercept);
                        const double charged = a.rate * a.intercept;
                        a.need = std::max(0., a.need - charged);
                        info[13] += 1;
                        info[14] += charged / N;
                        info[15] = std::max(info[15], a.rate * intervals);
                    }
                    max_need = std::max(max_need, a.need);
                }
                state[i] = 2;
            }
            pool.drain(deferred, [&](Link l) {
                // Subtract the reserved photons once at the current target,
                // before advancing the link to any subsequent site.
                l.start = carry ? right + l.start * sites[target(l)].rate : right;
                advance(l, -1);
            });
        }
        for (int i = 0; i < N; ++i) {
            const Site& a = sites[i];
            x[i] = state[i] ? a.need / density[i]
                            : std::clamp((a.intercept - a.rate) / density[i], 0., 1.);
        }
        info[0] = escaped / N;
        info[1] = max_need;
        info[2] = opened;
        info[3] = late;
        info[4] = events;
        info[5] = trial;
        info[6] = reaches;
        info[7] = pool.fresh;
        info[8] = pool.limit;
        info[9] = overdraw;
        return 0;
    } catch (const std::bad_alloc&) {
        return -1;
    } catch (const std::length_error&) {
        return -2;
    }
}

// Causal grey illumination features on a periodic grid with a finite source-centred domain.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace {
struct Path {
    int child = -1;
    int sibling = -1;
    int x = 0, y = 0, z = 0;
    double weight = 0;
    double terminal_weight = 0;
};
struct PackedPath {
    int subtree_end;
    int wrapped_offset;
    double weight;
    double terminal_weight;
};
struct Geometry {
    std::vector<PackedPath> walk;
    // A blocked node parks its full subtree. Store the first index beyond each
    // subtree so open segments scan in order and a blocked subtree skips in O(1).
    void pack(const std::vector<Path> &nodes, int index, int width) {
        const auto &path = nodes[index];
        const int packed_index = static_cast<int>(walk.size());
        const int wrapped_offset = (path.x * width + path.y) * width + path.z;
        walk.push_back({0, wrapped_offset, path.weight, path.terminal_weight});
        for (int child = path.child; child >= 0; child = nodes[child].sibling) {
            pack(nodes, child, width);
        }
        walk[packed_index].subtree_end = static_cast<int>(walk.size());
    }
    Geometry(int n, int periods, int directions, const double *rays, const double *weights) {
        std::vector<Path> nodes{Path{}};
        const int lo = -(n * periods / 2);
        const int hi = (n * periods - 1) / 2;
        for (int dir = 0; dir < directions; ++dir) {
            const auto *v = rays + 3 * dir;
            int cell[3] = {};
            int parent = 0;
            double next[3], pitch[3];
            for (int a = 0; a < 3; ++a) {
                pitch[a] = v[a] == 0 ? std::numeric_limits<double>::infinity() : 1 / std::abs(v[a]);
                next[a] = 0.5 * pitch[a];
            }
            for (;;) {
                const double edge = std::min({next[0], next[1], next[2]});
                for (int a = 0; a < 3; ++a)
                    if (next[a] <= edge + 1e-10) {
                        cell[a] += (v[a] > 0) - (v[a] < 0);
                        next[a] += pitch[a];
                    }
                if (std::min({cell[0], cell[1], cell[2]}) < lo ||
                    std::max({cell[0], cell[1], cell[2]}) > hi)
                    break;
                const int x = (cell[0] % n + n) % n;
                const int y = (cell[1] % n + n) % n;
                const int z = (cell[2] % n + n) % n;
                int previous = -1;
                int child = nodes[parent].child;
                while (child >= 0 &&
                       !(nodes[child].x == x && nodes[child].y == y && nodes[child].z == z)) {
                    previous = child;
                    child = nodes[child].sibling;
                }
                if (child < 0) {
                    child = static_cast<int>(nodes.size());
                    Path item;
                    item.x = x;
                    item.y = y;
                    item.z = z;
                    nodes.push_back(item);
                    if (previous < 0)
                        nodes[parent].child = child;
                    else
                        nodes[previous].sibling = child;
                }
                nodes[child].weight += weights[dir];
                parent = child;
            }
            nodes[parent].terminal_weight += weights[dir];
        }
        walk.reserve(nodes.size());
        pack(nodes, 0, 2 * n);
    }
};

// Each unopened grid cell has at most one pending event, whose time only decreases.
struct Heap {
    const std::vector<double> &time;
    std::vector<int> cells, position;
    explicit Heap(const std::vector<double> &t) : time(t), position(t.size(), -1) {}
    bool before(int a, int b) const { return time[a] < time[b] || (time[a] == time[b] && a < b); }
    void swap_at(int a, int b) {
        std::swap(cells[a], cells[b]);
        position[cells[a]] = a;
        position[cells[b]] = b;
    }
    void earlier(int cell) {
        int i = position[cell];
        if (i < 0) {
            i = static_cast<int>(cells.size());
            position[cell] = i;
            cells.push_back(cell);
        }
        while (i > 0 && before(cell, cells[(i - 1) / 2])) {
            int j = (i - 1) / 2;
            swap_at(i, j);
            i = j;
        }
    }
    int pop() {
        const int cell = cells.front();
        const int last = cells.back();
        cells.pop_back();
        position[cell] = -1;
        if (!cells.empty()) {
            cells[0] = last;
            position[last] = 0;
            int i = 0;
            while (2 * i + 1 < static_cast<int>(cells.size())) {
                int j = i * 2 + 1;
                if (j + 1 < static_cast<int>(cells.size()) && before(cells[j + 1], cells[j]))
                    ++j;
                if (!before(cells[j], last))
                    break;
                swap_at(i, j);
                i = j;
            }
        }
        return cell;
    }
};
struct Packet {
    int donor;
    int node;
};
// Cell-local stacks preserve LIFO arrival order. Keeping adjacent packets in
// one chunk avoids pointer chasing through the entire frontier at every opening.
struct Pending {
    static constexpr int packets_per_chunk = 32;
    struct Chunk {
        Packet entries[packets_per_chunk];
        int previous;
        int used;
    };
    std::vector<int> heads;
    std::vector<Chunk> chunks;
    int free_chunk = -1;
    size_t live_packets = 0;
    size_t peak_packets = 0;
    explicit Pending(int n) : heads(n, -1) { chunks.reserve(n / packets_per_chunk); }
    void park(int target, int donor, int node) {
        int head = heads[target];
        if (head < 0 || chunks[head].used == packets_per_chunk) {
            int fresh = free_chunk;
            if (fresh >= 0) {
                free_chunk = chunks[fresh].previous;
            } else {
                constexpr size_t limit = (size_t(12) << 30) / sizeof(Chunk);
                if (chunks.size() >= limit)
                    throw std::length_error(
                        "Angular feature frontier exceeds addressable packet count");
                if (chunks.size() == chunks.capacity()) {
                    const size_t next =
                        std::min(limit, std::max<size_t>(1024, chunks.size() + chunks.size() / 2));
                    chunks.reserve(next);
                }
                fresh = static_cast<int>(chunks.size());
                chunks.emplace_back();
            }
            chunks[fresh].previous = head;
            chunks[fresh].used = 0;
            head = fresh;
            heads[target] = head;
        }
        auto &chunk = chunks[head];
        chunk.entries[chunk.used] = {donor, node};
        ++chunk.used;
        ++live_packets;
        peak_packets = std::max(peak_packets, live_packets);
    }
    Packet release(int target) {
        const int head = heads[target];
        auto &chunk = chunks[head];
        --chunk.used;
        const Packet packet = chunk.entries[chunk.used];
        if (chunk.used == 0) {
            heads[target] = chunk.previous;
            chunk.previous = free_chunk;
            free_chunk = head;
        }
        --live_packets;
        return packet;
    }
};

void evaluate(int n, const Geometry &high, const Geometry &low, double diffuse_fraction,
              const double *source, const double *capacity, double *xhi, double *opening,
              double *final_rate, double *info, int ns, const double *times, double *history,
              int ne, const double *escape_times, double *escaped_history) {
    const int count = n * n * n;
    std::vector<double> remaining(capacity, capacity + count);
    std::vector<double> rate(source, source + count);
    std::vector<double> last_update(count, 0.0);
    std::vector<double> event(count, 2.0);
    std::vector<double> added(count, 0.0);
    std::vector<unsigned char> open(count, 0);
    std::vector<unsigned char> bright(count, 0);
    const int width = 2 * n;
    std::vector<int> touched;
    std::vector<int> donor_base(count);
    std::vector<int> periodic_targets;
    Heap queue(event);
    Pending pending(count);
    long double emitted = 0, atoms = 0, escaped = 0, escape_rate = 0;
    for (int i = 0; i < count; ++i) {
        emitted += source[i];
        atoms += capacity[i];
    }
    for (int i = 0; i < count; ++i) {
        donor_base[i] = ((i / (n * n)) * width + (i / n) % n) * width + i % n;
        bright[i] = source[i] >= diffuse_fraction * static_cast<double>(emitted / count);
        if (source[i] > 0 && capacity[i] < source[i]) {
            event[i] = capacity[i] / source[i];
            queue.earlier(i);
        }
    }
    double first_escape = 1.0;
    int cleared = 0, sample = 0, escape_sample = 0;
    auto sample_until = [&](double t) {
        while (sample < ns && times[sample] <= t) {
            const double at = times[sample];
            if (history) {
                double *out = history + static_cast<size_t>(sample) * count;
                for (int i = 0; i < count; ++i)
                    out[i] = open[i] ? 0.0
                                     : std::clamp((remaining[i] - (at - last_update[i]) * rate[i]) /
                                                      capacity[i],
                                                  0.0, 1.0);
            }
            ++sample;
        }
        while (escape_sample < ne && escape_times[escape_sample] <= t) {
            const double at = escape_times[escape_sample];
            const long double tail = cleared == count
                                         ? std::max(0.L, emitted * at - atoms)
                                         : std::max(0.L, escaped - (1. - at) * escape_rate);
            escaped_history[escape_sample++] = static_cast<double>(tail / atoms);
        }
    };
    if (!queue.cells.empty()) {
        // With both coordinates reduced modulo n, their sum lies in [0, 2n).
        // One lookup gives the periodic target, or -1 once that cell has opened.
        periodic_targets.resize(width * width * width);
        for (int i = 0; i < width; ++i) {
            for (int j = 0; j < width; ++j) {
                for (int k = 0; k < width; ++k) {
                    const int offset = (i * width + j) * width + k;
                    periodic_targets[offset] = ((i % n) * n + j % n) * n + k % n;
                }
            }
        }
    }
    while (!queue.cells.empty()) {
        const int cell = queue.pop();
        const double now = event[cell];
        sample_until(now);
        open[cell] = 1;
        const int base = donor_base[cell];
        for (int x_offset : {0, n * width * width}) {
            for (int y_offset : {0, n * width}) {
                for (int z_offset : {0, n}) {
                    periodic_targets[base + x_offset + y_offset + z_offset] = -1;
                }
            }
        }
        opening[cell] = now;
        ++cleared;
        if (cleared == count) {
            first_escape = std::min(first_escape, now);
            escaped = std::max(0.L, emitted - atoms);
            escape_rate = emitted;
            break;
        }
        auto advance = [&](int donor, int origin) {
            const auto &nodes = (bright[donor] ? high : low).walk;
            const int *targets = periodic_targets.data() + donor_base[donor];
            const double luminosity = source[donor];
            const double finish = luminosity * (1.0 - now);
            const int stop = nodes[origin].subtree_end;
            if (nodes[origin].terminal_weight != 0) {
                first_escape = std::min(first_escape, now);
                escaped += nodes[origin].terminal_weight * finish;
                escape_rate += nodes[origin].terminal_weight * luminosity;
            }
            for (int node_index = origin + 1; node_index < stop;) {
                const auto &node = nodes[node_index];
                const int target = targets[node.wrapped_offset];
                if (target < 0) {
                    if (node.terminal_weight != 0) {
                        first_escape = std::min(first_escape, now);
                        escaped += node.terminal_weight * finish;
                        escape_rate += node.terminal_weight * luminosity;
                    }
                    ++node_index;
                } else {
                    if (added[target] == 0) {
                        touched.push_back(target);
                    }
                    added[target] += luminosity * node.weight;
                    pending.park(target, donor, node_index);
                    node_index = node.subtree_end;
                }
            }
        };
        if (source[cell] > 0) {
            advance(cell, 0);
        }
        while (pending.heads[cell] >= 0) {
            const auto packet = pending.release(cell);
            advance(packet.donor, packet.node);
        }
        for (int target : touched) {
            remaining[target] =
                std::max(0.0, remaining[target] - (now - last_update[target]) * rate[target]);
            last_update[target] = now;
            rate[target] += added[target];
            added[target] = 0;
            double when = now + remaining[target] / rate[target];
            if (when < 1 && when < event[target]) {
                event[target] = when;
                queue.earlier(target);
            }
        }
        touched.clear();
    }
    sample_until(1.0);
    long double absorbed = 0;
    for (int i = 0; i < count; ++i) {
        if (open[i])
            xhi[i] = 0;
        else {
            xhi[i] =
                std::clamp((remaining[i] - (1 - last_update[i]) * rate[i]) / capacity[i], 0.0, 1.0);
            opening[i] = 1;
        }
        final_rate[i] = rate[i] / capacity[i];
        absorbed += static_cast<long double>(capacity[i]) * (1. - xhi[i]);
    }
    info[0] = static_cast<double>(escaped / atoms);
    info[1] = static_cast<double>(std::abs(emitted - absorbed - escaped) / atoms);
    info[2] = static_cast<double>(pending.peak_packets);
    info[3] = static_cast<double>(escape_rate / atoms);
    info[4] = first_escape;
}
}  // namespace

extern "C" void *pc_event_paths(int n, int periods, int q, const double *rays,
                                const double *weights) {
    try {
        return new Geometry(n, periods, q, rays, weights);
    } catch (...) {
        return nullptr;
    }
}
extern "C" void pc_free_event_paths(void *p) { delete static_cast<Geometry *>(p); }
extern "C" int pc_event_features_v3(int n, void *high, void *low, double diffuse, const double *s,
                                    const double *c, double *xhi, double *opening, double *rate,
                                    double *info, int ns, const double *times, double *history,
                                    int ne, const double *escape_times, double *escaped_history) {
    if (n < 2 || n > 128 || !high || !low || diffuse < 0)
        return 1;
    try {
        evaluate(n, *static_cast<Geometry *>(high), *static_cast<Geometry *>(low), diffuse, s, c,
                 xhi, opening, rate, info, ns, times, history, ne, escape_times, escaped_history);
    } catch (const std::bad_alloc &) {
        return 2;
    } catch (const std::length_error &) {
        return 3;
    }
    return 0;
}

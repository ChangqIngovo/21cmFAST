// Frozen-prefix correction. Each incoming channel carries a single effective
// start in [0,1]. Estimate its outgoing start at the unique exposure interval
// where the pooled cumulative yield first exhausts the local capacity.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace priority {
struct Link {
    int donor, offset;
    double ready;
};

struct Channel {
    int donor, next, ray, rank;
    double start, rate, chord_depth;
};

// Integrated absorption for an effective chord through the pooled atoms.
// The second term smooths the kink at fluence == capacity. The result is
// bounded by both inputs and tends to min(fluence, capacity) at large depth.
inline double absorbed(double fluence, double capacity, double depth) {
    const double m = std::min(fluence, capacity);
    const double x = depth * std::abs(fluence - capacity);
    if (x > 36) return m;
    return std::clamp(m - std::log1p(std::exp(-x) * (-std::expm1(-depth * m))) / depth,
                      0., m);
}

// The aggregate before the interval is piecewise linear. Six scalar probes
// locate the interval without advancing through a dose history.
inline void split(std::vector<Channel>& links, std::vector<int>& order, double capacity,
                  double depth = 0) {
    constexpr int doses = 32;
    auto cumulative = [&](int endpoint) {
        const double time = static_cast<double>(endpoint) / doses;
        double total = 0;
        for (const auto& a : links)
            total += a.rate * std::max(0.0, time - a.start);
        return total;
    };
    const double total = cumulative(doses);
    if (total <= capacity) {
        for (auto& a : links) a.start = 1;
        return;
    }
    int lo = 0, hi = doses;
    double used = 0;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        const double amount = cumulative(mid);
        if (amount <= capacity) {
            lo = mid;
            used = amount;
        } else {
            hi = mid;
        }
    }
    const double left = static_cast<double>(lo) / doses;
    const double right = static_cast<double>(hi) / doses;
    // Pool absorption before and after the crossing interval. Within
    // that interval use the incremental absorbed fluence for each rank.
    // A zero depth parameter selects the original opaque ablation.
    const bool finite = depth > 0;
    const double after = finite ? cumulative(hi) : 0;
    const double early = finite && used > 0 ? absorbed(used, capacity, depth) / used : 1;
    const bool directional = !links.empty() && links[0].chord_depth > 0;
    double remaining = std::max(0., capacity - early * used);
    const double late = finite && !directional && total > after
        ? std::clamp((absorbed(total, capacity, depth) - absorbed(after, capacity, depth)) /
                     (total - after), 0., 1.) : 0;
    double need = std::max(0.0, capacity - used);
    order.clear();
    for (int i = 0; i < static_cast<int>(links.size()); ++i) {
        auto& a = links[i];
        if (!finite) a.start = std::max(left, a.start);
        if (a.start < right) order.push_back(i);
        else if (finite) a.start += late * (1. - a.start);
    }
    // Rank by distance and pool ties before allocating the residual.
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return links[a].rank < links[b].rank;
    });
    for (std::size_t begin = 0; begin < order.size() && (finite || need > 0);) {
        std::size_t end = begin;
        double amount = 0, weighted = 0;
        while (end < order.size() && links[order[end]].rank == links[order[begin]].rank) {
            const auto& a = links[order[end++]];
            const double incident = a.rate * (right - std::max(left, a.start));
            amount += incident;
            if (directional) weighted += incident * a.chord_depth;
        }
        double fraction = amount > need ? need / amount : 1;
        if (directional) {
            // Share one neutral column within a tied rank. Its coefficient is
            // the photon-weighted chord optical depth for this rank only.
            const double taken = remaining > 0 && amount > 0
                ? absorbed(amount, remaining, weighted / amount) : 0.;
            fraction = amount > 0 ? taken / amount : 0.;
            remaining -= taken;
        } else if (finite) {
            const double increment = absorbed(used + amount, capacity, depth) -
                                     absorbed(used, capacity, depth);
            fraction = amount > 0 ? std::clamp(increment / amount, 0., 1.) : 0;
            used += amount;
        }
        for (std::size_t i = begin; i < end; ++i) {
            auto& a = links[order[i]];
            if (finite) {
                a.start += early * std::max(0., left - a.start) +
                           fraction * (right - std::max(left, a.start)) + late * (1. - right);
                a.start = std::clamp(a.start, 0., 1.);
            } else {
                a.start += fraction * (right - a.start);
            }
        }
        need -= amount;
        begin = end;
    }
    // Pool the future intervals. The residual depends on the path lengths
    // in the crossing interval and becomes known only after the rank scan.
    if (directional && total > after) {
        const double share = absorbed(total - after, remaining, depth) / (total - after);
        for (auto& a : links)
            a.start = std::min(1., a.start + share * (1. - std::max(right, a.start)));
    }
}
}  // namespace priority

// Frozen-prefix correction. Each incoming channel carries a single effective
// start in [0,1]. Estimate its outgoing start at the unique exposure interval
// where the pooled cumulative yield first exhausts the local capacity.
#pragma once

#include <algorithm>
#include <vector>

namespace priority {
struct Link {
    int donor, offset;
    double ready;
};

struct Channel {
    int donor, next, ray, rank;
    double start, rate;
};

// The aggregate before the interval is piecewise linear. Six scalar probes
// locate the interval without advancing through a dose history.
inline void split(std::vector<Channel>& links, std::vector<int>& order, double capacity) {
    constexpr int doses = 32;
    auto cumulative = [&](int endpoint) {
        const double time = static_cast<double>(endpoint) / doses;
        double total = 0;
        for (const auto& a : links)
            total += a.rate * std::max(0.0, time - a.start);
        return total;
    };
    if (cumulative(doses) <= capacity) {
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
    double need = std::max(0.0, capacity - used);
    order.clear();
    for (int i = 0; i < static_cast<int>(links.size()); ++i) {
        auto& a = links[i];
        a.start = std::max(left, a.start);
        if (a.start < right) order.push_back(i);
    }
    // Rank by distance and pool ties before allocating the residual.
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return links[a].rank < links[b].rank;
    });
    for (std::size_t begin = 0; begin < order.size() && need > 0;) {
        std::size_t end = begin;
        double amount = 0;
        while (end < order.size() && links[order[end]].rank == links[order[begin]].rank) {
            const auto& a = links[order[end++]];
            amount += a.rate * (right - a.start);
        }
        const double fraction = amount > need ? need / amount : 1;
        for (std::size_t i = begin; i < end; ++i) {
            auto& a = links[order[i]];
            a.start += fraction * (right - a.start);
        }
        need -= amount;
        begin = end;
    }
}
}  // namespace priority

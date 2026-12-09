#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace angular_prefix {

// Within one fixed reduction group, rays with the same sequence of visited
// cells have the same running maximum opening time for each donor. Deposit
// their combined quadrature weight once, then copy the arriving donor state
// only where their integer paths diverge.
struct Segment {
    int first_offset, length, depth;
    double weight, terminal_weight;
    std::vector<int> children;
};

inline int build(std::vector<Segment>& tree, const std::vector<int>& rays, int depth,
                 const int32_t* starts, const int32_t* offsets, const double* weights) {
    const int first_ray = rays.front();
    double total_weight = 0.;
    for (int ray : rays) total_weight += weights[ray];

    int end = depth;
    while (end < starts[first_ray+1] - starts[first_ray]) {
        const int32_t* shared = offsets + 3*(starts[first_ray]+end);
        const bool common = std::all_of(rays.begin(), rays.end(), [&](int ray) {
            const int at = starts[ray]+end;
            return at < starts[ray+1] && std::equal(shared, shared+3, offsets+3*at);
        });
        if (!common) break;
        ++end;
    }

    double terminal_weight = 0.;
    std::map<std::array<int32_t,3>, std::vector<int>> branches;
    for (int ray : rays) {
        const int at = starts[ray]+end;
        if (at == starts[ray+1]) {
            terminal_weight += weights[ray];
        } else {
            const int32_t* move = offsets+3*at;
            branches[{move[0],move[1],move[2]}].push_back(ray);
        }
    }
    const int index = static_cast<int>(tree.size());
    tree.push_back({starts[first_ray]+depth,end-depth,depth,total_weight,terminal_weight,{}});
    for (const auto& branch : branches) {
        const int child = build(tree, branch.second, end, starts, offsets, weights);
        tree[index].children.push_back(child);
    }
    return index;
}

struct Donor {
    int id;
    double arrival;
};

struct Exposure {
    const std::vector<Segment>& tree;
    const int32_t* offsets;
    const double* onset;
    const double* source;
    double* close;
    double* distant;
    double* rate;
    double* dose;
    int n, xmask, ymask, zmask;
    double near_gain, far_gain;
    double escape = 0.;

    void deposit(int index, std::vector<Donor>& donors) {
        const Segment& segment = tree[index];
        for (int j=0; j<segment.length && !donors.empty(); ++j) {
            const int32_t* move = offsets+3*(segment.first_offset+j);
            const int dx=move[0]*n*n, dy=move[1]*n, dz=move[2];
            const bool nearby = segment.depth+j < 4;
            const double gain = nearby ? near_gain : far_gain;
            double* pooled = nearby ? close : distant;
            size_t kept = 0;
            for (const Donor donor : donors) {
                const int i = donor.id;
                const int target = ((i+dx)&xmask) | ((i+dy)&ymask) | ((i+dz)&zmask);
                const double opening = onset[target], intensity = source[i]*segment.weight;
                pooled[target] += intensity*(1.-donor.arrival);
                if (opening > donor.arrival) {
                    rate[target] += gain*intensity;
                    dose[target] += gain*intensity*(opening-donor.arrival);
                }
                if (opening < 1.) donors[kept++] = {i,std::max(donor.arrival,opening)};
            }
            donors.resize(kept);
        }
        if (donors.empty()) return;
        if (segment.terminal_weight > 0.) {
            for (const auto& donor : donors)
                escape += source[donor.id]*segment.terminal_weight*(1.-donor.arrival);
        }
        for (size_t j=0; j<segment.children.size(); ++j) {
            if (j+1 == segment.children.size()) {
                deposit(segment.children[j],donors);
            } else {
                auto branch = donors;
                deposit(segment.children[j],branch);
            }
        }
    }
};

}  // namespace angular_prefix

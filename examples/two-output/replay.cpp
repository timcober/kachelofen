// Scalar host model. Each output buffer receives one word per invocation.
#include <iostream>
#include <map>
#include "compute.hpp"

int main() {
    float x, y, sum, difference;
    if (!(std::cin >> x >> y >> sum >> difference)) return 2;
    std::map<int, float> outputs;
    bool valid = true;
    compute(x, y, [&](int id, float value) {
        if (!outputs.emplace(id, value).second) {
            std::cerr << "duplicate buffer " << id << '\n';
            valid = false;
        }
    });
    if (!valid) return 1;
    const std::map<int, float> expected{{16, sum}, {17, difference}};
    for (auto [id, value] : expected) {
        if (!outputs.count(id)) {
            std::cerr << "missing buffer " << id << '\n';
            return 1;
        }
        if (outputs.at(id) != value) {
            std::cerr << "wrong value in buffer " << id << '\n';
            return 1;
        }
    }
    if (outputs.size() != expected.size()) {
        std::cerr << "unexpected output buffer\n";
        return 1;
    }
}

#pragma once
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace liteinfer {

// Optional regression trace. The directory must exist. Each row in logits.f32
// corresponds to one greedy decision, including a possible end-of-generation ID.
class TokenTrace {
public:
    void open(const std::string& directory, const std::vector<int32_t>& prompt) {
        ids_.exceptions(std::ios::badbit | std::ios::failbit);
        logits_.exceptions(std::ios::badbit | std::ios::failbit);
        ids_.open(directory + "/tokens.txt");
        logits_.open(directory + "/logits.f32", std::ios::binary);
        for (int id : prompt) ids_ << id << ' ';
        ids_ << '\n';
    }
    void record(int id, const float* logits, int vocab) {
        ids_ << id << '\n';
        logits_.write(reinterpret_cast<const char*>(logits), sizeof(float) * vocab);
    }
private:
    std::ofstream ids_, logits_;
};

} // namespace liteinfer

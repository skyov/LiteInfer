#pragma once
#include <cuda_runtime.h>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

// Diagnostic runs only. Adjacent event timestamps include device idle time
// between submissions. Drain long traces in bounded batches.
class PrefillProfile {
    struct Marker {
        cudaEvent_t event;
        const char* operation;
    };
    std::vector<Marker> markers_;
    std::map<std::string, double> totals_;
    static void check_event(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    void collect() {
        check_event(cudaEventSynchronize(markers_.back().event));
        for (size_t i = 1; i < markers_.size(); ++i) {
            float elapsed;
            check_event(cudaEventElapsedTime(&elapsed, markers_[i-1].event, markers_[i].event));
            totals_[markers_[i].operation] += elapsed;
        }
        for (auto marker : markers_) cudaEventDestroy(marker.event);
        markers_.clear();
    }
public:
    ~PrefillProfile() {
        for (auto marker : markers_) cudaEventDestroy(marker.event);
    }
    void mark(const char* operation) {
        cudaEvent_t event;
        check_event(cudaEventCreate(&event));
        markers_.push_back({event, operation});
        check_event(cudaEventRecord(event));
        if (markers_.size() >= 4096) {
            collect();
            mark("start");
        }
    }
    void print() {
        collect();
        for (const auto& entry : totals_)
            std::cerr << "PREFILL_MS " << entry.first << " " << entry.second << '\n';
    }
};

#include "liteinfer/model/gguf_loader.h"
#include <ggml.h>
#include <gguf.h>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
namespace liteinfer {
namespace {
int64_t key(const gguf_context* ctx, const std::string& name, gguf_type type) {
    auto id = gguf_find_key(ctx, name.c_str());
    if (id < 0 || gguf_get_kv_type(ctx, id) != type)
        throw std::runtime_error("Missing or invalid GGUF key: " + name);
    return id;
}
}
GgufLoader::GgufLoader(const std::string& path) : path_(path) {
    gguf_init_params p{};
    p.no_alloc = true;
    ctx_ = gguf_init_from_file(path.c_str(), p);
    if (!ctx_) throw std::runtime_error("Cannot open GGUF: " + path);
}
GgufLoader::~GgufLoader() { if (ctx_) gguf_free(ctx_); }
int64_t GgufLoader::tensor_count() const { return gguf_get_n_tensors(ctx_); }
uint32_t GgufLoader::u32(const std::string& name) const {
    return gguf_get_val_u32(ctx_, key(ctx_, name, GGUF_TYPE_UINT32));
}
float GgufLoader::f32(const std::string& name) const {
    return gguf_get_val_f32(ctx_, key(ctx_, name, GGUF_TYPE_FLOAT32));
}
std::string GgufLoader::str(const std::string& name) const {
    return gguf_get_val_str(ctx_, key(ctx_, name, GGUF_TYPE_STRING));
}
GgufRawTensor GgufLoader::read_raw(const std::string& name) const {
    auto id = gguf_find_tensor(ctx_, name.c_str());
    if (id < 0) throw std::runtime_error("Missing tensor: " + name);
    auto type = gguf_get_tensor_type(ctx_, id);
    auto traits = ggml_get_type_traits(type);
    if (!traits) throw std::runtime_error("Unsupported type: " + name);
    GgufRawTensor result;
    result.name = name;
    result.type = ggml_type_name(type);
    const auto* dims = gguf_get_tensor_ne(ctx_, id);
    size_t count = 1;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (dims[d] < 1 || static_cast<uint64_t>(dims[d]) >
            std::numeric_limits<size_t>::max() / count)
            throw std::runtime_error("Bad shape: " + name);
        count *= static_cast<size_t>(dims[d]);
        if (d == 0 || dims[d] != 1) result.shape.push_back(dims[d]);
    }
    if (count > static_cast<size_t>(std::numeric_limits<int64_t>::max()))
        throw std::runtime_error("Tensor too large: " + name);
    const size_t bytes = gguf_get_tensor_size(ctx_, id);
    result.bytes.resize(bytes);
    std::ifstream file(path_, std::ios::binary);
    file.seekg(gguf_get_data_offset(ctx_) + gguf_get_tensor_offset(ctx_, id));
    file.read(reinterpret_cast<char*>(result.bytes.data()), bytes);
    if (static_cast<size_t>(file.gcount()) != bytes)
        throw std::runtime_error("Short tensor read: " + name);
    return result;
}
GgufTensor GgufLoader::read_f32(const std::string& name) const {
    auto raw = read_raw(name);
    const auto id = gguf_find_tensor(ctx_, name.c_str());
    const auto type = gguf_get_tensor_type(ctx_, id);
    const auto traits = ggml_get_type_traits(type);
    size_t count = 1;
    for (int64_t dim : raw.shape) count *= static_cast<size_t>(dim);
    GgufTensor result{raw.name, raw.shape, raw.type, {}};
    result.values.resize(count);
    if (type == GGML_TYPE_F32) {
        if (raw.bytes.size() != count * sizeof(float)) throw std::runtime_error("Bad F32 size");
        std::memcpy(result.values.data(), raw.bytes.data(), raw.bytes.size());
    } else {
        if (!traits->to_float || count % ggml_blck_size(type) != 0)
            throw std::runtime_error("Cannot decode tensor: " + name);
        traits->to_float(raw.bytes.data(), result.values.data(), count);
    }
    return result;
}
}

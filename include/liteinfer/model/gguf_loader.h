#pragma once
#include <cstdint>
#include <string>
#include <vector>
struct gguf_context;
namespace liteinfer {
struct GgufTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::string type;
    std::vector<float> values;
};
struct GgufRawTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::string type;
    std::vector<uint8_t> bytes;
};
class GgufLoader {
public:
    explicit GgufLoader(const std::string& path);
    ~GgufLoader();
    GgufLoader(const GgufLoader&) = delete;
    GgufLoader& operator=(const GgufLoader&) = delete;
    int64_t tensor_count() const;
//     **第二个，在括号后面：`const`**
// 修饰这个**成员函数本身**：

// ```
// uint32_t u32(...) const;
// ```

// 含义：

// - 这是一个 **const 成员函数**；
// - 在这个函数里面，**不能修改类的普通成员变量**；
// - 它可以被 `const` 类型的对象调用。
    uint32_t u32(const std::string& key) const;
    float f32(const std::string& key) const;
    std::string str(const std::string& key) const;
    GgufTensor read_f32(const std::string& name) const;
    GgufRawTensor read_raw(const std::string& name) const;
private:
    std::string path_;
    gguf_context* ctx_ = nullptr;
};
}

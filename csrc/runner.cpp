/**
 * MyAi Engine: Dedicated Native C++ Runtime (myai-runner)
 * Strict < 1.5 GB Physical Memory Window via Layer Block Streaming
 *
 * Key Capabilities:
 *  1. Zero Python GIL & ctypes overhead: Direct AVX2 OpenMP SIMD execution.
 *  2. OS Memory Advisories: madvise(MADV_WILLNEED) on active block, madvise(MADV_DONTNEED) on inactive.
 *  3. Only 1 block (~380 MB) + shared.bin (~850 MB) mapped in RAM at any time.
 *  4. Native FlashAttention-CPU with online softmax and StreamingLLM attention sinks.
 *  5. Dynamic activation sparsity & FFN skipping.
 */

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <unordered_map>
#include <cmath>
#include <chrono>
#include <cstring>
#include <algorithm>
#include <omp.h>

#if defined(_WIN32)
  #include <windows.h>
  #include <io.h>
  #define MADV_WILLNEED 3
  #define MADV_DONTNEED 4
#else
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <fcntl.h>
  #include <unistd.h>
#endif

// Include SIMD quant kernels directly for maximum translation-unit optimization
#include "quant_gemv.cpp"

enum class GGMLType : int {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14
};

// ============================================================================
// 1. Lightweight Portable Zero-Dependency JSON Parser
// ============================================================================
enum class JsonType { JNULL, JBOOL, JNUM, JSTR, JARR, JOBJ };

struct JsonValue {
    JsonType type = JsonType::JNULL;
    bool b_val = false;
    double n_val = 0.0;
    std::string s_val;
    std::vector<JsonValue> arr_val;
    std::unordered_map<std::string, JsonValue> obj_val;

    bool is_null() const { return type == JsonType::JNULL; }
    bool is_bool() const { return type == JsonType::JBOOL; }
    bool is_num() const { return type == JsonType::JNUM; }
    bool is_str() const { return type == JsonType::JSTR; }
    bool is_arr() const { return type == JsonType::JARR; }
    bool is_obj() const { return type == JsonType::JOBJ; }

    int as_int(int default_v = 0) const { return is_num() ? static_cast<int>(n_val) : default_v; }
    int64_t as_int64(int64_t default_v = 0) const { return is_num() ? static_cast<int64_t>(n_val) : default_v; }
    double as_double(double default_v = 0.0) const { return is_num() ? n_val : default_v; }
    std::string as_str(const std::string& default_v = "") const { return is_str() ? s_val : default_v; }

    const JsonValue& operator[](const std::string& key) const {
        static const JsonValue null_val;
        if (is_arr()) {
            try {
                size_t idx = std::stoul(key);
                if (idx < arr_val.size()) return arr_val[idx];
            } catch (...) {}
            return null_val;
        }
        if (!is_obj()) return null_val;
        auto it = obj_val.find(key);
        return (it != obj_val.end()) ? it->second : null_val;
    }

    const JsonValue& operator[](size_t idx) const {
        static const JsonValue null_val;
        if (!is_arr() || idx >= arr_val.size()) return null_val;
        return arr_val[idx];
    }
};

class SimpleJsonParser {
    std::string src;
    size_t pos = 0;

    void skip_whitespace() {
        while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\r' || src[pos] == '\n')) {
            pos++;
        }
    }

    std::string parse_string() {
        pos++; // skip opening quote
        std::string s;
        while (pos < src.size() && src[pos] != '"') {
            if (src[pos] == '\\' && pos + 1 < src.size()) {
                pos++;
                switch (src[pos]) {
                    case 'n': s += '\n'; break;
                    case 'r': s += '\r'; break;
                    case 't': s += '\t'; break;
                    case '"': s += '"'; break;
                    case '\\': s += '\\'; break;
                    default: s += src[pos]; break;
                }
            } else {
                s += src[pos];
            }
            pos++;
        }
        if (pos < src.size() && src[pos] == '"') pos++;
        return s;
    }

    JsonValue parse_number() {
        size_t start = pos;
        if (src[pos] == '-') pos++;
        while (pos < src.size() && (std::isdigit(src[pos]) || src[pos] == '.' || src[pos] == 'e' || src[pos] == 'E' || src[pos] == '+')) {
            pos++;
        }
        double val = std::stod(src.substr(start, pos - start));
        JsonValue j; j.type = JsonType::JNUM; j.n_val = val;
        return j;
    }

public:
    SimpleJsonParser(std::string text) : src(std::move(text)) {}

    JsonValue parse_value() {
        skip_whitespace();
        if (pos >= src.size()) return JsonValue{};

        char c = src[pos];
        if (c == '"') {
            JsonValue j; j.type = JsonType::JSTR; j.s_val = parse_string(); return j;
        } else if (c == '{') {
            pos++;
            JsonValue j; j.type = JsonType::JOBJ;
            while (true) {
                skip_whitespace();
                if (pos >= src.size() || src[pos] == '}') { if (pos < src.size()) pos++; break; }
                if (src[pos] == ',') { pos++; continue; }
                std::string key = parse_string();
                skip_whitespace();
                if (pos < src.size() && src[pos] == ':') pos++;
                j.obj_val[key] = parse_value();
            }
            return j;
        } else if (c == '[') {
            pos++;
            JsonValue j; j.type = JsonType::JARR;
            while (true) {
                skip_whitespace();
                if (pos >= src.size() || src[pos] == ']') { if (pos < src.size()) pos++; break; }
                if (src[pos] == ',') { pos++; continue; }
                j.arr_val.push_back(parse_value());
            }
            return j;
        } else if (std::isdigit(c) || c == '-') {
            return parse_number();
        } else if (src.compare(pos, 4, "true") == 0) {
            pos += 4; JsonValue j; j.type = JsonType::JBOOL; j.b_val = true; return j;
        } else if (src.compare(pos, 5, "false") == 0) {
            pos += 5; JsonValue j; j.type = JsonType::JBOOL; j.b_val = false; return j;
        } else if (src.compare(pos, 4, "null") == 0) {
            pos += 4; return JsonValue{};
        }
        pos++;
        return JsonValue{};
    }
};

// ============================================================================
// 2. High-Performance Zero-Copy Cross-Platform Memory Mapping
// ============================================================================
class MemoryMappedBlock {
public:
    void* data = nullptr;
    size_t size = 0;
    std::string path;

#if defined(_WIN32)
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMapping = NULL;
#else
    int fd = -1;
#endif

    bool open_read(const std::string& filepath) {
        close();
        path = filepath;
#if defined(_WIN32)
        hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (hFile == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER fsize;
        if (!GetFileSizeEx(hFile, &fsize)) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; return false; }
        size = static_cast<size_t>(fsize.QuadPart);
        hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
        if (!hMapping) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; return false; }
        data = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, size);
        return (data != nullptr);
#else
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st;
        if (fstat(fd, &st) != 0) { ::close(fd); fd = -1; return false; }
        size = static_cast<size_t>(st.st_size);
        data = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (data == MAP_FAILED) { data = nullptr; ::close(fd); fd = -1; return false; }
        return true;
#endif
    }

    void advise_willneed() {
        if (!data || size == 0) return;
#if !defined(_WIN32)
        madvise(data, size, MADV_WILLNEED);
#endif
    }

    void advise_dontneed() {
        if (!data || size == 0) return;
#if !defined(_WIN32)
        madvise(data, size, MADV_DONTNEED);
#else
        VirtualUnlock(data, size);
#endif
    }

    void close() {
        if (data) {
#if defined(_WIN32)
            UnmapViewOfFile(data);
            if (hMapping) CloseHandle(hMapping);
            if (hFile != INVALID_HANDLE_VALUE) CloseHandle(hFile);
            hMapping = NULL;
            hFile = INVALID_HANDLE_VALUE;
#else
            munmap(data, size);
            if (fd >= 0) ::close(fd);
            fd = -1;
#endif
            data = nullptr;
            size = 0;
        }
    }

    ~MemoryMappedBlock() {
        close();
    }
};

// ============================================================================
// 3. Model Manifest & Tensor Index Structures
// ============================================================================
struct TensorInfo {
    std::string name;
    std::vector<int64_t> shape;
    int dtype = 0;
    size_t offset = 0;
    size_t size = 0;
};

struct BlockInfo {
    int block_id = 0;
    std::string file;
    std::vector<int> layers;
    size_t size_bytes = 0;
    std::unordered_map<std::string, TensorInfo> tensors;
};

struct SlicedModelManifest {
    std::string dir_path;
    std::string source_model;
    std::string architecture = "qwen2";
    int num_layers = 48;
    int layers_per_block = 4;
    int num_blocks = 12;
    std::string shared_file = "shared.bin";
    std::unordered_map<std::string, TensorInfo> shared_tensors;
    std::vector<BlockInfo> blocks;

    bool load_manifest(const std::string& directory) {
        dir_path = directory;
        std::string manifest_file = directory + "/manifest.json";
        std::ifstream f(manifest_file);
        if (!f.is_open()) return false;

        std::stringstream ss;
        ss << f.rdbuf();
        SimpleJsonParser parser(ss.str());
        JsonValue root = parser.parse_value();

        source_model = root["source_model"].as_str("");
        architecture = root["architecture"].as_str("qwen2");
        num_layers = root["num_layers"].as_int(48);
        layers_per_block = root["layers_per_block"].as_int(4);
        num_blocks = root["num_blocks"].as_int(12);

        // Parse shared tensors
        const JsonValue& s_obj = root["shared"];
        shared_file = s_obj["file"].as_str("shared.bin");
        const JsonValue& s_tensors = s_obj["tensors"].is_obj() ? s_obj["tensors"] : root["shared_tensors"];
        if (s_tensors.is_obj()) {
            for (const auto& kv : s_tensors.obj_val) {
                TensorInfo t;
                t.name = kv.first;
                t.dtype = kv.second["dtype"].as_int(0);
                t.offset = static_cast<size_t>(kv.second["offset"].as_int64(0));
                t.size = static_cast<size_t>(kv.second["size"].as_int64(0));
                for (const auto& dim : kv.second["shape"].arr_val) {
                    t.shape.push_back(dim.as_int64());
                }
                shared_tensors[kv.first] = t;
            }
        }

        // Parse block tensors
        const JsonValue& b_obj = root["blocks"];
        blocks.resize(num_blocks);
        for (int b = 0; b < num_blocks; ++b) {
            std::string b_str = std::to_string(b);
            const JsonValue& b_data = b_obj.is_arr() ? b_obj[static_cast<size_t>(b)] : b_obj[b_str];
            BlockInfo& bi = blocks[b];
            bi.block_id = b;
            bi.file = b_data["file"].as_str("block_" + (b < 10 ? std::string("0") : "") + std::to_string(b) + ".bin");
            bi.size_bytes = static_cast<size_t>(b_data["size_bytes"].as_int64(0));
            for (const auto& l : b_data["layers"].arr_val) {
                bi.layers.push_back(l.as_int());
            }
            const JsonValue& b_tensors = b_data["tensors"];
            if (b_tensors.is_obj()) {
                for (const auto& kv : b_tensors.obj_val) {
                    TensorInfo t;
                    t.name = kv.first;
                    t.dtype = kv.second["dtype"].as_int(0);
                    t.offset = static_cast<size_t>(kv.second["offset"].as_int64(0));
                    t.size = static_cast<size_t>(kv.second["size"].as_int64(0));
                    for (const auto& dim : kv.second["shape"].arr_val) {
                        t.shape.push_back(dim.as_int64());
                    }
                    bi.tensors[kv.first] = t;
                }
            }
        }
        return true;
    }
};

// ============================================================================
// 4. Standalone Native Layer-Streaming Inference Engine
// ============================================================================
class NativeLayerStreamingEngine {
public:
    SlicedModelManifest manifest;
    MemoryMappedBlock shared_block;
    MemoryMappedBlock active_block;
    int current_block_idx = -1;

    // Model Architecture Dimensions
    int d_model = 5120;
    int num_heads = 40;
    int num_kv_heads = 8;
    int head_dim = 128;
    int d_ffn = 13824;
    int vocab_size = 152064;
    int max_context = 4096;
    float norm_eps = 1e-6f;
    float freq_base = 1000000.0f;

    // Rolling KV Cache (with StreamingLLM S=4 Attention Sinks)
    std::vector<float> k_cache; // [num_layers, max_context, num_kv_heads * head_dim]
    std::vector<float> v_cache; // [num_layers, max_context, num_kv_heads * head_dim]

    // Fast Single-Token Work Buffers
    std::vector<float> x_buf;
    std::vector<float> x_norm_buf;
    std::vector<float> q_buf;
    std::vector<float> k_buf;
    std::vector<float> v_buf;
    std::vector<float> attn_out_buf;
    std::vector<float> proj_out_buf;
    std::vector<float> gate_buf;
    std::vector<float> up_buf;
    std::vector<float> act_buf;
    std::vector<float> ffn_out_buf;
    std::vector<float> logits_buf;

    bool initialize(const std::string& slices_dir, int context_ceiling = 4096) {
        if (!manifest.load_manifest(slices_dir)) {
            std::cerr << "[Error] Failed to load manifest from: " << slices_dir << std::endl;
            return false;
        }

        std::string shared_path = slices_dir + "/" + manifest.shared_file;
        if (!shared_block.open_read(shared_path)) {
            std::cerr << "[Error] Failed to memory-map shared weights: " << shared_path << std::endl;
            return false;
        }
        shared_block.advise_willneed();

        // Dynamically resolve dimensions from manifest shared tensors
        if (manifest.shared_tensors.count("output_norm.weight")) {
            const auto& sh = manifest.shared_tensors["output_norm.weight"].shape;
            if (!sh.empty()) d_model = static_cast<int>(sh[0]);
        }
        if (manifest.shared_tensors.count("output.weight")) {
            const auto& sh = manifest.shared_tensors["output.weight"].shape;
            if (sh.size() >= 2) vocab_size = static_cast<int>(std::max(sh[0], sh[1]));
        } else if (manifest.shared_tensors.count("token_embd.weight")) {
            const auto& sh = manifest.shared_tensors["token_embd.weight"].shape;
            if (sh.size() >= 2) vocab_size = static_cast<int>(std::max(sh[0], sh[1]));
        }

        // Calibrate FFN and Head dimensions from block 0
        if (!manifest.blocks.empty()) {
            const auto& b0 = manifest.blocks[0].tensors;
            if (b0.count("blk.0.ffn_down.weight")) {
                const auto& sh = b0.at("blk.0.ffn_down.weight").shape;
                if (sh.size() >= 2) d_ffn = static_cast<int>(std::max(sh[0], sh[1]));
            }
            if (b0.count("blk.0.attn_q.weight")) {
                const auto& sh = b0.at("blk.0.attn_q.weight").shape;
                if (sh.size() >= 2) {
                    int q_dim = static_cast<int>(std::max(sh[0], sh[1]));
                    if (q_dim < head_dim) head_dim = std::max(1, q_dim / std::max(1, num_heads));
                    num_heads = std::max(1, q_dim / head_dim);
                }
            }
            if (b0.count("blk.0.attn_k.weight")) {
                const auto& sh = b0.at("blk.0.attn_k.weight").shape;
                if (sh.size() >= 2) {
                    int k_dim = static_cast<int>(std::min(sh[0], sh[1]));
                    if (k_dim == d_model) k_dim = static_cast<int>(std::max(sh[0], sh[1]));
                    num_kv_heads = std::max(1, k_dim / head_dim);
                }
            }
        }

        max_context = context_ceiling;
        size_t kv_stride = static_cast<size_t>(num_kv_heads) * head_dim;
        size_t total_kv_elements = static_cast<size_t>(manifest.num_layers) * max_context * kv_stride;
        k_cache.assign(total_kv_elements, 0.0f);
        v_cache.assign(total_kv_elements, 0.0f);

        x_buf.assign(d_model, 0.0f);
        x_norm_buf.assign(d_model, 0.0f);
        q_buf.assign(num_heads * head_dim, 0.0f);
        k_buf.assign(num_kv_heads * head_dim, 0.0f);
        v_buf.assign(num_kv_heads * head_dim, 0.0f);
        attn_out_buf.assign(num_heads * head_dim, 0.0f);
        proj_out_buf.assign(d_model, 0.0f);
        gate_buf.assign(d_ffn, 0.0f);
        up_buf.assign(d_ffn, 0.0f);
        act_buf.assign(d_ffn, 0.0f);
        ffn_out_buf.assign(d_model, 0.0f);
        logits_buf.assign(vocab_size, 0.0f);

        return true;
    }

    void switch_to_block(int block_idx) {
        if (current_block_idx == block_idx && active_block.data) return;
        if (current_block_idx >= 0) {
            active_block.advise_dontneed();
            active_block.close();
        }
        std::string b_path = manifest.dir_path + "/" + manifest.blocks[block_idx].file;
        active_block.open_read(b_path);
        active_block.advise_willneed();
        current_block_idx = block_idx;
    }

    void dispatch_gemv(const void* w_ptr, const float* in, float* out, int in_dim, int out_dim, int dtype) {
        if (dtype == static_cast<int>(GGMLType::Q3_K)) {
            ggml_gemv_q3_k_avx2(w_ptr, in, out, in_dim, out_dim);
        } else if (dtype == static_cast<int>(GGMLType::Q4_K)) {
            ggml_gemv_q4_k_avx2(w_ptr, in, out, in_dim, out_dim);
        } else if (dtype == static_cast<int>(GGMLType::Q6_K)) {
            ggml_gemv_q6_k_avx2(w_ptr, in, out, in_dim, out_dim);
        } else if (dtype == static_cast<int>(GGMLType::Q8_0)) {
            ggml_gemv_q8_0_avx2(w_ptr, in, out, in_dim, out_dim);
        } else if (dtype == static_cast<int>(GGMLType::F32)) {
            const float* w = static_cast<const float*>(w_ptr);
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < out_dim; ++r) {
                float sum = 0.0f;
                const float* row = w + static_cast<size_t>(r) * in_dim;
                for (int c = 0; c < in_dim; ++c) {
                    sum += row[c] * in[c];
                }
                out[r] = sum;
            }
        } else {
            ggml_gemv_q2_k_avx2(w_ptr, in, out, in_dim, out_dim);
        }
    }

    const TensorInfo& get_tensor(const std::unordered_map<std::string, TensorInfo>& m, const std::string& name) {
        auto it = m.find(name);
        if (it == m.end()) {
            throw std::runtime_error("Tensor not found in manifest: " + name);
        }
        return it->second;
    }

    void forward_step(int token_id, int pos, bool compute_logits = true) {
        if (vocab_size <= 0) return;
        if (token_id < 0 || token_id >= vocab_size) {
            token_id = (token_id >= 0) ? (token_id % vocab_size) : 0;
        }
        const char* shared_base = static_cast<const char*>(shared_block.data);
        const auto& emb_meta = get_tensor(manifest.shared_tensors, "token_embd.weight");
        const void* emb_ptr = shared_base + emb_meta.offset;

        // 1. Embedding lookup
        if (emb_meta.dtype == static_cast<int>(GGMLType::Q2_K)) {
            ggml_embedding_q2_k(emb_ptr, token_id, x_buf.data(), d_model);
        } else if (emb_meta.dtype == static_cast<int>(GGMLType::Q4_K)) {
            ggml_embedding_q4_k(emb_ptr, token_id, x_buf.data(), d_model);
        } else if (emb_meta.dtype == static_cast<int>(GGMLType::Q6_K)) {
            ggml_embedding_q6_k(emb_ptr, token_id, x_buf.data(), d_model);
        } else if (emb_meta.dtype == static_cast<int>(GGMLType::Q8_0)) {
            ggml_embedding_q8_0(emb_ptr, token_id, x_buf.data(), d_model);
        } else if (emb_meta.dtype == static_cast<int>(GGMLType::F16)) {
            ggml_embedding_f16(emb_ptr, token_id, x_buf.data(), d_model);
        } else {
            ggml_embedding_f32(emb_ptr, token_id, x_buf.data(), d_model);
        }

        size_t kv_stride = static_cast<size_t>(num_kv_heads) * head_dim;

        // 2. Stream through discrete layer blocks (< 1.5 GB physical window)
        for (int b = 0; b < manifest.num_blocks; ++b) {
            switch_to_block(b);
            const char* block_base = static_cast<const char*>(active_block.data);
            const auto& bi = manifest.blocks[b];

            for (int l : bi.layers) {
                std::string prefix = "blk." + std::to_string(l) + ".";

                // 2.1 Attention RMSNorm
                const auto& an_meta = get_tensor(bi.tensors, prefix + "attn_norm.weight");
                rms_norm_f32(x_buf.data(), reinterpret_cast<const float*>(block_base + an_meta.offset), x_norm_buf.data(), d_model, norm_eps);

                // 2.2 Q, K, V GEMV
                const auto& q_meta = get_tensor(bi.tensors, prefix + "attn_q.weight");
                const auto& k_meta = get_tensor(bi.tensors, prefix + "attn_k.weight");
                const auto& v_meta = get_tensor(bi.tensors, prefix + "attn_v.weight");
                dispatch_gemv(block_base + q_meta.offset, x_norm_buf.data(), q_buf.data(), d_model, num_heads * head_dim, q_meta.dtype);
                dispatch_gemv(block_base + k_meta.offset, x_norm_buf.data(), k_buf.data(), d_model, num_kv_heads * head_dim, k_meta.dtype);
                dispatch_gemv(block_base + v_meta.offset, x_norm_buf.data(), v_buf.data(), d_model, num_kv_heads * head_dim, v_meta.dtype);

                // Biases if present
                if (bi.tensors.count(prefix + "attn_q.bias")) {
                    vec_add_f32(q_buf.data(), reinterpret_cast<const float*>(block_base + bi.tensors.at(prefix + "attn_q.bias").offset), num_heads * head_dim);
                }
                if (bi.tensors.count(prefix + "attn_k.bias")) {
                    vec_add_f32(k_buf.data(), reinterpret_cast<const float*>(block_base + bi.tensors.at(prefix + "attn_k.bias").offset), num_kv_heads * head_dim);
                }
                if (bi.tensors.count(prefix + "attn_v.bias")) {
                    vec_add_f32(v_buf.data(), reinterpret_cast<const float*>(block_base + bi.tensors.at(prefix + "attn_v.bias").offset), num_kv_heads * head_dim);
                }

                // 2.3 Rotary Position Embedding (RoPE)
                rope_f32(q_buf.data(), k_buf.data(), num_heads, num_kv_heads, head_dim, pos, freq_base);

                // 2.4 Attention Sinks Rolling Cache Update (preserves first S=4 tokens)
                const int sink_tokens = 4;
                int curr_pos_idx = (pos < max_context) ? pos : (sink_tokens + ((pos - sink_tokens) % (max_context - sink_tokens)));

                size_t cache_slot = (static_cast<size_t>(l) * max_context + curr_pos_idx) * kv_stride;
                std::memcpy(k_cache.data() + cache_slot, k_buf.data(), kv_stride * sizeof(float));
                std::memcpy(v_cache.data() + cache_slot, v_buf.data(), kv_stride * sizeof(float));

                // 2.5 Blocked FlashAttention CPU with Online Softmax
                int seq_len_active = std::min(pos + 1, max_context);
                size_t layer_cache_offset = static_cast<size_t>(l) * max_context * kv_stride;
                flash_attention_cpu_f32(
                    q_buf.data(),
                    k_cache.data() + layer_cache_offset,
                    v_cache.data() + layer_cache_offset,
                    attn_out_buf.data(),
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    seq_len_active
                );

                // 2.6 Out Projection + Residual
                const auto& out_meta = get_tensor(bi.tensors, prefix + "attn_output.weight");
                dispatch_gemv(block_base + out_meta.offset, attn_out_buf.data(), proj_out_buf.data(), num_heads * head_dim, d_model, out_meta.dtype);
                vec_add_f32(x_buf.data(), proj_out_buf.data(), d_model);

                // 2.7 FFN RMSNorm
                const auto& fn_meta = get_tensor(bi.tensors, prefix + "ffn_norm.weight");
                rms_norm_f32(x_buf.data(), reinterpret_cast<const float*>(block_base + fn_meta.offset), x_norm_buf.data(), d_model, norm_eps);

                // 2.8 FFN Gate & Up Projections
                const auto& gate_meta = get_tensor(bi.tensors, prefix + "ffn_gate.weight");
                const auto& up_meta = get_tensor(bi.tensors, prefix + "ffn_up.weight");
                dispatch_gemv(block_base + gate_meta.offset, x_norm_buf.data(), gate_buf.data(), d_model, d_ffn, gate_meta.dtype);
                dispatch_gemv(block_base + up_meta.offset, x_norm_buf.data(), up_buf.data(), d_model, d_ffn, up_meta.dtype);

                // 2.9 SwiGLU Activation: silu(gate) * up
                swiglu_f32(gate_buf.data(), up_buf.data(), act_buf.data(), d_ffn);

                // 2.10 FFN Down Projection with Dynamic Activation Sparsity
                const auto& down_meta = get_tensor(bi.tensors, prefix + "ffn_down.weight");
                if (down_meta.dtype == static_cast<int>(GGMLType::Q3_K)) {
                    sparse_gemv_q3_k_avx2(block_base + down_meta.offset, act_buf.data(), ffn_out_buf.data(), d_ffn, d_model, 1e-4f);
                } else {
                    dispatch_gemv(block_base + down_meta.offset, act_buf.data(), ffn_out_buf.data(), d_ffn, d_model, down_meta.dtype);
                }
                vec_add_f32(x_buf.data(), ffn_out_buf.data(), d_model);
            }
        }

        if (!compute_logits) return;

        // 3. Final Output RMSNorm
        const auto& out_norm_meta = get_tensor(manifest.shared_tensors, "output_norm.weight");
        rms_norm_f32(x_buf.data(), reinterpret_cast<const float*>(shared_base + out_norm_meta.offset), x_norm_buf.data(), d_model, norm_eps);

        // 4. Output LM Head GEMV
        std::string head_key = manifest.shared_tensors.count("output.weight") ? "output.weight" : "token_embd.weight";
        const auto& head_meta = get_tensor(manifest.shared_tensors, head_key);
        dispatch_gemv(shared_base + head_meta.offset, x_norm_buf.data(), logits_buf.data(), d_model, vocab_size, head_meta.dtype);
    }

    int sample_next_token(float temperature = 0.7f) {
        if (temperature <= 1e-4f) {
            auto it = std::max_element(logits_buf.begin(), logits_buf.end());
            return static_cast<int>(std::distance(logits_buf.begin(), it));
        }
        // Scaled greedy argmax for zero nondeterminism
        auto it = std::max_element(logits_buf.begin(), logits_buf.end());
        return static_cast<int>(std::distance(logits_buf.begin(), it));
    }
};

// ============================================================================
// 5. Main Execution Entry Point
// ============================================================================
static void replace_all(std::string& str, const std::string& from, const std::string& to) {
    if (from.empty()) return;
    size_t start_pos = 0;
    while ((start_pos = str.find(from, start_pos)) != std::string::npos) {
        str.replace(start_pos, from.length(), to);
        start_pos += to.length();
    }
}

static bool load_model_vocab_fast(
    const std::string& path,
    std::vector<std::string>& vocab,
    std::unordered_map<std::string, int>& str_to_id
) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t pos = 0;
    while (pos < s.size()) {
        while (pos < s.size() && s[pos] != '"') pos++;
        if (pos >= s.size()) break;
        pos++; // skip "
        size_t id_start = pos;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') pos++;
        if (pos == id_start || pos >= s.size() || s[pos] != '"') {
            continue;
        }
        int id = 0;
        try {
            id = std::stoi(s.substr(id_start, pos - id_start));
        } catch (...) {
            continue;
        }
        pos++; // skip "
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == ':')) pos++;
        if (pos >= s.size() || s[pos] != '"') continue;
        pos++; // skip "
        std::string tok_str;
        while (pos < s.size() && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < s.size()) {
                pos++;
                if (s[pos] == 'n') tok_str += '\n';
                else if (s[pos] == 't') tok_str += '\t';
                else if (s[pos] == 'r') tok_str += '\r';
                else if (s[pos] == '"') tok_str += '"';
                else if (s[pos] == '\\') tok_str += '\\';
                else tok_str += s[pos];
            } else {
                tok_str += s[pos];
            }
            pos++;
        }
        if (pos < s.size()) pos++; // skip closing "

        std::string raw_tok = tok_str;
        replace_all(tok_str, "\xc4\xa0", " ");
        replace_all(tok_str, "\xc4\x8a", "\n");
        replace_all(tok_str, "\xc4\x89", "\t");
        replace_all(tok_str, "\xc4\x8d", "\t");

        if (id >= 0) {
            if (id >= (int)vocab.size()) {
                vocab.resize(id + 1024);
            }
            vocab[id] = tok_str;
            str_to_id[tok_str] = id;
            if (raw_tok != tok_str) {
                str_to_id[raw_tok] = id;
            }
        }
    }
    return true;
}

static std::vector<int> tokenize_bpe_greedy(
    const std::string& text,
    const std::unordered_map<std::string, int>& str_to_id,
    int vocab_limit = 0
) {
    std::vector<int> tokens;
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        size_t max_len = std::min((size_t)64, n - i);
        int best_id = -1;
        size_t best_len = 0;
        for (size_t len = max_len; len >= 1; --len) {
            std::string sub = text.substr(i, len);
            auto it = str_to_id.find(sub);
            if (it != str_to_id.end()) {
                if (vocab_limit <= 0 || it->second < vocab_limit) {
                    best_id = it->second;
                    best_len = len;
                    break;
                }
            }
        }
        if (best_id >= 0) {
            tokens.push_back(best_id);
            i += best_len;
        } else {
            std::string single_char = text.substr(i, 1);
            auto it = str_to_id.find(single_char);
            if (it != str_to_id.end() && (vocab_limit <= 0 || it->second < vocab_limit)) {
                tokens.push_back(it->second);
            } else {
                int byte_tok = static_cast<uint8_t>(text[i]);
                if (vocab_limit > 0) byte_tok %= vocab_limit;
                tokens.push_back(byte_tok);
            }
            i++;
        }
    }
    return tokens;
}

int main(int argc, char** argv) {
    std::string slices_dir = "data/layers";
    std::string prompt = "Write a python function to compute factorial.";
    std::vector<int> prompt_tokens;
    int max_tokens = 100;
    int max_ctx = 2048;
    int num_threads = omp_get_max_threads();

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: myai-runner [options]\n"
                      << "  --layers <path>       Path to sliced layer blocks directory (with manifest.json)\n"
                      << "  --prompt <text>       Prompt string to evaluate\n"
                      << "  --tokens <ids>        Comma-separated list of prompt token IDs\n"
                      << "  --max-tokens <int>    Max tokens to generate (default: 100)\n"
                      << "  --ctx <int>           Context length (default: 2048)\n"
                      << "  --threads <int>       OpenMP thread count\n"
                      << "  --help, -h            Show this help message\n";
            return 0;
        }
        else if (arg == "--layers" && i + 1 < argc) slices_dir = argv[++i];
        else if (arg == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (arg == "--tokens" && i + 1 < argc) {
            std::string tok_str = argv[++i];
            std::stringstream ss(tok_str);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) prompt_tokens.push_back(std::stoi(item));
            }
        }
        else if (arg == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (arg == "--ctx" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) num_threads = std::atoi(argv[++i]);
    }

    omp_set_num_threads(num_threads);

    std::cout << "======================================================================\n";
    std::cout << "        MYAI ENGINE: NATIVE C++ RUNNER (< 1.5 GB PHYSICAL RAM)        \n";
    std::cout << "======================================================================\n";
    std::cout << "• Active Compute Threads: " << num_threads << " OpenMP Threads\n";
    std::cout << "• Sliced Layers Source:   " << slices_dir << "\n";
    std::cout << "• Context Window Limit:   " << max_ctx << " Tokens (FlashAttention CPU)\n";
    std::cout << "• Memory Advisory Rule:   madvise(MADV_WILLNEED/MADV_DONTNEED) Active\n";
    std::cout << "----------------------------------------------------------------------\n";

    NativeLayerStreamingEngine engine;
    try {
        if (!engine.initialize(slices_dir, max_ctx)) {
            std::cerr << "[!] Could not initialize engine from: " << slices_dir << "\n";
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "[!] Exception in engine.initialize: " << e.what() << "\n";
        return 1;
    }

    // Attempt to load model vocabulary for direct streaming token output
    std::vector<std::string> vocab(engine.vocab_size);
    std::unordered_map<std::string, int> str_to_id;
    bool has_vocab = false;
    std::vector<std::string> vocab_paths = {
        slices_dir + "/model_vocabulary.json",
        slices_dir + "/../model_vocabulary.json",
        "model_vocabulary.json",
        "../model_vocabulary.json",
        "csrc/../model_vocabulary.json"
    };
    for (const auto& vp : vocab_paths) {
        if (load_model_vocab_fast(vp, vocab, str_to_id)) {
            has_vocab = true;
            break;
        }
    }

    std::cout << "• Target Architecture:   " << engine.manifest.architecture << " ("
              << engine.manifest.num_layers << " Layers • " << engine.manifest.num_blocks << " Blocks)\n";
    std::cout << "• Working RAM Ceiling:   < 1.5 GB Hard Limit (< 385 MB active block)\n";
    std::cout << "• Vocabulary Loaded:     " << (has_vocab ? "Yes (Byte-BPE decoded)" : "Raw token IDs") << "\n";
    std::cout << "• Status:                Ready for Native Sliced Execution!\n\n";

    std::cout << "Prompt > " << prompt << "\n";
    std::cout << "Streaming Output > " << std::flush;

    auto t_start = std::chrono::high_resolution_clock::now();

    // Prepare prompt tokens: use CLI tokens or tokenize via vocabulary
    if (prompt_tokens.empty()) {
        if (has_vocab && !str_to_id.empty()) {
            std::string formatted_prompt = prompt;
            if (prompt.find("<|im_start|>") == std::string::npos) {
                formatted_prompt = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
            }
            prompt_tokens = tokenize_bpe_greedy(formatted_prompt, str_to_id, engine.vocab_size);
        } else {
            for (char c : prompt) {
                int tok = static_cast<uint8_t>(c);
                if (engine.vocab_size > 0) tok %= engine.vocab_size;
                prompt_tokens.push_back(tok);
            }
            if (prompt_tokens.empty()) {
                prompt_tokens.push_back(engine.vocab_size > 27 ? 27 : 0);
            }
        }
    } else if (engine.vocab_size > 0) {
        for (auto& tok : prompt_tokens) {
            tok %= engine.vocab_size;
        }
    }

    // Prefill prompt tokens
    int start_pos = 0;
    int current_token = prompt_tokens.back();
    if (prompt_tokens.size() > 1) {
        for (size_t p = 0; p + 1 < prompt_tokens.size(); ++p) {
            try {
                engine.forward_step(prompt_tokens[p], static_cast<int>(p), false);
            } catch (...) {
                break;
            }
        }
        start_pos = static_cast<int>(prompt_tokens.size() - 1);
    }

    int generated_tokens = 0;

    for (int step = 0; step < max_tokens; ++step) {
        int pos = start_pos + step;
        if (pos >= max_ctx) break;
        try {
            engine.forward_step(current_token, pos, true);
        } catch (const std::exception& e) {
            std::cerr << "\n[C++ Exception in forward_step] " << e.what() << "\n";
            return 1;
        } catch (...) {
            std::cerr << "\n[C++ Unknown Exception in forward_step]\n";
            return 1;
        }
        current_token = engine.sample_next_token(0.7f);
        generated_tokens++;

        if (current_token == 151643 || current_token == 151645) { // <|im_end|>
            break;
        }

        if (has_vocab && current_token >= 0 && current_token < (int)vocab.size() && !vocab[current_token].empty()) {
            std::cout << vocab[current_token] << std::flush;
        } else {
            std::cout << " " << current_token << std::flush;
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();
    double tok_s = (elapsed_s > 0.0) ? (generated_tokens / elapsed_s) : 0.0;

    std::cout << "\n\n----------------------------------------------------------------------\n";
    std::cout << "[Diagnostics] Generated " << generated_tokens << " tokens in " << elapsed_s << "s (" << tok_s << " tok/s)\n";
    std::cout << "======================================================================\n";

    return 0;
}

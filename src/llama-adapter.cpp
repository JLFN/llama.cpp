#include "llama-adapter.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <map>
#include <algorithm>
#include <cmath>
#include <cassert>
#include <cerrno>
#include <cstring>
#include <sstream>
#include <stdexcept>

// vec

ggml_tensor * llama_adapter_cvec::tensor_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
        return nullptr;
    }

    return tensors[il];
}

ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir != nullptr) {
        cur = ggml_add(ctx, cur, layer_dir);
    }

    return cur;
}

bool llama_adapter_cvec::init(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(tensors.empty());
    GGML_ASSERT(ctxs.empty());
    GGML_ASSERT(bufs.empty());

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ hparams.n_layer()*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    // make tensors
    tensors.reserve(hparams.n_layer());
    tensors.push_back(nullptr); // there's never a tensor for layer 0
    for (size_t il = 1; il < hparams.n_layer(); il++) {
        ggml_backend_buffer_type_t buft = model.select_buft(il);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return false;
        }
        ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
        tensors.push_back(tensor);
    }

    // allocate tensors / buffers and zero
    bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::apply(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t il_start,
        int32_t il_end) {
    const auto & hparams = model.hparams;

    if (data == nullptr) {
        // disable the current control vector (but leave allocated for later)
        layer_start = -1;
        layer_end   = -1;
        return true;
    }

    if (n_embd != (int) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return false;
    }

    if (tensors.empty()) {
        if (!init(model)) {
            return false;
        }
    }

    layer_start = il_start;
    layer_end   = il_end;

    for (size_t il = 1; il < hparams.n_layer(); il++) {
        assert(tensors[il] != nullptr);

        const size_t off = n_embd * (il - 1); // buffer doesn't have data for layer 0, since it's never present
        if (off + n_embd <= len) {
            ggml_backend_tensor_set(tensors[il], data + off, 0, n_embd * ggml_element_size(tensors[il]));
        }
    }

    return true;
}

// lora

llama_adapter_lora_weight * llama_adapter_lora::get_weight(ggml_tensor * w) {
    const std::string name(w->name);

    const auto pos = ab_map.find(name);
    if (pos != ab_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

// qwen4exp merges some projections that read the same input into one weight row block;
// the base GGUF may carry either the merged tensor or its two parts.
struct lora_merged_pair {
    const char * merged;
    const char * parts[2];
};

static const lora_merged_pair k_lora_merged_pairs[] = {
    { "attn_qkv_gate.weight",      { "attn_qkv.weight",      "attn_gate.weight"      } },
    { "ssm_beta_alpha.weight",     { "ssm_beta.weight",      "ssm_alpha.weight"      } },
    { "hc_attn_down_inject.weight",{ "hc_attn_down.weight",  "hc_attn_inject.weight" } },
    { "hc_ffn_down_inject.weight", { "hc_ffn_down.weight",   "hc_ffn_inject.weight"  } },
};

static bool lora_parse_blk_name(const std::string & name, std::string & prefix, std::string & suffix) {
    if (name.compare(0, 4, "blk.") != 0) {
        return false;
    }
    size_t pos = 4;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
        pos++;
    }
    if (pos == 4 || pos >= name.size() || name[pos] != '.') {
        return false;
    }
    prefix = name.substr(0, pos + 1);
    suffix = name.substr(pos + 1);
    return true;
}

static void llama_adapter_lora_init_impl(llama_model & model, FILE * file, llama_adapter_lora & adapter) {
    ggml_context * ctx_init;
    gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx_init,
    };

    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, meta_gguf_params) };
    if (!ctx_gguf) {
        throw std::runtime_error("failed to load lora adapter from file");
    }

    ggml_context_ptr ctx { ctx_init };

    // must come after gguf_init_from_file_ptr, the llama_file constructor moves the file position
    llama_file gguf_file(file);

    // check metadata
    {
        const gguf_context * gguf_ctx = ctx_gguf.get();

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values.\n", __func__);

        // get metadata as string
        for (int i = 0; i < gguf_get_n_kv(gguf_ctx); i++) {
            gguf_type type = gguf_get_kv_type(gguf_ctx, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(gguf_ctx, i)), gguf_get_arr_n(gguf_ctx, i))
                : gguf_type_name(type);
            const char * name = gguf_get_key(gguf_ctx, i);
            const size_t MAX_VALUE_LEN = 40;
            const std::string value = gguf_kv_to_str(gguf_ctx, i, MAX_VALUE_LEN);

            if (type != GGUF_TYPE_ARRAY) {
                adapter.gguf_kv.emplace(name, value);
            }

            std::string print_value = value.size() > MAX_VALUE_LEN ? format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str()) : value;
            replace_all(print_value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), print_value.c_str());
        }

        auto get_kv_str = [&](const std::string & key) -> std::string {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? "" : std::string(gguf_get_val_str(gguf_ctx, id));
        };
        auto get_kv_f32 = [&](const std::string & key) -> float {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? 0.0f : gguf_get_val_f32(gguf_ctx, id);
        };
        auto get_kv_bool = [&](const std::string & key) -> bool {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            if (id < 0) {
                return false;
            }
            if (gguf_get_kv_type(gguf_ctx, id) != GGUF_TYPE_BOOL) {
                throw std::runtime_error("invalid gguf type for " + key);
            }
            return gguf_get_val_bool(gguf_ctx, id);
        };
        LLM_KV llm_kv = LLM_KV(LLM_ARCH_UNKNOWN);

        auto general_type = get_kv_str(llm_kv(LLM_KV_GENERAL_TYPE));
        if (general_type != "adapter") {
            throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
        }

        auto general_arch_str = get_kv_str(llm_kv(LLM_KV_GENERAL_ARCHITECTURE));
        auto general_arch = llm_arch_from_string(general_arch_str);
        if (general_arch != model.arch) {
            throw std::runtime_error("model arch and LoRA arch mismatch");
        }

        auto adapter_type = get_kv_str(llm_kv(LLM_KV_ADAPTER_TYPE));
        if (adapter_type != "lora") {
            throw std::runtime_error("expect adapter.type to be 'lora', but got: " + adapter_type);
        }

        adapter.alpha = get_kv_f32(llm_kv(LLM_KV_ADAPTER_LORA_ALPHA));
        adapter.use_rslora = get_kv_bool(llm_kv(LLM_KV_ADAPTER_LORA_USE_RSLORA));

        // parse alora invocation sequence vector
        const auto & key = llm_kv(LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS);
        const int kid = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (kid >= 0) {
            if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_ARRAY) {
                throw std::runtime_error("invalid gguf type for " + key);
            }
            const auto arr_type = gguf_get_arr_type(ctx_gguf.get(), kid);
            if (arr_type != GGUF_TYPE_UINT32) {
                throw std::runtime_error("invalid gguf element type for " + key);
            }
            const size_t seq_len = gguf_get_arr_n(ctx_gguf.get(), kid);
            const void * data = gguf_get_arr_data(ctx_gguf.get(), kid);
            adapter.alora_invocation_tokens.resize(seq_len);
            std::copy(
                (const llama_token *)data,
                (const llama_token *)data + seq_len,
                adapter.alora_invocation_tokens.begin());
        }
    }

    int n_tensors = gguf_get_n_tensors(ctx_gguf.get());

    // contexts for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // add a new context
            ggml_init_params params = {
                /*.mem_size   =*/ (n_tensors * 3 + 64) * ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * buft_ctx = ggml_init(params);
            if (!buft_ctx) {
                return nullptr;
            }
            ctx_map[buft] = buft_ctx;
            adapter.ctxs.emplace_back(buft_ctx);
            return buft_ctx;
        };
        return it->second;
    };

    // bundle lora_a and lora_b into pairs
    std::map<std::string, llama_adapter_lora_weight> ab_map;
    auto str_endswith = [](const std::string & str, const std::string & suffix) {
        return str.size() >= suffix.size() && str.compare(str.size()-suffix.size(), suffix.size(), suffix) == 0;
    };

    for (ggml_tensor * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
        std::string name(cur->name);
        if (str_endswith(name, ".lora_a")) {
            replace_all(name, ".lora_a", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(cur, nullptr);
            } else {
                ab_map[name].a = cur;
            }
        } else if (str_endswith(name, ".lora_b")) {
            replace_all(name, ".lora_b", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(nullptr, cur);
            } else {
                ab_map[name].b = cur;
            }
        } else if (str_endswith(name, "_norm.weight")) {
            // TODO: add support for norm vector
            // for now, we don't really care because most adapters still work fine without it
            continue;
        } else {
            throw std::runtime_error("LoRA tensor '" + name + "' has unexpected suffix");
        }
    }

    // get extra buffer types of the CPU
    // TODO: a more general solution for non-CPU extra buft should be implemented in the future
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12593#pullrequestreview-2718659948
    std::vector<ggml_backend_buffer_type_t> buft_extra;
    {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }
        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);

        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_extra.emplace_back(*extra_bufts);
                ++extra_bufts;
            }
        }
    }

    auto resolve_buft = [&](const ggml_tensor * model_tensor) -> ggml_backend_buffer_type_t {
        auto * buft = ggml_backend_buffer_get_type(model_tensor->buffer);

        // do not load loras to extra buffer types (i.e. bufts for repacking) -> use the CPU in that case
        for (auto & ex : buft_extra) {
            if (ex == buft) {
                LLAMA_LOG_WARN("%s: lora for '%s' cannot use buft '%s', fallback to CPU\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

                auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (!cpu_dev) {
                    throw std::runtime_error(format("%s: no CPU backend found", __func__));
                }
                buft = ggml_backend_dev_buffer_type(cpu_dev);

                break;
            }
        }

        LLAMA_LOG_DEBUG("%s: lora for '%s' -> '%s'\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));
        return buft;
    };

    auto read_tensor_raw = [&](ggml_tensor * t) -> std::vector<uint8_t> {
        const int idx = gguf_find_tensor(ctx_gguf.get(), t->name);
        if (idx < 0) {
            throw std::runtime_error(format("LoRA tensor '%s' not found in file", t->name));
        }
        const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), idx);
        const size_t size = ggml_nbytes(t);
        if (offs + size < offs || offs + size > gguf_file.size()) {
            throw std::runtime_error(format("LoRA tensor '%s' data is not within the file bounds, file is corrupted or incomplete", t->name));
        }
        std::vector<uint8_t> buf(size);
        gguf_file.seek(offs, SEEK_SET);
        gguf_file.read_raw(buf.data(), size);
        return buf;
    };

    auto tensor_to_f32 = [&](ggml_tensor * t, const std::vector<uint8_t> & raw) -> std::vector<float> {
        const int64_t n = ggml_nelements(t);
        std::vector<float> out((size_t) n);
        switch (t->type) {
            case GGML_TYPE_F32:
                std::memcpy(out.data(), raw.data(), raw.size());
                break;
            case GGML_TYPE_F16:
                ggml_fp16_to_fp32_row((const ggml_fp16_t *) raw.data(), out.data(), n);
                break;
            case GGML_TYPE_BF16:
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) raw.data(), out.data(), n);
                break;
            default:
                throw std::runtime_error(format("LoRA tensor '%s' type %s cannot be reshaped; convert the adapter with F32, F16 or BF16 tensors",
                            t->name, ggml_type_name(t->type)));
        }
        return out;
    };

    struct lora_custom_pair {
        int64_t in_dim  = 0;
        int64_t rank    = 0;
        int64_t out_dim = 0;
        std::vector<float> a;
        std::vector<float> b;
    };

    auto rank_denom = [&](int64_t rank) -> double {
        return adapter.use_rslora ? std::sqrt((double) rank) : (double) rank;
    };

    struct lora_merge_part {
        int part;
        llama_adapter_lora_weight w;
    };
    struct lora_split_entry {
        std::string prefix;
        std::string merged_name;
        const lora_merged_pair * pair;
        llama_adapter_lora_weight w;
    };
    std::map<std::string, std::vector<lora_merge_part>> merge_groups;
    std::vector<lora_split_entry> split_entries;
    std::map<std::string, llama_adapter_lora_weight> raw_final;

    for (auto & it : ab_map) {
        const std::string & name = it.first;
        const llama_adapter_lora_weight w = it.second;
        std::string prefix;
        std::string suffix;
        bool consumed = false;
        if (lora_parse_blk_name(name, prefix, suffix)) {
            for (const auto & pair : k_lora_merged_pairs) {
                int part = -1;
                const bool is_merged = suffix == pair.merged;
                if (suffix == pair.parts[0]) {
                    part = 0;
                } else if (suffix == pair.parts[1]) {
                    part = 1;
                }
                if (!is_merged && part < 0) {
                    continue;
                }
                const std::string merged_name = prefix + pair.merged;
                const ggml_tensor * merged_tensor = model.get_tensor(merged_name.c_str());
                if (part >= 0 && merged_tensor) {
                    merge_groups[merged_name].push_back({ part, w });
                    consumed = true;
                    break;
                }
                if (is_merged && !merged_tensor) {
                    const std::string p0_name = prefix + pair.parts[0];
                    const std::string p1_name = prefix + pair.parts[1];
                    if (model.get_tensor(p0_name.c_str()) || model.get_tensor(p1_name.c_str())) {
                        split_entries.push_back({ prefix, merged_name, &pair, w });
                        consumed = true;
                        break;
                    }
                }
            }
        }
        if (!consumed) {
            raw_final[name] = w;
        }
    }

    std::map<std::string, lora_custom_pair> custom_specs;

    for (auto & it : merge_groups) {
        const std::string & merged_name = it.first;
        const ggml_tensor * merged_tensor = model.get_tensor(merged_name.c_str());
        if (!merged_tensor) {
            throw std::runtime_error("internal error: missing merged base tensor '" + merged_name + "'");
        }
        struct part_data {
            bool present = false;
            int64_t off = 0;
            int64_t rank = 0;
            int64_t out_dim = 0;
            std::vector<float> a;
            std::vector<float> b;
        };
        part_data parts[2];
        int64_t in_dim = -1;
        for (auto & mp : it.second) {
            const auto & w = mp.w;
            const int part = mp.part;
            if (!w.a || !w.b) {
                throw std::runtime_error(format("LoRA tensor pair for '%s' part %d is missing one component", merged_name.c_str(), part));
            }
            if (parts[part].present) {
                throw std::runtime_error("LoRA tensor pair for '" + merged_name + "' has duplicate part");
            }
            if (w.a->ne[1] != w.b->ne[0]) {
                throw std::runtime_error("lora_a tensor is not transposed");
            }
            if (in_dim < 0) {
                in_dim = w.a->ne[0];
            } else if (in_dim != w.a->ne[0]) {
                throw std::runtime_error("LoRA tensor '" + merged_name + "' part input dimensions differ");
            }
            parts[part].present = true;
            parts[part].rank = w.a->ne[1];
            parts[part].out_dim = w.b->ne[1];
            parts[part].a = tensor_to_f32(w.a, read_tensor_raw(w.a));
            parts[part].b = tensor_to_f32(w.b, read_tensor_raw(w.b));
        }
        if (in_dim < 0) {
            throw std::runtime_error("LoRA merged group '" + merged_name + "' is empty");
        }
        if (merged_tensor->ne[0] != in_dim) {
            throw std::runtime_error("LoRA tensor '" + merged_name + "' has incorrect input dimension");
        }
        const int64_t out_total = merged_tensor->ne[1];
        if (parts[0].present && parts[1].present) {
            parts[0].off = 0;
            parts[1].off = parts[0].out_dim;
            if (parts[0].out_dim + parts[1].out_dim != out_total) {
                throw std::runtime_error("LoRA tensor '" + merged_name + "' output dimensions do not sum to the base tensor");
            }
        } else if (parts[0].present) {
            parts[0].off = 0;
            if (parts[0].out_dim > out_total) {
                throw std::runtime_error("LoRA tensor '" + merged_name + "' part has excessive output width");
            }
        } else if (parts[1].present) {
            if (parts[1].out_dim > out_total) {
                throw std::runtime_error("LoRA tensor '" + merged_name + "' part has excessive output width");
            }
            parts[1].off = out_total - parts[1].out_dim;
        } else {
            continue;
        }
        int64_t rank_total = 0;
        for (const auto & p : parts) {
            if (p.present) {
                rank_total += p.rank;
            }
        }
        lora_custom_pair spec;
        spec.in_dim = in_dim;
        spec.rank = rank_total;
        spec.out_dim = out_total;
        spec.a.assign((size_t) (in_dim * rank_total), 0.0f);
        spec.b.assign((size_t) (out_total * rank_total), 0.0f);
        int64_t rank_off = 0;
        for (const auto & p : parts) {
            if (!p.present) {
                continue;
            }
            std::copy(p.a.begin(), p.a.end(), spec.a.begin() + (size_t) (rank_off * in_dim));
            const double scale = adapter.alpha != 0.0f ? rank_denom(rank_total) / rank_denom(p.rank) : 1.0;
            for (int64_t o = 0; o < p.out_dim; ++o) {
                float * dst = spec.b.data() + (size_t) ((p.off + o) * rank_total + rank_off);
                const float * src = p.b.data() + (size_t) (o * p.rank);
                for (int64_t c = 0; c < p.rank; ++c) {
                    dst[c] = (float) (src[c] * scale);
                }
            }
            rank_off += p.rank;
        }
        custom_specs[merged_name] = std::move(spec);
    }

    for (auto & entry : split_entries) {
        const auto & w = entry.w;
        if (!w.a || !w.b) {
            throw std::runtime_error(format("LoRA tensor pair for '%s' is missing one component", entry.merged_name.c_str()));
        }
        if (w.a->ne[1] != w.b->ne[0]) {
            throw std::runtime_error("lora_a tensor is not transposed");
        }
        const int64_t in_dim = w.a->ne[0];
        const int64_t rank = w.a->ne[1];
        const int64_t out_total = w.b->ne[1];
        const std::vector<float> a = tensor_to_f32(w.a, read_tensor_raw(w.a));
        const std::vector<float> b = tensor_to_f32(w.b, read_tensor_raw(w.b));
        const std::string p0_name = entry.prefix + entry.pair->parts[0];
        const std::string p1_name = entry.prefix + entry.pair->parts[1];
        const ggml_tensor * p0 = model.get_tensor(p0_name.c_str());
        const ggml_tensor * p1 = model.get_tensor(p1_name.c_str());
        int64_t off[2] = { 0, 0 };
        int64_t width[2] = { 0, 0 };
        if (p0) {
            width[0] = p0->ne[1];
            off[0] = 0;
        }
        if (p1) {
            width[1] = p1->ne[1];
        }
        if (p0 && p1) {
            off[1] = width[0];
            if (width[0] + width[1] > out_total) {
                throw std::runtime_error("LoRA tensor '" + entry.merged_name + "' output width exceeds the base parts");
            }
        } else if (p1) {
            if (width[1] > out_total) {
                throw std::runtime_error("LoRA tensor '" + entry.merged_name + "' output width exceeds the base part");
            }
            off[1] = out_total - width[1];
        }
        const ggml_tensor * bases[2] = { p0, p1 };
        for (int part = 0; part < 2; ++part) {
            const ggml_tensor * base_t = bases[part];
            if (!base_t) {
                continue;
            }
            if (base_t->ne[0] != in_dim || base_t->ne[1] != width[part]) {
                throw std::runtime_error(format("LoRA tensor '%s' has incorrect shape for base part '%s'",
                            entry.merged_name.c_str(), base_t->name));
            }
            lora_custom_pair spec;
            spec.in_dim = in_dim;
            spec.rank = rank;
            spec.out_dim = width[part];
            spec.a = a;
            spec.b.resize((size_t) (rank * width[part]));
            std::copy(b.begin() + (size_t) (off[part] * rank),
                      b.begin() + (size_t) ((off[part] + width[part]) * rank),
                      spec.b.begin());
            const std::string part_name = part == 0 ? p0_name : p1_name;
            if (custom_specs.count(part_name) || raw_final.count(part_name)) {
                throw std::runtime_error("LoRA tensor '" + part_name + "' is produced twice");
            }
            custom_specs[part_name] = std::move(spec);
        }
    }

    std::map<std::string, lora_custom_pair> custom_uploads;
    for (auto & it : custom_specs) {
        const std::string & name = it.first;
        auto & spec = it.second;
        if (adapter.ab_map.count(name)) {
            throw std::runtime_error("LoRA tensor '" + name + "' is defined twice");
        }
        const auto * model_tensor = model.get_tensor(name.c_str());
        if (!model_tensor) {
            throw std::runtime_error("LoRA tensor '" + name + "' does not exist in base model (hint: maybe wrong base model?)");
        }
        if (model.hdmd.inverse_blocks.count(name)) {
            throw std::runtime_error("LoRA tensor '" + name + "' targets a prism.hadamard latent lookup table, which is not supported");
        }
        if (model_tensor->ne[0] != spec.in_dim || model_tensor->ne[1] != spec.out_dim) {
            throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
        }
        auto * buft = resolve_buft(model_tensor);
        ggml_context * dev_ctx = ctx_for_buft(buft);
        ggml_tensor * tensor_a = ggml_new_tensor_2d(dev_ctx, GGML_TYPE_F32, spec.in_dim, spec.rank);
        ggml_tensor * tensor_b = ggml_new_tensor_2d(dev_ctx, GGML_TYPE_F32, spec.rank, spec.out_dim);
        const std::string name_a = name + ".lora_a";
        const std::string name_b = name + ".lora_b";
        ggml_set_name(tensor_a, name_a.c_str());
        ggml_set_name(tensor_b, name_b.c_str());
        adapter.ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
        custom_uploads[name] = std::move(spec);
    }

    // add tensors
    for (auto & it : raw_final) {
        const std::string & name = it.first;
        llama_adapter_lora_weight & w = it.second;
        bool is_token_embd = str_endswith(name, "token_embd.weight");

        if (!w.a || !w.b) {
            throw std::runtime_error("LoRA tensor pair for '" + name + "' is missing one component");
        }

        // device buft and device ctx
        const auto * model_tensor = model.get_tensor(name.c_str());
        if (!model_tensor) {
            throw std::runtime_error("LoRA tensor '" + name + "' does not exist in base model (hint: maybe wrong base model?)");
        }
        // build_lora_mm feeds a folded weight's LoRA delta the primal input, so folded matmul weights are fine;
        // a latent lookup table (token_embd, also the head when the output is tied) stores rotated rows, refuse it
        if (model.hdmd.inverse_blocks.count(name)) {
            throw std::runtime_error("LoRA tensor '" + name + "' targets a prism.hadamard latent lookup table, which is not supported");
        }

        auto * buft = resolve_buft(model_tensor);
        ggml_context * dev_ctx = ctx_for_buft(buft);
        // validate tensor shape
        if (is_token_embd) {
            // expect B to be non-transposed, A and B are flipped; see llm_build_inp_embd()
            if (model_tensor->ne[0] != w.b->ne[1] || model_tensor->ne[1] != w.a->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
        } else {
            if (model_tensor->ne[0] != w.a->ne[0] || model_tensor->ne[1] != w.b->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
            if (w.a->ne[1] != w.b->ne[0]) {
                throw std::runtime_error("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
            }
        }

        // save tensor to adapter
        ggml_tensor * tensor_a = ggml_dup_tensor(dev_ctx, w.a);
        ggml_tensor * tensor_b = ggml_dup_tensor(dev_ctx, w.b);
        ggml_set_name(tensor_a, w.a->name);
        ggml_set_name(tensor_b, w.b->name);
        adapter.ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }

    // allocate tensors / buffers and zero
    {
        adapter.ctxs.reserve(ctx_map.size());
        adapter.bufs.reserve(ctx_map.size());
        for (auto & it : ctx_map) {
            ggml_backend_buffer_type_t buft = it.first;
            ggml_context * ctx_dev = it.second;
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft) };
            if (!buf) {
                throw std::runtime_error("failed to allocate buffer for lora adapter\n");
            }
            LLAMA_LOG_INFO("%s: %10s LoRA buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
            adapter.bufs.emplace_back(std::move(buf));
        }
    }

    // set tensor data
    {
        std::vector<uint8_t> read_buf;
        auto set_tensor = [&](ggml_tensor * orig, ggml_tensor * dev) {
            const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), gguf_find_tensor(ctx_gguf.get(), orig->name));
            const size_t size = ggml_nbytes(orig);
            if (offs + size < offs || offs + size > gguf_file.size()) {
                throw std::runtime_error(format("LoRA tensor '%s' data is not within the file bounds, file is corrupted or incomplete", orig->name));
            }
            read_buf.resize(size);
            gguf_file.seek(offs, SEEK_SET);
            gguf_file.read_raw(read_buf.data(), size);
            ggml_backend_tensor_set(dev, read_buf.data(), 0, size);
        };
        for (auto & it : adapter.ab_map) {
            auto upload = custom_uploads.find(it.first);
            if (upload != custom_uploads.end()) {
                ggml_backend_tensor_set(it.second.a, upload->second.a.data(), 0, upload->second.a.size() * sizeof(float));
                ggml_backend_tensor_set(it.second.b, upload->second.b.data(), 0, upload->second.b.size() * sizeof(float));
                continue;
            }
            auto orig = raw_final.find(it.first);
            if (orig == raw_final.end()) {
                throw std::runtime_error("internal error: missing source for LoRA tensor '" + it.first + "'");
            }
            auto dev = it.second;
            set_tensor(orig->second.a, dev.a);
            set_tensor(orig->second.b, dev.b);
        }
    }

    // register adapter with model
    model.loras.insert(&adapter);

    LLAMA_LOG_INFO("%s: loaded %zu tensors from lora file\n", __func__, adapter.ab_map.size()*2);
}

llama_adapter_lora * llama_adapter_lora_init(llama_model * model, const char * path_lora) {
    LLAMA_LOG_INFO("%s: loading lora adapter from '%s' ...\n", __func__, path_lora);

    FILE * file = ggml_fopen(path_lora, "rb");
    if (!file) {
        LLAMA_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path_lora, strerror(errno));
        return nullptr;
    }

    llama_adapter_lora * adapter = llama_adapter_lora_init_from_file_ptr(model, file);
    fclose(file);

    return adapter;
}

llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(llama_model * model, FILE * file) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);

    try {
        llama_adapter_lora_init_impl(*model, file, *adapter);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());

        delete adapter;
    }

    return nullptr;
}

int32_t llama_adapter_meta_val_str(const llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size) {
    const auto & it = adapter->gguf_kv.find(key);
    if (it == adapter->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_adapter_meta_count(const llama_adapter_lora * adapter) {
    return (int)adapter->gguf_kv.size();
}

int32_t llama_adapter_meta_key_by_index(const llama_adapter_lora * adapter, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_adapter_meta_val_str_by_index(const llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

void llama_adapter_lora_free(llama_adapter_lora * adapter) {
    if (adapter == nullptr) {
        return;
    }

    if (adapter->model != nullptr) {
        adapter->model->loras.erase(adapter);
        adapter->model = nullptr;
    }

    delete adapter;
}

uint64_t llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter) {
    if (!adapter) {
        return 0;
    }
    return adapter->alora_invocation_tokens.size();
}

const llama_token * llama_adapter_get_alora_invocation_tokens(const llama_adapter_lora * adapter) {
    GGML_ASSERT(adapter);
    return adapter->alora_invocation_tokens.data();
}

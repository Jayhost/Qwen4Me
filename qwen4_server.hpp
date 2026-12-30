#pragma once

#include "qwen4_common.hpp"
#include "qwen4_loader.hpp"

#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <signal.h>
#include <errno.h>

// Forward declarations from qwen4_forward.cpp
static int forward_prefill36(Transformer36& t, const int* tokens, int n, int pos0,
                             float temp, uint32_t seed, bool compute_tail_logits = true);
static float* forward_sample(Transformer36* t, int token, int pos, float temp, uint32_t seed);
static int sample_current(Transformer36* transformer, struct Sampler* sampler);
static void reset36(Transformer36& t);
static bool is_stop_token(int token);
static unsigned int random_u32(unsigned long long* state);

inline double g_prefill_ple_ms = 0.0;
inline double g_prefill_gpu_ms = 0.0;

namespace qwen4_srv {

// ----------------------------------------------------------------------------
// Minimal JSON Parser & Serializer (RFC 8259)

struct JVal {
    enum Type { JNULL, JBOOL, JNUM, JSTR, JARR, JOBJ } type = JNULL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;  // preserves key order

    bool is_null() const { return type == JNULL; }
    bool is_bool() const { return type == JBOOL; }
    bool is_num()  const { return type == JNUM; }
    bool is_str()  const { return type == JSTR; }
    bool is_arr()  const { return type == JARR; }
    bool is_obj()  const { return type == JOBJ; }

    const JVal* get(const std::string& k) const {
        if (type != JOBJ) return nullptr;
        for (const auto& kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    std::string str_or(const std::string& k, const std::string& def = "") const {
        const JVal* v = get(k);
        return (v && v->is_str()) ? v->str : def;
    }
    bool bool_or(const std::string& k, bool def) const {
        const JVal* v = get(k);
        return (v && v->is_bool()) ? v->b : def;
    }
    double num_or(const std::string& k, double def) const {
        const JVal* v = get(k);
        return (v && v->is_num()) ? v->num : def;
    }
};

struct JParser {
    const std::string& s;
    size_t i = 0;

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    }
    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out.push_back((char)cp);
        else if (cp < 0x800) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }
    uint32_t hex4() {
        if (i + 4 > s.size()) throw std::runtime_error("truncated \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char ch = s[i++];
            v <<= 4;
            if (ch >= '0' && ch <= '9') v |= (uint32_t)(ch - '0');
            else if (ch >= 'a' && ch <= 'f') v |= (uint32_t)(ch - 'a' + 10);
            else if (ch >= 'A' && ch <= 'F') v |= (uint32_t)(ch - 'A' + 10);
            else throw std::runtime_error("invalid hex digit");
        }
        return v;
    }
    std::string parse_string() {
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("expected '\"'");
        ++i;
        std::string out;
        while (i < s.size()) {
            char ch = s[i++];
            if (ch == '"') return out;
            if (ch == '\\') {
                if (i >= s.size()) throw std::runtime_error("truncated escape");
                char e = s[i++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && i + 2 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                            i += 2;
                            uint32_t lo = hex4();
                            if (lo >= 0xDC00 && lo <= 0xDFFF)
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(ch);
            }
        }
        throw std::runtime_error("unterminated string");
    }
    JVal parse_val() {
        ws();
        if (i >= s.size()) throw std::runtime_error("unexpected EOF in JSON");
        char ch = s[i];
        JVal v;
        if (ch == '"') {
            v.type = JVal::JSTR;
            v.str = parse_string();
            return v;
        }
        if (ch == '{') {
            v.type = JVal::JOBJ;
            ++i; ws();
            if (i < s.size() && s[i] == '}') { ++i; return v; }
            for (;;) {
                ws();
                std::string key = parse_string();
                ws();
                if (i >= s.size() || s[i] != ':') throw std::runtime_error("expected ':'");
                ++i;
                JVal val = parse_val();
                v.obj.emplace_back(std::move(key), std::move(val));
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; return v; }
                throw std::runtime_error("expected ',' or '}'");
            }
        }
        if (ch == '[') {
            v.type = JVal::JARR;
            ++i; ws();
            if (i < s.size() && s[i] == ']') { ++i; return v; }
            for (;;) {
                v.arr.push_back(parse_val());
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; return v; }
                throw std::runtime_error("expected ',' or ']'");
            }
        }
        if (s.compare(i, 4, "true") == 0)  { i += 4; v.type = JVal::JBOOL; v.b = true; return v; }
        if (s.compare(i, 5, "false") == 0) { i += 5; v.type = JVal::JBOOL; v.b = false; return v; }
        if (s.compare(i, 4, "null") == 0)  { i += 4; v.type = JVal::JNULL; return v; }
        if (ch == '-' || (ch >= '0' && ch <= '9')) {
            char* end = nullptr;
            v.type = JVal::JNUM;
            v.num = strtod(s.c_str() + i, &end);
            if (!end || end == s.c_str() + i) throw std::runtime_error("invalid number");
            i = (size_t)(end - s.c_str());
            return v;
        }
        throw std::runtime_error(std::string("unexpected char in JSON: ") + ch);
    }
};

static bool json_try_parse(const std::string& text, JVal& out) {
    try {
        JParser p{text, 0};
        out = p.parse_val();
        p.ws();
        return p.i == text.size();
    } catch (...) {
        return false;
    }
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char ch : s) {
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (ch < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)ch);
                    out += buf;
                } else {
                    out.push_back((char)ch);
                }
        }
    }
    out.push_back('"');
    return out;
}

static std::string json_dump(const JVal& v) {
    switch (v.type) {
        case JVal::JNULL: return "null";
        case JVal::JBOOL: return v.b ? "true" : "false";
        case JVal::JNUM: {
            if (std::isfinite(v.num) && std::floor(v.num) == v.num &&
                v.num >= -9007199254740992.0 && v.num <= 9007199254740992.0) {
                char buf[32];
                snprintf(buf, sizeof(buf), "%lld", (long long)v.num);
                return buf;
            }
            char buf[64];
            snprintf(buf, sizeof(buf), "%.17g", v.num);
            return buf;
        }
        case JVal::JSTR: return json_escape(v.str);
        case JVal::JARR: {
            std::string out = "[";
            for (size_t k = 0; k < v.arr.size(); ++k) {
                if (k) out.push_back(',');
                out += json_dump(v.arr[k]);
            }
            out.push_back(']');
            return out;
        }
        case JVal::JOBJ: {
            std::string out = "{";
            for (size_t k = 0; k < v.obj.size(); ++k) {
                if (k) out.push_back(',');
                out += json_escape(v.obj[k].first);
                out.push_back(':');
                out += json_dump(v.obj[k].second);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

// ----------------------------------------------------------------------------
// Qwen4 Chat Template Renderer + Tool Schema Index

using ParamTypeMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

static ParamTypeMap extract_param_types(const JVal* tools) {
    ParamTypeMap m;
    if (!tools || !tools->is_arr()) return m;
    for (const JVal& item : tools->arr) {
        const JVal* fn = item.get("function");
        if (!fn || !fn->is_obj()) fn = &item;
        std::string name = fn->str_or("name");
        if (name.empty()) continue;
        const JVal* params = fn->get("parameters");
        const JVal* props = params ? params->get("properties") : nullptr;
        if (!props || !props->is_obj()) continue;
        for (const auto& kv : props->obj) {
            std::string ty = kv.second.str_or("type");
            if (!ty.empty()) m[name][kv.first] = ty;
        }
    }
    return m;
}

static std::string render_msg_content(const JVal* content) {
    if (!content || content->is_null()) return "";
    if (content->is_str()) return content->str;
    if (content->is_arr()) {
        std::string out;
        for (const JVal& part : content->arr) {
            if (part.is_str()) out += part.str;
            else if (part.is_obj() && part.str_or("type") == "text") out += part.str_or("text");
        }
        return out;
    }
    return json_dump(*content);
}

static std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static void render_tool_calls_xml(std::string& out, const JVal* tcs) {
    if (!tcs || !tcs->is_arr()) return;
    for (const JVal& tc : tcs->arr) {
        const JVal* fn = tc.get("function");
        if (!fn || !fn->is_obj()) fn = &tc;
        std::string name = fn->str_or("name");
        out += "<tool_call>\n<function=" + name + ">\n";
        const JVal* raw_args = fn->get("arguments");
        JVal parsed_args;
        const JVal* arg_obj = nullptr;
        if (raw_args && raw_args->is_obj()) {
            arg_obj = raw_args;
        } else if (raw_args && raw_args->is_str() && json_try_parse(raw_args->str, parsed_args) && parsed_args.is_obj()) {
            arg_obj = &parsed_args;
        }
        if (arg_obj) {
            for (const auto& kv : arg_obj->obj) {
                out += "<parameter=" + kv.first + ">\n";
                out += kv.second.is_str() ? kv.second.str : json_dump(kv.second);
                out += "\n</parameter>\n";
            }
        }
        out += "</function>\n</tool_call>";
    }
}

struct RenderedPrompt {
    std::string prefix_sys;   // initial system+tools block (for sys-prefix caching)
    std::string body;         // conversation messages up to the trailing assistant header
    std::string gen_tail;     // "<|im_start|>assistant\n<think>" (+ "</think>" if no-think)
    bool thinking = true;
};

static RenderedPrompt render_qwen4_prompt(const JVal& req, bool default_think) {
    RenderedPrompt rp;
    bool enable_thinking = default_think;
    std::string effort = enable_thinking ? "high" : "off";

    if (const JVal* ctk = req.get("chat_template_kwargs")) {
        if (const JVal* et = ctk->get("enable_thinking"); et && et->is_bool()) {
            enable_thinking = et->b;
            effort = enable_thinking ? "high" : "off";
        }
        if (const JVal* re = ctk->get("reasoning_effort"); re && re->is_str()) {
            effort = re->str;
            enable_thinking = (effort != "off");
        }
    }
    if (const JVal* re = req.get("reasoning_effort"); re && re->is_str()) {
        effort = re->str;
        enable_thinking = (effort != "off");
    }
    rp.thinking = enable_thinking;

    // 1. Qwen4 header + tools declaration block (exact match to GGUF chat_template)
    rp.prefix_sys = "<|im_start|>system\nReasoning effort is set to " + effort + ".";
    const JVal* tools = req.get("tools");
    if (tools && tools->is_arr() && !tools->arr.empty()) {
        rp.prefix_sys += "\n\n# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n";
        for (const JVal& tool : tools->arr) {
            rp.prefix_sys += json_dump(tool) + "\n";
        }
        rp.prefix_sys += "</tools>\n\n"
            "If you choose to call a function, use exactly this format:\n"
            "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
            "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    rp.prefix_sys += "<|im_end|>\n";

    // 2. Messages (first system message attaches to prefix_sys so /reset reuses it too)
    const JVal* msgs = req.get("messages");
    if (msgs && msgs->is_arr()) {
        for (size_t idx = 0; idx < msgs->arr.size(); ++idx) {
            const JVal& m = msgs->arr[idx];
            std::string role = m.str_or("role");
            if (role == "developer") role = "system";
            std::string block;
            if (role == "system" || role == "user") {
                block = "<|im_start|>" + role + "\n" + render_msg_content(m.get("content")) + "<|im_end|>\n";
            } else if (role == "tool") {
                block = "<|im_start|>tool\n" + render_msg_content(m.get("content")) + "\n<|im_end|>\n";
            } else if (role == "assistant") {
                std::string reasoning = trim_ws(render_msg_content(
                    m.get("reasoning_content") ? m.get("reasoning_content") : m.get("reasoning")));
                std::string content = trim_ws(render_msg_content(m.get("content")));
                block = "<|im_start|>assistant\n<think>";
                if (effort == "off" && reasoning.empty()) {
                    block += "</think>";
                } else {
                    block += reasoning + "</think>";
                }
                block += content;
                render_tool_calls_xml(block, m.get("tool_calls"));
                block += "<|im_end|>\n";
            }
            if (idx == 0 && role == "system") rp.prefix_sys += block;
            else rp.body += block;
        }
    }

    // 3. Generation prompt
    rp.gen_tail = "<|im_start|>assistant\n<think>";
    if (!enable_thinking) rp.gen_tail += "</think>";
    return rp;
}

// ----------------------------------------------------------------------------
// Qwen4 XML + Hermes JSON Tool-Call Parser

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

static std::string strip_one_outer_newline(const std::string& s) {
    size_t a = 0, b = s.size();
    if (a < b && s[a] == '\r') ++a;
    if (a < b && s[a] == '\n') ++a;
    if (b > a && s[b - 1] == '\n') --b;
    if (b > a && s[b - 1] == '\r') --b;
    return s.substr(a, b - a);
}

static std::string format_param_json(const std::string& raw, const std::string& schema_type) {
    std::string val = strip_one_outer_newline(raw);
    if (schema_type == "string") return json_escape(val);
    std::string tr = trim_ws(val);
    JVal parsed;
    if (!tr.empty() && json_try_parse(tr, parsed)) {
        if (schema_type == "integer" || schema_type == "number") {
            if (parsed.is_num()) return json_dump(parsed);
        } else if (schema_type == "boolean") {
            if (parsed.is_bool()) return json_dump(parsed);
        } else if (schema_type == "array") {
            if (parsed.is_arr()) return json_dump(parsed);
        } else if (schema_type == "object") {
            if (parsed.is_obj()) return json_dump(parsed);
        } else if (schema_type.empty()) {
            if (parsed.is_bool() || parsed.is_null() || parsed.is_obj() || parsed.is_arr())
                return json_dump(parsed);
        }
    }
    return json_escape(val);
}

static bool parse_tool_call_inner(const std::string& inner,
                                  const ParamTypeMap& ptypes,
                                  const std::string& call_id,
                                  ParsedToolCall& out) {
    // 1. Qwen4 / Qwen3-Coder XML format: <function=NAME> ... <parameter=K>V</parameter> ... </function>
    size_t fn_pos = inner.find("<function=");
    if (fn_pos != std::string::npos) {
        size_t fn_end = inner.find('>', fn_pos + 10);
        if (fn_end == std::string::npos) return false;
        out.id = call_id;
        out.name = trim_ws(inner.substr(fn_pos + 10, fn_end - (fn_pos + 10)));
        if (out.name.empty()) return false;

        auto tit = ptypes.find(out.name);
        std::string args = "{";
        bool first = true;
        size_t pos = fn_end + 1;
        while (true) {
            size_t p_pos = inner.find("<parameter=", pos);
            if (p_pos == std::string::npos) break;
            size_t p_gt = inner.find('>', p_pos + 11);
            if (p_gt == std::string::npos) break;
            std::string pname = trim_ws(inner.substr(p_pos + 11, p_gt - (p_pos + 11)));
            size_t p_close = inner.find("</parameter>", p_gt + 1);
            std::string pval;
            if (p_close == std::string::npos) {
                size_t fn_close = inner.find("</function>", p_gt + 1);
                pval = inner.substr(p_gt + 1, fn_close == std::string::npos ? std::string::npos : fn_close - (p_gt + 1));
                pos = inner.size();
            } else {
                pval = inner.substr(p_gt + 1, p_close - (p_gt + 1));
                pos = p_close + 12;
            }
            std::string sty;
            if (tit != ptypes.end()) {
                auto pit = tit->second.find(pname);
                if (pit != tit->second.end()) sty = pit->second;
            }
            if (!first) args.push_back(',');
            first = false;
            args += json_escape(pname) + ":" + format_param_json(pval, sty);
        }
        args.push_back('}');
        out.arguments_json = std::move(args);
        return true;
    }

    // 2. Fallback: Hermes JSON format {"name": "...", "arguments": {...}}
    std::string tr = trim_ws(inner);
    JVal j;
    if (json_try_parse(tr, j) && j.is_obj()) {
        std::string name = j.str_or("name");
        if (name.empty()) return false;
        out.id = call_id;
        out.name = name;
        const JVal* a = j.get("arguments");
        if (!a || a->is_null()) out.arguments_json = "{}";
        else if (a->is_str()) out.arguments_json = a->str;
        else out.arguments_json = json_dump(*a);
        return true;
    }
    return false;
}

// ----------------------------------------------------------------------------
// Hybrid Prefix State Cache (Host RAM Recurrent Snapshots + In-Place KV Reuse)

struct ShardRecSnap {
    std::vector<uint8_t> conv;
    std::vector<uint8_t> delta;
    std::vector<uint8_t> ple_conv;
};

struct PrefixSnap {
    std::vector<int> tokens;
    std::vector<ShardRecSnap> shards;
    bool valid() const { return !tokens.empty(); }
    void clear() { tokens.clear(); shards.clear(); }
};

struct PrefixCache {
    PrefixSnap snap_sys;   // checkpoint after system+tools block
    PrefixSnap snap_last;  // checkpoint before last assistant generation turn
    double last_snap_ms = 0.0;

    static void save_snap(Transformer36& t, const int* toks, int n, PrefixSnap& dst) {
        dst.tokens.assign(toks, toks + n);
        dst.shards.resize(t.shards.size());
        for (size_t si = 0; si < t.shards.size(); ++si) {
            switch_device36(si);
            auto& s = t.shards[si]->s;
            auto& rs = dst.shards[si];
            if (s.conv_state.handle && s.conv_state.size) {
                rs.conv.resize((size_t)s.conv_state.size);
                vk.download_buffer(s.conv_state, rs.conv.data(), s.conv_state.size);
            }
            if (s.delta_state.handle && s.delta_state.size) {
                rs.delta.resize((size_t)s.delta_state.size);
                vk.download_buffer(s.delta_state, rs.delta.data(), s.delta_state.size);
            }
            if (s.ple_conv_state.handle && s.ple_conv_state.size) {
                rs.ple_conv.resize((size_t)s.ple_conv_state.size);
                vk.download_buffer(s.ple_conv_state, rs.ple_conv.data(), s.ple_conv_state.size);
            }
        }
    }

    static void restore_snap(Transformer36& t, const PrefixSnap& src) {
        for (size_t si = 0; si < t.shards.size(); ++si) {
            switch_device36(si);
            auto& s = t.shards[si]->s;
            const auto& rs = src.shards[si];
            if (s.conv_state.handle && !rs.conv.empty())
                vk.upload_buffer(s.conv_state, rs.conv.data(), (VkDeviceSize)rs.conv.size());
            if (s.delta_state.handle && !rs.delta.empty())
                vk.upload_buffer(s.delta_state, rs.delta.data(), (VkDeviceSize)rs.delta.size());
            if (s.ple_conv_state.handle && !rs.ple_conv.empty())
                vk.upload_buffer(s.ple_conv_state, rs.ple_conv.data(), (VkDeviceSize)rs.ple_conv.size());
        }
        t.token_history = src.tokens;
    }

    static bool matches_prefix(const PrefixSnap& snap, const std::vector<int>& toks) {
        if (!snap.valid() || toks.size() <= snap.tokens.size()) return false;
        return memcmp(snap.tokens.data(), toks.data(), snap.tokens.size() * sizeof(int)) == 0;
    }

    // Prefills `toks` using the best matching checkpoint, updates checkpoints,
    // and returns the first sampled token id.
    int prefill_cached(Transformer36& t, const std::vector<int>& toks,
                       int sys_end, int snap_cut,
                       float temp, uint32_t seed, bool use_cache,
                       int& reused_tokens) {
        const int n = (int)toks.size();
        int pos = 0;
        reused_tokens = 0;
        last_snap_ms = 0.0;

        auto ts0 = std::chrono::steady_clock::now();
        if (use_cache && matches_prefix(snap_last, toks)) {
            restore_snap(t, snap_last);
            pos = (int)snap_last.tokens.size();
            reused_tokens = pos;
        } else if (use_cache && matches_prefix(snap_sys, toks)) {
            restore_snap(t, snap_sys);
            pos = (int)snap_sys.tokens.size();
            reused_tokens = pos;
        } else {
            reset36(t);
            pos = 0;
        }
        last_snap_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

        // Save system+tools checkpoint when starting before sys_end
        if (use_cache && sys_end > pos && sys_end < n) {
            forward_prefill36(t, toks.data() + pos, sys_end - pos, pos, temp, seed, false);
            pos = sys_end;
            auto ts1 = std::chrono::steady_clock::now();
            save_snap(t, toks.data(), pos, snap_sys);
            last_snap_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts1).count();
        }

        // Save pre-assistant checkpoint so the next tool/user turn reuses everything up to snap_cut
        if (use_cache && snap_cut > pos && snap_cut < n) {
            forward_prefill36(t, toks.data() + pos, snap_cut - pos, pos, temp, seed, false);
            pos = snap_cut;
            auto ts2 = std::chrono::steady_clock::now();
            save_snap(t, toks.data(), pos, snap_last);
            last_snap_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts2).count();
        }

        // Prefill remaining tail (always >= 1 token) and compute logits + first token
        return forward_prefill36(t, toks.data() + pos, n - pos, pos, temp, seed, true);
    }
};

// ----------------------------------------------------------------------------
// UTF-8 Complete-Codepoint Accumulator + Streaming Tag Parser

static size_t utf8_complete_prefix(const std::string& s) {
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        size_t need = 1;
        if ((c & 0x80) == 0x00) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else { ++i; continue; }  // invalid lead byte: pass through
        if (i + need > n) break;
        i += need;
    }
    return i;
}

// Length of the longest suffix of `buf` that is a prefix of `tag`.
static size_t partial_tag_suffix(const std::string& buf, const std::string& tag) {
    size_t max_len = std::min(buf.size(), tag.size() - 1);
    for (size_t len = max_len; len > 0; --len) {
        if (buf.compare(buf.size() - len, len, tag, 0, len) == 0) return len;
    }
    return 0;
}

// ----------------------------------------------------------------------------
// HTTP Socket Helpers

static bool send_all(int fd, const char* data, size_t len) {
    while (len > 0) {
        ssize_t n = send(fd, data, len, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        data += n;
        len -= (size_t)n;
    }
    return true;
}

static bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

static void send_json_response(int fd, int status, const char* reason, const std::string& body) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        status, reason, body.size());
    send_all(fd, hdr, (size_t)n);
    send_str(fd, body);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

static bool read_http_request(int fd, HttpRequest& req) {
    std::string raw;
    char buf[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, (size_t)n);
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 262144 && hdr_end == std::string::npos) return false;
    }
    std::string hdr = raw.substr(0, hdr_end);
    std::string rest = raw.substr(hdr_end + 4);

    size_t sp1 = hdr.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdr.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = hdr.substr(0, sp1);
    req.path   = hdr.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qm = req.path.find('?');
    if (qm != std::string::npos) req.path.resize(qm);

    size_t content_len = 0;
    bool chunked = false;
    std::istringstream iss(hdr);
    std::string line;
    std::getline(iss, line);
    while (std::getline(iss, line)) {
        size_t col = line.find(':');
        if (col == std::string::npos) continue;
        std::string k = line.substr(0, col);
        for (char& ch : k) ch = (char)tolower((unsigned char)ch);
        std::string v = trim_ws(line.substr(col + 1));
        if (k == "content-length") content_len = (size_t)strtoull(v.c_str(), nullptr, 10);
        else if (k == "transfer-encoding" && v.find("chunked") != std::string::npos) chunked = true;
    }

    if (chunked) {
        std::string acc = rest;
        std::string out;
        while (true) {
            size_t crlf;
            while ((crlf = acc.find("\r\n")) == std::string::npos) {
                ssize_t n = recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) return false;
                acc.append(buf, (size_t)n);
            }
            size_t sz = (size_t)strtoull(acc.substr(0, crlf).c_str(), nullptr, 16);
            acc.erase(0, crlf + 2);
            if (sz == 0) break;
            while (acc.size() < sz + 2) {
                ssize_t n = recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) return false;
                acc.append(buf, (size_t)n);
            }
            out.append(acc, 0, sz);
            acc.erase(0, sz + 2);
        }
        req.body = std::move(out);
        return true;
    }

    if (content_len > 64ull * 1024 * 1024) return false;
    req.body = std::move(rest);
    req.body.reserve(content_len);
    while (req.body.size() < content_len) {
        ssize_t n = recv(fd, buf, std::min(sizeof(buf), content_len - req.body.size()), 0);
        if (n <= 0) return false;
        req.body.append(buf, (size_t)n);
    }
    if (req.body.size() > content_len) req.body.resize(content_len);
    return true;
}

// ----------------------------------------------------------------------------
// OpenAI Chat Completions Request Handler

static void handle_chat_completions(int fd, const HttpRequest& http_req,
                                    Transformer36& t, Tokenizer& tok,
                                    Sampler& default_sampler, PrefixCache& pcache,
                                    const std::string& model_id, int default_max_tokens,
                                    uint64_t req_seq) {
    JVal req;
    if (!json_try_parse(http_req.body, req) || !req.is_obj()) {
        send_json_response(fd, 400, "Bad Request",
            "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}");
        return;
    }

    const bool stream = req.bool_or("stream", false);
    const bool cache_prompt = req.bool_or("cache_prompt", true);
    bool include_usage = false;
    if (const JVal* so = req.get("stream_options")) include_usage = so->bool_or("include_usage", false);
    const float temp = (float)std::max(0.0, req.num_or("temperature", (double)default_sampler.temperature));
    int max_tokens = (int)req.num_or("max_tokens", 0.0);
    if (max_tokens <= 0) max_tokens = (int)req.num_or("max_completion_tokens", 0.0);
    if (max_tokens <= 0) max_tokens = default_max_tokens;
    const std::string resp_model = req.str_or("model", model_id);

    const char* dis_think = getenv("QWEN36_DISABLE_THINKING");
    const bool default_think = !(dis_think && atoi(dis_think) != 0);
    RenderedPrompt rp = render_qwen4_prompt(req, default_think);
    ParamTypeMap ptypes = extract_param_types(req.get("tools"));

    // Encode each segment separately so checkpoint boundaries align cleanly with BPE tokens.
    auto encode_str = [&](const std::string& s, std::vector<int>& dst) {
        if (s.empty()) return;
        std::vector<char> cstr(s.begin(), s.end());
        cstr.push_back('\0');
        std::vector<int> tmp(s.size() + 8);
        int ntok = 0;
        encode(&tok, cstr.data(), tmp.data(), &ntok, 0);
        dst.insert(dst.end(), tmp.begin(), tmp.begin() + ntok);
    };

    std::vector<int> prompt_tokens;
    encode_str(rp.prefix_sys, prompt_tokens);
    const int sys_end = (int)prompt_tokens.size();
    encode_str(rp.body, prompt_tokens);
    const int snap_cut = (int)prompt_tokens.size();
    encode_str(rp.gen_tail, prompt_tokens);

    const int n_prompt = (int)prompt_tokens.size();
    if (n_prompt < 1) {
        send_json_response(fd, 400, "Bad Request",
            "{\"error\":{\"message\":\"Empty prompt\",\"type\":\"invalid_request_error\"}}");
        return;
    }
    if (n_prompt >= t.config.seq_len) {
        char err[256];
        snprintf(err, sizeof(err),
            "{\"error\":{\"message\":\"the request exceeds the available context size (%d >= %d)\","
            "\"type\":\"exceed_context_size_error\",\"n_prompt_tokens\":%d,\"n_ctx\":%d}}",
            n_prompt, t.config.seq_len, n_prompt, t.config.seq_len);
        send_json_response(fd, 413, "Payload Too Large", err);
        return;
    }

    const int room = t.config.seq_len - n_prompt;
    const int gen_limit = std::min(max_tokens, room);

    char cmpl_id[64];
    snprintf(cmpl_id, sizeof(cmpl_id), "chatcmpl-%llu", (unsigned long long)req_seq);
    const long long created = (long long)time(NULL);

    if (stream) {
        const char* sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        if (!send_all(fd, sse_hdr, strlen(sse_hdr))) return;
    }

    auto send_sse_delta = [&](const std::string& delta_json, const char* finish_reason) -> bool {
        if (!stream) return true;
        std::string chunk = "data: {\"id\":" + json_escape(cmpl_id)
            + ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created)
            + ",\"model\":" + json_escape(resp_model)
            + ",\"choices\":[{\"index\":0,\"delta\":" + delta_json
            + ",\"finish_reason\":" + (finish_reason ? json_escape(finish_reason) : std::string("null"))
            + "}]}\n\n";
        return send_str(fd, chunk);
    };

    g_prefill_ple_ms = 0.0;
    g_prefill_gpu_ms = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    int reused = 0;
    uint32_t pseed = random_u32(&default_sampler.rng_state);
    int root = pcache.prefill_cached(t, prompt_tokens, sys_end, snap_cut, temp, pseed, cache_prompt, reused);
    double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[srv #%llu] prompt=%d (cached=%d, new=%d) prefill=%.1f ms (gpu=%.1f, ple=%.1f, snap=%.1f)\n",
            (unsigned long long)req_seq, n_prompt, reused, n_prompt - reused,
            prefill_ms, g_prefill_gpu_ms, g_prefill_ple_ms, pcache.last_snap_ms);

    // Streaming parser state machine: THINK -> CONTENT <-> TOOL_CALL
    enum State { ST_THINK, ST_CONTENT, ST_TOOL } st = rp.thinking ? ST_THINK : ST_CONTENT;
    const std::string TAG_END_THINK = "</think>";
    const std::string TAG_TC_OPEN   = "<tool_call>";
    const std::string TAG_TC_CLOSE  = "</tool_call>";

    std::string utf8_buf;
    std::string parse_buf;
    std::string full_reasoning;
    std::string full_content;
    std::vector<ParsedToolCall> tool_calls;
    bool client_ok = true;

    auto emit_reasoning = [&](const std::string& txt) {
        if (txt.empty() || !client_ok) return;
        full_reasoning += txt;
        if (stream) client_ok = send_sse_delta("{\"reasoning_content\":" + json_escape(txt) + "}", nullptr);
    };
    auto emit_content = [&](const std::string& txt) {
        if (txt.empty() || !client_ok) return;
        full_content += txt;
        if (stream) client_ok = send_sse_delta("{\"content\":" + json_escape(txt) + "}", nullptr);
    };
    auto emit_tool_call = [&](const ParsedToolCall& tc, int idx) {
        tool_calls.push_back(tc);
        if (stream && client_ok) {
            std::string d = "{\"tool_calls\":[{\"index\":" + std::to_string(idx)
                + ",\"id\":" + json_escape(tc.id)
                + ",\"type\":\"function\",\"function\":{\"name\":" + json_escape(tc.name)
                + ",\"arguments\":" + json_escape(tc.arguments_json) + "}}]}";
            client_ok = send_sse_delta(d, nullptr);
        }
    };

    auto pump_parser = [&](bool flush_eof) {
        for (;;) {
            if (st == ST_THINK) {
                size_t p = parse_buf.find(TAG_END_THINK);
                if (p != std::string::npos) {
                    emit_reasoning(parse_buf.substr(0, p));
                    parse_buf.erase(0, p + TAG_END_THINK.size());
                    st = ST_CONTENT;
                    continue;
                }
                if (flush_eof) {
                    emit_reasoning(parse_buf);
                    parse_buf.clear();
                    break;
                }
                size_t keep = partial_tag_suffix(parse_buf, TAG_END_THINK);
                if (parse_buf.size() > keep) {
                    emit_reasoning(parse_buf.substr(0, parse_buf.size() - keep));
                    parse_buf.erase(0, parse_buf.size() - keep);
                }
                break;
            } else if (st == ST_CONTENT) {
                size_t p = parse_buf.find(TAG_TC_OPEN);
                if (p != std::string::npos) {
                    emit_content(parse_buf.substr(0, p));
                    parse_buf.erase(0, p + TAG_TC_OPEN.size());
                    st = ST_TOOL;
                    continue;
                }
                if (flush_eof) {
                    emit_content(parse_buf);
                    parse_buf.clear();
                    break;
                }
                size_t keep = partial_tag_suffix(parse_buf, TAG_TC_OPEN);
                if (parse_buf.size() > keep) {
                    emit_content(parse_buf.substr(0, parse_buf.size() - keep));
                    parse_buf.erase(0, parse_buf.size() - keep);
                }
                break;
            } else { // ST_TOOL
                size_t p = parse_buf.find(TAG_TC_CLOSE);
                if (p != std::string::npos) {
                    std::string inner = parse_buf.substr(0, p);
                    parse_buf.erase(0, p + TAG_TC_CLOSE.size());
                    char cid[48];
                    snprintf(cid, sizeof(cid), "call_%llu_%zu", (unsigned long long)req_seq, tool_calls.size());
                    ParsedToolCall tc;
                    if (parse_tool_call_inner(inner, ptypes, cid, tc)) {
                        emit_tool_call(tc, (int)tool_calls.size());
                    } else {
                        emit_content(TAG_TC_OPEN + inner + TAG_TC_CLOSE);
                    }
                    st = ST_CONTENT;
                    continue;
                }
                if (flush_eof) {
                    if (!parse_buf.empty()) {
                        char cid[48];
                        snprintf(cid, sizeof(cid), "call_%llu_%zu", (unsigned long long)req_seq, tool_calls.size());
                        ParsedToolCall tc;
                        if (parse_tool_call_inner(parse_buf, ptypes, cid, tc))
                            emit_tool_call(tc, (int)tool_calls.size());
                        else
                            emit_content(TAG_TC_OPEN + parse_buf);
                        parse_buf.clear();
                    }
                    break;
                }
                break;
            }
        }
    };

    if (stream) client_ok = send_sse_delta("{\"role\":\"assistant\"}", nullptr);

    int pos = n_prompt;
    int gen_tokens = 0;
    bool hit_stop = false;
    auto g0 = std::chrono::steady_clock::now();

    while (gen_tokens < gen_limit && client_ok) {
        if (is_stop_token(root)) { hit_stop = true; break; }
        char* piece = decode_token_id(root);
        utf8_buf.append(piece);
        free(piece);

        size_t ok_len = utf8_complete_prefix(utf8_buf);
        if (ok_len > 0) {
            parse_buf.append(utf8_buf, 0, ok_len);
            utf8_buf.erase(0, ok_len);
            pump_parser(false);
        }
        ++gen_tokens;
        if (!client_ok || gen_tokens >= gen_limit || pos >= t.config.seq_len) break;

        uint32_t seed = random_u32(&default_sampler.rng_state);
        forward_sample(&t, root, pos, temp, seed);
        ++pos;
        root = sample_current(&t, &default_sampler);
    }

    if (client_ok) {
        if (!utf8_buf.empty()) { parse_buf += utf8_buf; utf8_buf.clear(); }
        pump_parser(true);
    }

    double gen_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
    fprintf(stderr, "[srv #%llu] gen=%d tok in %.2fs (%.2f tok/s), tool_calls=%zu%s\n",
            (unsigned long long)req_seq, gen_tokens, gen_sec,
            gen_tokens / std::max(gen_sec, 1e-9), tool_calls.size(),
            client_ok ? "" : " [client disconnected]");

    const char* finish_reason = !tool_calls.empty() ? "tool_calls" : (hit_stop ? "stop" : "length");
    if (!client_ok) return;

    std::string usage_json = "{\"prompt_tokens\":" + std::to_string(n_prompt)
        + ",\"completion_tokens\":" + std::to_string(gen_tokens)
        + ",\"total_tokens\":" + std::to_string(n_prompt + gen_tokens) + "}";

    if (stream) {
        send_sse_delta("{}", finish_reason);
        if (include_usage) {
            std::string uchunk = "data: {\"id\":" + json_escape(cmpl_id)
                + ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created)
                + ",\"model\":" + json_escape(resp_model)
                + ",\"choices\":[],\"usage\":" + usage_json + "}\n\n";
            send_str(fd, uchunk);
        }
        send_str(fd, "data: [DONE]\n\n");
    } else {
        std::string msg = "{\"role\":\"assistant\",\"content\":" + json_escape(full_content);
        if (!full_reasoning.empty()) msg += ",\"reasoning_content\":" + json_escape(full_reasoning);
        if (!tool_calls.empty()) {
            msg += ",\"tool_calls\":[";
            for (size_t i = 0; i < tool_calls.size(); ++i) {
                if (i) msg.push_back(',');
                msg += "{\"id\":" + json_escape(tool_calls[i].id)
                    + ",\"type\":\"function\",\"function\":{\"name\":" + json_escape(tool_calls[i].name)
                    + ",\"arguments\":" + json_escape(tool_calls[i].arguments_json) + "}}";
            }
            msg.push_back(']');
        }
        msg.push_back('}');
        std::string resp = "{\"id\":" + json_escape(cmpl_id)
            + ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created)
            + ",\"model\":" + json_escape(resp_model)
            + ",\"choices\":[{\"index\":0,\"message\":" + msg
            + ",\"finish_reason\":" + json_escape(finish_reason) + "}]"
            + ",\"usage\":" + usage_json + "}";
        send_json_response(fd, 200, "OK", resp);
    }
}

// ----------------------------------------------------------------------------
// Server Main Loop

static int run_openai_server(Transformer36& t, Tokenizer& tok, Sampler& sampler,
                             const std::string& host, int port,
                             const std::string& model_id, int default_max_tokens) {
    signal(SIGPIPE, SIG_IGN);
    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) throw std::runtime_error("socket() failed");
    int one = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
        close(sfd);
        throw std::runtime_error("invalid --host IPv4 address: " + host);
    }
    if (bind(sfd, (sockaddr*)&addr, sizeof(addr)) < 0) {
        int e = errno;
        close(sfd);
        throw std::runtime_error("bind(" + host + ":" + std::to_string(port) + ") failed: " + strerror(e));
    }
    if (listen(sfd, 16) < 0) {
        close(sfd);
        throw std::runtime_error("listen() failed");
    }

    fprintf(stderr, "\nOpenAI-compatible server listening on http://%s:%d\n", host.c_str(), port);
    fprintf(stderr, "  Endpoints: /v1/chat/completions, /v1/models, /props, /health\n");
    fprintf(stderr, "  Model: %s | n_ctx: %d | default max_tokens: %d\n",
            model_id.c_str(), t.config.seq_len, default_max_tokens);
    fprintf(stderr, "  Connect simple_harness.py with: python3 simple_harness.py --url http://%s:%d\n\n",
            host.c_str(), port);

    PrefixCache pcache;
    uint64_t req_seq = 0;

    for (;;) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = accept(sfd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        try {
            HttpRequest req;
            if (read_http_request(cfd, req)) {
                if (req.method == "OPTIONS") {
                    send_json_response(cfd, 200, "OK", "{}");
                } else if (req.method == "GET" && req.path == "/health") {
                    send_json_response(cfd, 200, "OK", "{\"status\":\"ok\"}");
                } else if (req.method == "GET" && (req.path == "/props" || req.path == "/v1/props")) {
                    char buf[256];
                    snprintf(buf, sizeof(buf),
                        "{\"n_ctx\":%d,\"default_generation_settings\":{\"n_ctx\":%d},\"model_path\":%s}",
                        t.config.seq_len, t.config.seq_len, json_escape(model_id).c_str());
                    send_json_response(cfd, 200, "OK", buf);
                } else if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
                    char buf[512];
                    snprintf(buf, sizeof(buf),
                        "{\"object\":\"list\",\"data\":[{\"id\":%s,\"object\":\"model\","
                        "\"context_length\":%d,\"meta\":{\"n_ctx_train\":%d}}]}",
                        json_escape(model_id).c_str(), t.config.seq_len, t.config.seq_len);
                    send_json_response(cfd, 200, "OK", buf);
                } else if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
                    handle_chat_completions(cfd, req, t, tok, sampler, pcache, model_id, default_max_tokens, ++req_seq);
                } else {
                    send_json_response(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
                }
            }
        } catch (const std::exception& e) {
            fprintf(stderr, "[srv] request error: %s\n", e.what());
            send_json_response(cfd, 500, "Internal Server Error",
                "{\"error\":{\"message\":" + json_escape(e.what()) + "}}");
        }
        close(cfd);
    }
    close(sfd);
    return 0;
}

} // namespace qwen4_srv
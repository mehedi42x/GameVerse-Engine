#pragma once
// Bounded JSON parser for the generic runtime (declared game data:
// runtime declarations, save payloads). Hostile-input safe: input
// size, nesting depth, node count and string length are all capped;
// any violation fails the whole parse (fail closed, no partial tree
// is ever handed to the kernel). No game concepts live here.
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gv::runtime::json {

inline constexpr std::size_t kMaxInputBytes = 8u << 20;
inline constexpr int kMaxDepth = 48;
inline constexpr std::size_t kMaxNodes = 262144;
inline constexpr std::size_t kMaxStringBytes = 16384;

struct Value {
  enum class Type { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool boolean = false;
  double number = 0;
  std::string string;
  std::vector<Value> array;
  std::map<std::string, Value> object;

  bool isObject() const { return type == Type::Object; }
  bool isArray() const { return type == Type::Array; }
  bool isString() const { return type == Type::String; }
  bool isNumber() const { return type == Type::Number; }
  const Value* find(std::string_view key) const {
    if (!isObject()) return nullptr;
    auto it = object.find(std::string(key));
    return it == object.end() ? nullptr : &it->second;
  }
  double num(double fallback = 0) const {
    return (isNumber() && std::isfinite(number)) ? number : fallback;
  }
  std::string str(const std::string& fallback = {}) const {
    return isString() ? string : fallback;
  }
  bool booleanOr(bool fallback) const {
    return type == Type::Bool ? boolean : fallback;
  }
};

class Parser {
 public:
  explicit Parser(std::string_view text) : s_(text) {}
  bool parse(Value& out) {
    if (s_.size() > kMaxInputBytes) return false;
    skipWs();
    if (!parseValue(out, 0)) return false;
    skipWs();
    return pos_ == s_.size();
  }

 private:
  std::string_view s_;
  std::size_t pos_ = 0, nodes_ = 0;
  void skipWs() {
    while (pos_ < s_.size() &&
           (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' ||
            s_[pos_] == '\r'))
      pos_++;
  }
  bool consume(char c) {
    skipWs();
    if (pos_ < s_.size() && s_[pos_] == c) { pos_++; return true; }
    return false;
  }
  bool parseValue(Value& out, int depth) {
    if (depth > kMaxDepth || ++nodes_ > kMaxNodes) return false;
    skipWs();
    if (pos_ >= s_.size()) return false;
    char c = s_[pos_];
    if (c == '{') {
      pos_++;
      out.type = Value::Type::Object;
      if (consume('}')) return true;
      while (true) {
        std::string key;
        if (!parseString(key)) return false;
        if (!consume(':')) return false;
        Value v;
        if (!parseValue(v, depth + 1)) return false;
        out.object[std::move(key)] = std::move(v);
        if (consume(',')) continue;
        return consume('}');
      }
    }
    if (c == '[') {
      pos_++;
      out.type = Value::Type::Array;
      if (consume(']')) return true;
      while (true) {
        Value v;
        if (!parseValue(v, depth + 1)) return false;
        out.array.push_back(std::move(v));
        if (consume(',')) continue;
        return consume(']');
      }
    }
    if (c == '"') {
      out.type = Value::Type::String;
      return parseString(out.string);
    }
    if (s_.substr(pos_, 4) == "true") {
      pos_ += 4; out.type = Value::Type::Bool; out.boolean = true;
      return true;
    }
    if (s_.substr(pos_, 5) == "false") {
      pos_ += 5; out.type = Value::Type::Bool; out.boolean = false;
      return true;
    }
    if (s_.substr(pos_, 4) == "null") {
      pos_ += 4; out.type = Value::Type::Null;
      return true;
    }
    // Number: bounded window for strtod.
    std::size_t start = pos_;
    if (pos_ < s_.size() && s_[pos_] == '-') pos_++;
    bool anyDigit = false;
    while (pos_ < s_.size() &&
           ((s_[pos_] >= '0' && s_[pos_] <= '9') || s_[pos_] == '.' ||
            s_[pos_] == 'e' || s_[pos_] == 'E' || s_[pos_] == '+' ||
            s_[pos_] == '-')) {
      if (s_[pos_] >= '0' && s_[pos_] <= '9') anyDigit = true;
      pos_++;
      if (pos_ - start > 64) return false;
    }
    if (!anyDigit) return false;
    std::string tmp(s_.substr(start, pos_ - start));
    char* end = nullptr;
    double v = std::strtod(tmp.c_str(), &end);
    if (end != tmp.c_str() + tmp.size() || !std::isfinite(v)) return false;
    out.type = Value::Type::Number;
    out.number = v;
    return true;
  }
  bool parseString(std::string& out) {
    skipWs();
    if (pos_ >= s_.size() || s_[pos_] != '"') return false;
    pos_++;
    out.clear();
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20) return false;
      if (c == '\\') {
        if (pos_ >= s_.size()) return false;
        char e = s_[pos_++];
        switch (e) {
          case '"': out += '"'; break;
          case '\\': out += '\\'; break;
          case '/': out += '/'; break;
          case 'b': out += '\b'; break;
          case 'f': out += '\f'; break;
          case 'n': out += '\n'; break;
          case 'r': out += '\r'; break;
          case 't': out += '\t'; break;
          case 'u': {
            if (pos_ + 4 > s_.size()) return false;
            unsigned cp = 0;
            for (int i = 0; i < 4; i++) {
              char h = s_[pos_++];
              cp <<= 4;
              if (h >= '0' && h <= '9') cp += unsigned(h - '0');
              else if (h >= 'a' && h <= 'f') cp += unsigned(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') cp += unsigned(h - 'A' + 10);
              else return false;
            }
            // Surrogate pairs: combine when a low surrogate follows.
            if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= s_.size() &&
                s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
              unsigned lo = 0;
              bool okHex = true;
              for (int i = 0; i < 4; i++) {
                char h = s_[pos_ + 2 + i];
                lo <<= 4;
                if (h >= '0' && h <= '9') lo += unsigned(h - '0');
                else if (h >= 'a' && h <= 'f') lo += unsigned(h - 'a' + 10);
                else if (h >= 'A' && h <= 'F') lo += unsigned(h - 'A' + 10);
                else okHex = false;
              }
              if (okHex && lo >= 0xDC00 && lo <= 0xDFFF) {
                pos_ += 6;
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
              }
            }
            if (cp < 0x80) {
              out += char(cp);
            } else if (cp < 0x800) {
              out += char(0xC0 | (cp >> 6));
              out += char(0x80 | (cp & 0x3F));
            } else if (cp < 0x10000) {
              out += char(0xE0 | (cp >> 12));
              out += char(0x80 | ((cp >> 6) & 0x3F));
              out += char(0x80 | (cp & 0x3F));
            } else {
              out += char(0xF0 | (cp >> 18));
              out += char(0x80 | ((cp >> 12) & 0x3F));
              out += char(0x80 | ((cp >> 6) & 0x3F));
              out += char(0x80 | (cp & 0x3F));
            }
            break;
          }
          default: return false;
        }
      } else {
        out += c;
      }
      if (out.size() > kMaxStringBytes) return false;
    }
    return false;  // unterminated
  }
};

inline bool parse(std::string_view text, Value& out) {
  return Parser(text).parse(out);
}

// JSON string escaping for save payloads / HUD transport.
inline std::string escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

}  // namespace gv::runtime::json

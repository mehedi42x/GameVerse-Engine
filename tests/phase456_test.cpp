#include "gv/sandbox.hpp"
#include "gv/visual_ir.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
// Always-on check: assert() is compiled out under NDEBUG (Release), which
// would silently drop side effects inside assert(...) and skip the test.
// GV_CHECK always evaluates its condition exactly once and aborts on failure.
#define GV_CHECK(cond)                                                     \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, \
                   #cond);                                                 \
      std::abort();                                                        \
    }                                                                      \
  } while (0)

#include <string>
using namespace gv;
static sandbox::ModuleDescriptor good() {
  sandbox::ModuleDescriptor m;
  m.format = "wasm"; m.abi_version = sdk::kAbiVersion; m.sdk_version = 1;
  m.declared_capabilities = sdk::Capability::Message | sdk::Capability::Score;
  m.memory_bytes = 1 << 20; m.stack_bytes = 32 << 10; m.module_bytes = 100000;
  m.imports = {{"gv", "message"}, {"gv", "add_score"}};
  m.exports = {"gv_on_start", "gv_on_collect"};
  return m;
}
int main() {
  GV_CHECK(sandbox::validateModule(good()).ok);
  { auto m = good(); m.format = "so"; GV_CHECK(!sandbox::validateModule(m).ok); }
  { auto m = good(); m.imports.push_back({"wasi_snapshot_preview1", "fd_write"});
    GV_CHECK(!sandbox::validateModule(m).ok); }
  { auto m = good(); m.imports.push_back({"gv", "economy_spend_gcoin"});
    GV_CHECK(!sandbox::validateModule(m).ok); }  // undeclared capability
  { auto m = good(); m.memory_bytes = 64u << 20; GV_CHECK(!sandbox::validateModule(m).ok); }
  { auto m = good(); m.exports.clear(); GV_CHECK(!sandbox::validateModule(m).ok); }
  sandbox::Fuel fuel(3); GV_CHECK(fuel.consume(2) && fuel.consume(1) && !fuel.consume(1));
  sandbox::MemoryBudget mem(100); GV_CHECK(mem.allocate(60) && !mem.allocate(60));
  mem.release(60); GV_CHECK(mem.allocate(60));

  // Visual graph: on_collect -> add_score 10 -> branch score>=50 ? win : message
  visual::Graph g;
  g.nodes = {{"e", visual::NodeType::OnCollect}, {"a", visual::NodeType::AddScore, 10},
             {"b", visual::NodeType::BranchScoreAtLeast, 50}, {"w", visual::NodeType::Win},
             {"m", visual::NodeType::Message, 0, "Keep going"}};
  g.edges = {{"e", "a"}, {"a", "b"}, {"b", "w", "true"}, {"b", "m", "false"}};
  auto c = visual::compile(g);
  GV_CHECK(c.ok);
  int score = 40; std::string last;
  visual::Host host{[&] { return score; }, [&](const visual::Instr& i) {
    if (i.op == "add_score") score += i.value; last = i.op; }};
  GV_CHECK(visual::run(c.program, "gv_on_collect", host));
  GV_CHECK(score == 50 && last == "win");
  score = 0; GV_CHECK(visual::run(c.program, "gv_on_collect", host));
  GV_CHECK(last == "message");
  GV_CHECK(!visual::run(c.program, "gv_on_collect", host, 1));  // fuel exhaustion = safe fail
  { visual::Graph bad = g; bad.edges.push_back({"a", "a"});
    GV_CHECK(!visual::compile(bad).ok); }  // duplicate next / cycle rejected
  { visual::Graph bad; bad.nodes = {{"a", visual::NodeType::AddScore, 1}};
    GV_CHECK(!visual::compile(bad).ok); }  // no event
  return 0;
}

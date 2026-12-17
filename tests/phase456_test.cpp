#include "gv/sandbox.hpp"
#include "gv/visual_ir.hpp"
#include <cassert>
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
  assert(sandbox::validateModule(good()).ok);
  { auto m = good(); m.format = "so"; assert(!sandbox::validateModule(m).ok); }
  { auto m = good(); m.imports.push_back({"wasi_snapshot_preview1", "fd_write"});
    assert(!sandbox::validateModule(m).ok); }
  { auto m = good(); m.imports.push_back({"gv", "economy_spend_gcoin"});
    assert(!sandbox::validateModule(m).ok); }  // undeclared capability
  { auto m = good(); m.memory_bytes = 64u << 20; assert(!sandbox::validateModule(m).ok); }
  { auto m = good(); m.exports.clear(); assert(!sandbox::validateModule(m).ok); }
  sandbox::Fuel fuel(3); assert(fuel.consume(2) && fuel.consume(1) && !fuel.consume(1));
  sandbox::MemoryBudget mem(100); assert(mem.allocate(60) && !mem.allocate(60));
  mem.release(60); assert(mem.allocate(60));

  // Visual graph: on_collect -> add_score 10 -> branch score>=50 ? win : message
  visual::Graph g;
  g.nodes = {{"e", visual::NodeType::OnCollect}, {"a", visual::NodeType::AddScore, 10},
             {"b", visual::NodeType::BranchScoreAtLeast, 50}, {"w", visual::NodeType::Win},
             {"m", visual::NodeType::Message, 0, "Keep going"}};
  g.edges = {{"e", "a"}, {"a", "b"}, {"b", "w", "true"}, {"b", "m", "false"}};
  auto c = visual::compile(g);
  assert(c.ok);
  int score = 40; std::string last;
  visual::Host host{[&] { return score; }, [&](const visual::Instr& i) {
    if (i.op == "add_score") score += i.value; last = i.op; }};
  assert(visual::run(c.program, "gv_on_collect", host));
  assert(score == 50 && last == "win");
  score = 0; assert(visual::run(c.program, "gv_on_collect", host));
  assert(last == "message");
  assert(!visual::run(c.program, "gv_on_collect", host, 1));  // fuel exhaustion = safe fail
  { visual::Graph bad = g; bad.edges.push_back({"a", "a"});
    assert(!visual::compile(bad).ok); }  // duplicate next / cycle rejected
  { visual::Graph bad; bad.nodes = {{"a", visual::NodeType::AddScore, 1}};
    assert(!visual::compile(bad).ok); }  // no event
  return 0;
}

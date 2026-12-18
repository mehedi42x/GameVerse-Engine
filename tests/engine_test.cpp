#include "gv/engine.hpp"
#include "gv/renderer.hpp"
#include "gv/physics.hpp"
#include "gv/scene_loader.hpp"
#include "gv/systems.hpp"
#include "gv/quality.hpp"
#include <string>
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

int main(){gv::Engine e;auto a=e.scene.registry.create();GV_CHECK(e.scene.registry.alive(a));e.tick(1.f/60,{0,1,true});GV_CHECK(e.player.pos.z>0);for(int i=0;i<120;i++)e.tick(1.f/60,{});GV_CHECK(e.player.grounded&&e.player.pos.y==0);
 // renderer software
 gv::SoftwareRenderer r(64,36);r.beginFrame();r.drawBox({{0,0,0},{4,4,1},{255,0,0,255}});r.drawBox({{100,0,0},{1,1,1},{0,255,0,255}});auto st=r.endFrame();GV_CHECK(st.drawCalls==1&&st.culled==1&&r.pixel(32,18).r==255);
 // scene loader
 std::string js=R"({"format":"3d","version":4,"spawn":{"x":1,"y":2,"z":3},"voidY":-10,"platforms":[{"x":0,"y":-0.5,"z":0,"sx":20,"sy":1,"sz":20}],"objects":[{"type":"tree","x":2,"y":1,"z":2,"sx":1,"sy":2,"sz":1},{"type":"coin","x":0,"y":1,"z":0,"solid":false}]})";
 auto sc=gv::SceneLoader::load(js);GV_CHECK(sc.ok&&sc.spawn.x==1&&sc.platforms.size()==1&&sc.objects.size()==2&&sc.objects[0].type=="tree"&&!sc.objects[1].solid);
 // physics AABB wall + ground
 auto solids=gv::SceneLoader::solids(sc);solids.push_back(gv::boxAABB({3,1,3},{1,2,1}));
 gv::Character c;c.pos={1,2,3};for(int i=0;i<120;i++)gv::CharacterController::step(c,{1,0,0},true,false,1.f/60,solids);
 GV_CHECK(c.pos.x<2.7f&&c.grounded);
 gv::Character j;j.pos={0,0,0};j.grounded=true;float peak=0;gv::CharacterController::step(j,{0,0,0},false,true,1.f/60,solids);
 for(int i=0;i<120;i++){gv::CharacterController::step(j,{0,0,0},false,false,1.f/60,solids);peak=std::max(peak,j.pos.y);}
 GV_CHECK(peak>1.0f&&peak<1.35f);
 // animation/camera/input/audio/assets/profiler
 gv::Animation an;an.update(6,true,0);GV_CHECK(an.state()==gv::AnimState::Run);an.update(0,false,1);GV_CHECK(an.state()==gv::AnimState::Jump);an.update(0,true,0,true);GV_CHECK(an.state()==gv::AnimState::Sit);
 gv::OrbitCamera cam;cam.setZoomPercent(100);GV_CHECK(cam.distance==5.f);cam.setZoomPercent(200);GV_CHECK(cam.distance==2.5f);
 gv::NullAudio au;au.play("x",1);GV_CHECK(au.played==1);
 gv::AssetManager am(1000);GV_CHECK(am.acquire("m","model",600));GV_CHECK(!am.acquire("big","model",600));am.release("m");GV_CHECK(am.acquire("big","model",600));
 gv::Profiler pr;{gv::Profiler::Scope s2(pr,"frame");}GV_CHECK(pr.samples("frame")==1);
 gv::LodSelector lod;GV_CHECK(lod.update(10)==0);GV_CHECK(lod.update(50)==1);GV_CHECK(lod.update(42)==1);GV_CHECK(lod.update(30)==0);
 GV_CHECK(gv::visible({0,0,0},{0,0,1},{0,0,10},1,100));GV_CHECK(!gv::visible({0,0,0},{0,0,1},{0,0,-10},1,100));GV_CHECK(!gv::visible({0,0,0},{0,0,1},{0,0,200},1,100));
 gv::Batcher b;b.add(1,10);b.add(1,11);b.add(2,12);GV_CHECK(b.drawCalls()==2&&b.items()==3);
 gv::ParticlePool pp(4);pp.spawn({0,0,0},{1,0,0},1);pp.update(0.5f);GV_CHECK(pp.alive()==1&&pp.pool[0].pos.x==0.5f);
 return 0;}

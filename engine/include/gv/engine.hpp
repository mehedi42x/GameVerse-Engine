#pragma once
#include "gv/math.hpp"
#include "gv/ecs.hpp"
namespace gv{
struct Camera{Vec3 pos{0,3,6};float yaw=0,pitch=0,fov=60;};
struct Input{float moveX=0,moveZ=0;bool jump=false;};
struct Body{Vec3 pos,vel;bool grounded=true;};
class Physics{public:static void step(Body&,float dt);};
class Scene{public:Registry registry;Camera camera;};
class Engine{public:Scene scene;void tick(float dt,const Input&);Body player;};
}

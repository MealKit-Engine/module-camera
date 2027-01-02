// Unit tests of the camera module, built into the engine's mealkit_tests (engine repo builds only; docs/ENGINE_MODULES.md "Tests").
//   mealkit_tests --only camera
#include <limits>
#include <atomic>

#include "mealkit/core/SystemRegistry.h"
#include "mealkit/core/Composition.h"
#include "mealkit/core/DetMath.h"
#include "mealkit/core/Hash.h"
#include "mealkit/core/Log.h"
#include "mealkit/core/Memory.h"
#include "mealkit/core/Random.h"
#if MEALKIT_TEST_FRONT // front end (bug reports, audio): not in the Linux/macOS headless build
#include "mealkit/platform/ProcessPool.h"
#include <chrono>
#include <thread>
#endif
#include "mealkit/core/Zip.h"
#include "mealkit/jobs/Jobs.h"
#include "mealkit/core/Clock.h"
#include "mealkit/platform/Socket.h"
#include "mealkit/core/Reflect.h"
#include "mealkit/core/TextFormat.h"
#include "mealkit/platform/Input.h"
#include "mealkit/platform/Pack.h"
#include "mealkit/platform/Paths.h"
#include "mealkit/scene/Scene.h"
#include "mealkit/scene/SceneParts.h"
#if MEALKIT_TEST_UI
#include "mealkit/asset/Cutscene.h"
#include "mealkit/camera/Brain.h"
#endif

#include "TestRegistry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

using namespace mealkit;

namespace {

#if MEALKIT_TEST_UI

// G14: a Rail camera whose rail names one `path` object runs along that (smooth) path
TEST_CASE(camera, brain_rail_path) {
    scene::Scene s;
    scene::Entity& track = s.add(scene::kTypePath, "Track");
    track.fields = {{"points", "0 5 0; 5 5 2; 10 5 0"}, {"smooth", "true"}, {"smoothSteps", "8"}};
    scene::Entity& rail = s.add(scene::kTypeVirtualCamera, "rail");
    rail.fields = scene::defaultFields(*scene::findType(scene::kTypeVirtualCamera, nullptr));
    rail.fields.emplace_back("body", "Rail");
    rail.fields.emplace_back("rail", "Track");
    camera::Brain brain;
    brain.load(s);
    camera::BrainInput in;
    in.dt = 0.1f;
    in.hasTarget = true;
    in.target = {5.0f, 0.0f, 0.0f};
    brain.update(in);
    const Vec3 at = brain.pose().position;
    TEST_CHECK(brain.currentName() == "rail" && std::fabs(at.y - 5.0f) < 1e-4f && at.x > 3.0f && at.x < 7.0f && at.z > 0.5f);
    in.target = {-20.0f, 0.0f, 0.0f}; // far past the start: the closest point is the first one
    brain.update(in);
    TEST_CHECK(length(brain.pose().position - Vec3{0.0f, 5.0f, 0.0f}) < 1e-3f);
}
#endif

#if MEALKIT_TEST_UI

TEST_CASE(camera, brain) {
    TEST_CHECK(dot(rotate(camera::lookRotation({1, 2, 3}), Vec3{0, 0, 1}), normalize(Vec3{1, 2, 3})) > 0.9999f);
    TEST_CHECK(dot(rotate(camera::lookRotation({0, -1, 0}), Vec3{0, 0, 1}), Vec3{0, -1, 0}) > 0.9999f);
    scene::Scene s;
    scene::Entity& a = s.add(scene::kTypeVirtualCamera, "follow");
    a.fields = scene::defaultFields(*scene::findType(scene::kTypeVirtualCamera, nullptr));
    scene::Entity& b = s.add(scene::kTypeVirtualCamera, "overview");
    b.position = {0, 10, -10};
    b.fields = {{"body", "Fixed"}, {"priority", "20"}, {"active", "false"}, {"blendSeconds", "1"}, {"ease", "Linear"}};
    camera::Brain brain;
    brain.load(s);
    camera::BrainInput in;
    in.dt = 0.1f;
    in.hasTarget = true;
    in.target = {2, 0, 3};
    brain.update(in);
    const Vec3 focus = in.target + Vec3{0, 0.8f, 0};
    TEST_CHECK(brain.currentName() == "follow" && std::fabs(length(brain.pose().position - focus) - 18.0f) < 1e-3f);
    TEST_CHECK(dot(brain.pose().forward(), normalize(focus - brain.pose().position)) > 0.9999f);
    // Spring arm: a wall halfway pulls the camera in (margin 0.3 m)
    in.ray = [](Vec3, Vec3, f32& fraction) { return fraction = 0.5f, true; };
    brain.update(in);
    TEST_CHECK(std::fabs(length(brain.pose().position - focus) - (18.3f * 0.5f - 0.3f)) < 1e-3f);
    in.ray = nullptr;
    // Higher priority takes over with a 1 s linear blend; game code only switches active
    TEST_CHECK(brain.setActive("overview", true) && !brain.setActive("nothing", true));
    brain.update(in);
    TEST_CHECK(brain.currentName() == "overview" && length(brain.pose().position - b.position) > 1.0f);
    for (int i = 0; i < 10; ++i) brain.update(in);
    TEST_CHECK(length(brain.pose().position - b.position) < 1e-4f);
    // Lower its priority: back to the follow camera; none active: the fallback (first person here)
    brain.setPriority("overview", 0);
    brain.update(in);
    TEST_CHECK(brain.currentName() == "follow");
    brain.setActive("follow", false);
    brain.setActive("overview", false);
    scene::VirtualCameraFields first;
    first.body = scene::CameraBody::FirstPerson;
    first.blendSeconds = 0.0f;
    brain.setFallback(first);
    brain.update(in);
    TEST_CHECK(brain.currentName().empty() && length(brain.pose().position - focus) < 1e-4f);
    // Shake is added on top
    in.shake = {0, 0.5f, 0};
    brain.update(in);
    TEST_CHECK(std::fabs(brain.pose().position.y - focus.y - 0.5f) < 1e-4f);
}

// A wall right behind the target: the arm has no room, and without the lift the eye would sit at the follow point, inside the character
TEST_CASE(camera, brain_wall_behind) {
    camera::Brain brain;
    brain.load(scene::Scene{});
    scene::VirtualCameraFields follow;
    follow.yaw = 0.0f;
    follow.pitch = 15.0f;
    follow.distance = 5.0f;
    follow.closeDistance = 1.2f;
    follow.closeRise = 1.1f;
    follow.closePitch = 45.0f;
    brain.setFallback(follow);
    camera::BrainInput in;
    in.dt = 0.1f;
    in.hasTarget = true;
    const Vec3 focus{0.0f, follow.height, 0.0f};
    // The wall is 0.4 m from the follow point along any ray that isn't straight up; no ceiling
    in.ray = [](Vec3 from, Vec3 to, f32& fraction) {
        const Vec3 d = to - from;
        if (std::fabs(d.x) < 1e-4f && std::fabs(d.z) < 1e-4f) return false;
        return fraction = 0.4f / length(d), true;
    };
    brain.update(in);
    const Vec3 eye = brain.pose().position;
    const f32 arm = 0.4f - follow.collisionRadius, pressed = 1.0f - arm / 1.2f, lift = 1.1f * pressed;
    const f32 up = std::sin(15.0f * 3.14159265f / 180.0f);
    TEST_CHECK(std::fabs(eye.y - (focus.y + arm * up + lift)) < 1e-3f);
    TEST_CHECK(eye.y - focus.y > 0.5f); // over the head of a 1.8 m character (0.1 m above the follow point)
    // Tipped down toward the head, from 15 degrees part of the way to 45
    TEST_CHECK(std::fabs(brain.pose().forward().y + std::sin((15.0f + 30.0f * pressed) * 3.14159265f / 180.0f)) < 1e-3f);
    // A ceiling 0.5 m above the eye holds the lift at that height less the margin
    in.ray = [](Vec3 from, Vec3 to, f32& fraction) {
        const Vec3 d = to - from;
        const bool straightUp = std::fabs(d.x) < 1e-4f && std::fabs(d.z) < 1e-4f;
        return fraction = (straightUp ? 0.5f : 0.4f) / length(d), true;
    };
    brain.update(in);
    TEST_CHECK(std::fabs(brain.pose().position.y - (focus.y + arm * up + 0.5f - follow.collisionRadius)) < 1e-3f);
    // No wall: the arm as before
    in.ray = nullptr;
    brain.update(in);
    TEST_CHECK(std::fabs(length(brain.pose().position - focus) - 5.0f) < 1e-3f && std::fabs(brain.pose().forward().y + up) < 1e-3f);
    // closeDistance 0 switches the lift off
    follow.closeDistance = 0.0f;
    brain.setFallback(follow);
    in.ray = [](Vec3 from, Vec3 to, f32& fraction) { return fraction = 0.4f / length(to - from), true; };
    brain.update(in);
    TEST_CHECK(std::fabs(length(brain.pose().position - focus) - arm) < 1e-3f);
}

// A cutscene without a camera of its own: the game's camera goes on, and the frame carries what is on its timeline
TEST_CASE(camera, cutscene_without_camera) {
    asset::Cutscenes cutscenes;
    std::vector<std::string> errs;
    TEST_CHECK(cutscenes.parse("@format cutscene 2\nhidePlayers true\nobject Gate\n  hide 0\nsubtitle 0 0.5 hi\n", "a.cutscene", "a", errs) && errs.empty());
    camera::Brain brain;
    brain.load(scene::Scene{});
    TEST_CHECK(!brain.stage() && !brain.hidesPlayers());
    camera::BrainInput in;
    in.dt = 0.1f;
    brain.update(in);
    const Vec3 before = brain.pose().position;
    TEST_CHECK(brain.playCutscene(cutscenes, "a") && brain.cutscenePlaying() && !brain.cutsceneMovesCamera() && brain.hidesPlayers());
    brain.update(in);
    TEST_CHECK(length(brain.pose().position - before) < 1e-4f && brain.stage() && brain.stage()->stage->find("Gate"));
    const u32 serial = brain.stage() ? brain.stage()->serial : 0;
    for (int i = 0; i < 6; ++i) brain.update(in);
    TEST_CHECK(!brain.cutscenePlaying() && !brain.stage() && !brain.hidesPlayers());
    TEST_CHECK(brain.playCutscene(cutscenes, "a") && brain.stage() && brain.stage()->serial != serial);
}
#endif

} // namespace

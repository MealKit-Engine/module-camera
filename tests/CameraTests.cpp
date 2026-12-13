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
#endif

} // namespace

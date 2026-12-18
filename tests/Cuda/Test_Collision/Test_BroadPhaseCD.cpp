#include "gtest/gtest.h"
#include "Collision/CollisionDetectionBroadPhase.h"

using namespace dyno;

TEST(BroadPhaseCollisionDetection, doCollision)
{
	std::vector<AABB> h_aabb_arr;
	h_aabb_arr.resize(3);

	h_aabb_arr[0].v0 = Vec3f(0.101f, 0.101f, 0.101f);
	h_aabb_arr[0].v1 = Vec3f(0.102f, 0.102f, 0.102f);

	h_aabb_arr[1].v0 = Vec3f(0.251f, 0.251f, 0.251f);
	h_aabb_arr[1].v1 = Vec3f(0.252f, 0.252f, 0.252f);

	h_aabb_arr[2].v0 = Vec3f(0.951f, 0.951f, 0.951f);
	h_aabb_arr[2].v1 = Vec3f(0.952f, 0.952f, 0.952f);


	std::vector<AABB> h_aabb_arr2;
	h_aabb_arr2.resize(1);

	h_aabb_arr2[0].v0 = Vec3f(0.1f, 0.1f, 0.1f);
	h_aabb_arr2[0].v1 = Vec3f(0.2f, 0.2f, 0.2f);

// 	h_aabb_arr2[1].v0 = Vec3f(0.25f, 0.25f, 0.25f);
// 	h_aabb_arr2[1].v1 = Vec3f(0.3f, 0.3f, 0.4f);

	CollisionDetectionBroadPhase<DataType3f> collisionModule;
	collisionModule.inSource()->assign(h_aabb_arr);
	collisionModule.inTarget()->assign(h_aabb_arr);


	collisionModule.update();
}

TEST(BroadPhaseCollisionDetection, singlePair)
{
	AABB source;
	source.v0 = Vec3f(0.1f, 0.1f, 0.1f);
	source.v1 = Vec3f(0.2f, 0.2f, 0.2f);

	AABB target;
	target.v0 = Vec3f(0.15f, 0.15f, 0.15f);
	target.v1 = Vec3f(0.25f, 0.25f, 0.25f);

	CollisionDetectionBroadPhase<DataType3f> collisionModule;
	collisionModule.inSource()->assign(std::vector<AABB>{source});
	collisionModule.inTarget()->assign(std::vector<AABB>{target});
	collisionModule.update();

	CArrayList<int> contacts;
	contacts.assign(collisionModule.outContactList()->getData());

	ASSERT_EQ(contacts.size(), 1);
	ASSERT_EQ(contacts[0].size(), 1);
	EXPECT_EQ(contacts[0][0], 0);
}

TEST(BroadPhaseCollisionDetection, preservesOriginalIdsAfterMortonSort)
{
	AABB source;
	source.v0 = Vec3f(0.8f, 0.8f, 0.8f);
	source.v1 = Vec3f(0.81f, 0.81f, 0.81f);

	std::vector<AABB> targets(3);
	targets[0].v0 = Vec3f(0.1f, 0.1f, 0.1f);
	targets[0].v1 = Vec3f(0.11f, 0.11f, 0.11f);
	targets[1] = source;
	targets[2].v0 = Vec3f(0.4f, 0.4f, 0.4f);
	targets[2].v1 = Vec3f(0.41f, 0.41f, 0.41f);

	CollisionDetectionBroadPhase<DataType3f> collisionModule;
	collisionModule.inSource()->assign(std::vector<AABB>{source});
	collisionModule.inTarget()->assign(targets);
	collisionModule.update();

	CArrayList<int> contacts;
	contacts.assign(collisionModule.outContactList()->getData());

	ASSERT_EQ(contacts.size(), 1);
	ASSERT_EQ(contacts[0].size(), 1);
	EXPECT_EQ(contacts[0][0], 1);
}
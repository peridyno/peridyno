#include "gtest/gtest.h"

#include "Topology/LinearBVH.h"

using namespace dyno;

using AABB = TAlignedBox3D<float>;

TEST(BVH, construct)
{
	std::vector<AABB> hAABBs;
	hAABBs.push_back(AABB(Vec3f(0), Vec3f(0.5)));
	hAABBs.push_back(AABB(Vec3f(0.5), Vec3f(1.0)));

	DArray<AABB> dAABBs;
	dAABBs.assign(hAABBs);

	LinearBVH<DataType3f> lbvh;
	lbvh.construct(dAABBs);

	CArray<AABB> hSortedAABBs;
	hSortedAABBs.assign(lbvh.getSortedAABBs());

	AABB root = hSortedAABBs[0];

	EXPECT_EQ((root.length(0) - 1.0f) < EPSILON, true);
}

TEST(BVH, constructSingleObject)
{
	std::vector<AABB> hAABBs;
	hAABBs.push_back(AABB(Vec3f(0), Vec3f(0.25f)));

	DArray<AABB> dAABBs;
	dAABBs.assign(hAABBs);

	LinearBVH<DataType3f> lbvh;
	lbvh.construct(dAABBs);

	CArray<AABB> hSortedAABBs;
	hSortedAABBs.assign(lbvh.getSortedAABBs());

	ASSERT_EQ(hSortedAABBs.size(), 1);
	EXPECT_EQ((hSortedAABBs[0].length(0) - 0.25f) < EPSILON, true);
}

TEST(BVH, constructEmpty)
{
	std::vector<AABB> hAABBs;
	hAABBs.push_back(AABB(Vec3f(0), Vec3f(0.25f)));

	DArray<AABB> dAABBs;
	dAABBs.assign(hAABBs);

	LinearBVH<DataType3f> lbvh;
	lbvh.construct(dAABBs);

	dAABBs.clear();
	lbvh.construct(dAABBs);

	EXPECT_EQ(lbvh.getSortedAABBs().size(), 0);
}

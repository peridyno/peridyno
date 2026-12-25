#include "ResourceManager.h"

#include "Platform.h"

namespace dyno
{
	std::unordered_map<void*, size_t> ResourceManager::resources;

	void ResourceManager::malloc(void** devPtr, size_t size)
	{
		cuSafeCall(cudaMalloc(devPtr, size));

		resources[*devPtr] = size;
	}

	void ResourceManager::mallocPitch(void** devPtr, size_t* pitch, size_t width, size_t height)
	{
		cuSafeCall(cudaMallocPitch(devPtr, pitch, width, height));

		resources[*devPtr] = *pitch * height;
	}

	void ResourceManager::free(void* devPtr)
	{
		cuSafeCall(cudaFree(devPtr));

		resources.erase(devPtr);
	}

	void ResourceManager::freeAll()
	{
		for (auto iter = resources.begin();	iter != resources.end(); )
		{
			void* ptr = iter->first;

			cudaError_t err = cudaFree(ptr);

			if (err == cudaSuccess)
			{
				iter = resources.erase(iter);
			}
			else
			{
				++iter;
			}
		}
	}

}
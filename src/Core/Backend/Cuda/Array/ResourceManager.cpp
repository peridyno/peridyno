#include "ResourceManager.h"

#include "Platform.h"

// namespace dyno
// {
	std::atomic<ResourceManager*> ResourceManager::pInstance;
	std::mutex ResourceManager::mMutex;

	//Thread-safe singleton mode
	ResourceManager* ResourceManager::instance()
	{
		ResourceManager* ins = pInstance.load(std::memory_order_acquire);
		if (!ins) {
			std::lock_guard<std::mutex> tLock(mMutex);
			ins = pInstance.load(std::memory_order_relaxed);
			if (!ins) {
				ins = new ResourceManager();
				pInstance.store(ins, std::memory_order_release);
			}
		}

		return ins;
	}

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

	void ResourceManager::memcpy(void* dst, const void* src, size_t count, enum cudaMemcpyKind kind)
	{
		cuSafeCall(cudaMemcpy(dst, src, count, kind));
	}

	void ResourceManager::memcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind)
	{
		cuSafeCall(cudaMemcpy2D(dst, dpitch, src, spitch, width, height, kind));
	}

	void ResourceManager::memset(void* devPtr, int value, size_t count)
	{
		cuSafeCall(cudaMemset(devPtr, value, count));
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

//}
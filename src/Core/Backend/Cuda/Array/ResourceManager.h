/**
 * Copyright 2026 Xiaowei He
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once
#include <unordered_map>
#include <atomic>
#include <mutex>

// namespace dyno
// {
	/**
	 * This class is mainly used for resources recovery
	 */
	class ResourceManager
	{
	public:
		static ResourceManager* instance();

		void malloc(void** devPtr, size_t size);
		void mallocPitch(void** devPtr, size_t* pitch, size_t width, size_t height);

		void memcpy(void* dst, const void* src, size_t count, enum cudaMemcpyKind kind);

		void memcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, enum cudaMemcpyKind kind);

		void memset(void* devPtr, int value, size_t count);

		void free(void* devPtr);

		void freeAll();

	private:
		ResourceManager() = default;
		~ResourceManager() = default;
		ResourceManager(const ResourceManager&) = delete;
		ResourceManager& operator=(const ResourceManager&) = delete;

	private:
		static std::atomic<ResourceManager*> pInstance;
		static std::mutex mMutex;

		std::unordered_map<void*, size_t> resources;
	};
//}
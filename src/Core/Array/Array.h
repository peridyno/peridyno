/**
 * Copyright 2021 Xiaowei He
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
#include "Platform.h"
#include <cassert>
#include <vector>
#include <iostream>
#include <cstring>
#include <memory>
#include <cmath>

/**
 * \class	Array
 * \brief	This class is designed to be elegant, so it can be directly transfered between CPU and GPU as parameters.
 * 
 * @par Change Log
 * | 2026-12-27 | Xiaowei He     | Repalce  std::vector<T> with raw data  |
 */

namespace dyno {

	template<typename T, DeviceType deviceType> class Array;

	template<typename T>
	class Array<T, DeviceType::CPU>
	{
	public:
		Array()
		{
		};

		Array(uint num)
		{
			resize(num);
		}

		~Array() {};

		void resize(uint n);

		/*!
		*	\brief	Clear all data to zero.
		*/
		void reset();

		void clear();

		inline const T*	begin() const { return mData; }
		inline T*	begin() { return mData; }

		inline const T* end() const { return mData + mTotalNum; }
		inline T* end() { return mData + mTotalNum; }

		DeviceType	deviceType() { return DeviceType::CPU; }

		inline T& operator [] (unsigned int id)
		{
			return mData[id];
		}

		inline const T& operator [] (unsigned int id) const
		{
			return mData[id];
		}

		inline uint size() const { return mTotalNum; }
		inline bool isCPU() const { return true; }
		inline bool isGPU() const { return false; }
		inline bool isEmpty() const { return mTotalNum == 0; }

		inline void pushBack(T ele);

		void assign(const T& val);
		void assign(uint num, const T& val);

	#ifndef NO_BACKEND
		void assign(const Array<T, DeviceType::GPU>& src);
	#endif

		void assign(const Array<T, DeviceType::CPU>& src);
		void assign(const std::vector<T>& src);

		friend std::ostream& operator<<(std::ostream &out, const Array<T, DeviceType::CPU>& cArray)
		{
			for (uint i = 0; i < cArray.size(); i++)
			{
				out << i << ": " << cArray[i] << std::endl;
			}

			return out;
		}

	private:
		T* mData = nullptr;
		uint mTotalNum = 0;
		uint mBufferNum = 0;
	};

	template<typename T>
	void Array<T, DeviceType::CPU>::pushBack(T ele)
	{
		if (mTotalNum + 1 > mBufferNum)
		{
			int exp = (int)std::ceil(std::log2(float(mTotalNum + 1)));

			int bound = (1 << exp);

			T* newData = new T[bound];

			if (mData != nullptr)
			{
				memcpy((void*)newData, (const void*)mData, mTotalNum * sizeof(T));
				delete[] mData;
			}

			mData = newData;
			mBufferNum = bound;
		}
		
		mData[mTotalNum++] = ele;
	}

	template<typename T>
	void Array<T, DeviceType::CPU>::resize(const uint n)
	{
		if (mTotalNum == n) return;

		if (n == 0) {
			clear();
			return;
		}

		int exp = (int)std::ceil(std::log2(float(n)));

		//int bound = (int)std::pow(2, exp);
		int bound = (1 << exp);

		if (n > mBufferNum || n <= mBufferNum / 2) {
			clear();

			mData = new T[bound];

			mTotalNum = n;
			mBufferNum = bound;
		}
		else
			mTotalNum = n;
	}

	template<typename T>
	void Array<T, DeviceType::CPU>::clear()
	{
		if (mData)
			delete[] mData;

		mData = nullptr;
		mTotalNum = 0;
		mBufferNum = 0;
	}

	template<typename T>
	void Array<T, DeviceType::CPU>::reset()
	{
		memset((void*)mData, 0, mTotalNum * sizeof(T));
	}

	template<typename T>
	void Array<T, DeviceType::CPU>::assign(const Array<T, DeviceType::CPU>& src)
	{
		if (mTotalNum != src.mTotalNum)
			this->resize(src.mTotalNum);

		memcpy((void*)this->begin(), (const void*)src.begin(), src.size() * sizeof(T));
	}

	template<typename T>
	void Array<T, DeviceType::CPU>::assign(const std::vector<T>& src)
	{
		if (this->size() != src.size())
			this->resize(src.size());

		memcpy((void*)mData, (const void*)src.begin(), src.size() * sizeof(T));	
	}

	template<typename T>
	void Array<T, DeviceType::CPU>::assign(const T& val)
	{
		std::fill(mData, mData + mTotalNum, val);
	}

	template<typename T>
	void Array<T, DeviceType::CPU>::assign(uint num, const T& val)
	{
		if (this->size() != num)
			this->resize(num);

		std::fill(mData, mData + mTotalNum, val);
	}

	template<typename T>
	using CArray = Array<T, DeviceType::CPU>;
}

#ifdef CUDA_BACKEND
	#include "Backend/Cuda/Array/Array.inl"
#endif

#ifdef VK_BACKEND
	#include "Backend/Vulkan/Array/Array.inl"
#endif
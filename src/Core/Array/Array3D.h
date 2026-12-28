#pragma once
#include "Platform.h"
#include <vector>

namespace dyno {
	template<typename T, DeviceType deviceType> class Array3D;

	template<typename T>
	class Array3D<T, DeviceType::CPU>
	{
	public:
		Array3D() {};

		Array3D(uint nx, uint ny, uint nz)
		{
			this->resize(nx, ny, nz);
		};

		/*!
		*	\brief	Should not release data here, call Release() explicitly.
		*/
		~Array3D() { };

		void resize(uint nx, uint ny, uint nz);

		void reset();

		void clear();

		inline const T* handle() const { return m_data; }
		inline T* handle() { return m_data; }

		inline const T* begin() const { return m_data; }
		inline T* begin() { return m_data; }

		inline const T* end() const { return m_data + m_nxy * m_nz; }
		inline T* end() { return m_data + m_nxy * m_nz; }

		inline uint nx() const { return m_nx; }
		inline uint ny() const { return m_ny; }
		inline uint nz() const { return m_nz; }

		inline T operator () (const uint i, const uint j, const uint k) const
		{
			return m_data[i + j * m_nx + k * m_nxy];
		}

		inline T& operator () (const uint i, const uint j, const uint k)
		{
			return m_data[i + j * m_nx + k * m_nxy];
		}

		inline size_t index(const uint i, const uint j, const uint k) const
		{
			return i + j * m_nx + k * m_nxy;
		}

		inline T operator [] (const uint id) const
		{
			return m_data[id];
		}

		inline T& operator [] (const uint id)
		{
			return m_data[id];
		}

		inline size_t size() const { return m_nxy * m_nz; }
		inline bool isCPU() const { return true; }
		inline bool isGPU() const { return false; }

		void assign(const T& val);
		void assign(uint nx, uint ny, uint nz, const T& val);

#ifndef NO_BACKEND
		void assign(const Array3D<T, DeviceType::GPU>& src);
#endif

		void assign(const Array3D<T, DeviceType::CPU>& src);

	private:
		T* m_data = nullptr;
		uint m_nx = 0;
		uint m_ny = 0;
		uint m_nz = 0;
		uint m_nxy = 0;
	};

	template<typename T>
	void Array3D<T, DeviceType::CPU>::resize(uint nx, uint ny, uint nz)
	{
		clear();

		m_nx = nx;	m_ny = ny;	m_nz = nz; m_nxy = nx * ny;

		m_data = new T[nx * ny * nz];
	}

	template<typename T>
	void Array3D<T, DeviceType::CPU>::reset()
	{
		std::fill(m_data, m_data + m_nxy * m_nz, 0);
	}

	template<typename T>
	void Array3D<T, DeviceType::CPU>::clear()
	{
		if(m_data != nullptr)
			delete[] m_data;

		m_data = nullptr;
		m_nx = 0;
		m_ny = 0;
		m_nz = 0;
	}

	template<typename T>
	void Array3D<T, DeviceType::CPU>::assign(uint nx, uint ny, uint nz, const T& val)
	{
		if (m_nx != nx || m_ny != ny || m_nz != nz) {
			this->resize(nx, ny, nz);
		}

		std::fill(m_data, m_data + m_nxy * m_nz, val);
	}

	template<typename T>
	void Array3D<T, DeviceType::CPU>::assign(const T& val)
	{
		std::fill(m_data, m_data + m_nxy * m_nz, val);
	}

	template<typename T>
	void Array3D<T, DeviceType::CPU>::assign(const Array3D<T, DeviceType::CPU>& src)
	{
		if (m_nx != src.size() || m_ny != src.size() || m_nz != src.size()) {
			this->resize(src.nx(), src.ny(), src.nz());
		}

		std::copy(src.begin(), src.end(), m_data);
	}

	template<typename T>
	using CArray3D = Array3D<T, DeviceType::CPU>;
}

#ifdef CUDA_BACKEND
#include "Backend/Cuda/Array/Array3D.inl"
#endif

#ifdef VK_BACKEND
#include "Backend/Vulkan/Array/Array3D.inl"
#endif
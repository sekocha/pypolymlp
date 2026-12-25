/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_PRODUCTS_CORE
#define __POLYMLP_PRODUCTS_CORE

#include <cstddef>

#include "polymlp_mlpcpp.h"


template <typename T>
inline T mul_fast(const T& a, const T& b) {
    return a * b;
}

template <typename Real>
inline std::complex<Real> mul_fast(
    const std::complex<Real>& a, const std::complex<Real>& b)
{
    return std::complex<Real>(
        a.real() * b.real() - a.imag() * b.imag(),
        a.real() * b.imag() + a.imag() * b.real()
    );
}

inline double prod_real(const dc& val1, const dc& val2) {
    return val1.real() * val2.real() - val1.imag() * val2.imag();
}


inline double compute_product_real(
    const int* __restrict p, size_t n, const dc* __restrict e)
{
    /*************************************************
    // Original code.
    const size_t n = prod.size();
    if (n == 2) return prod_real(element[prod[0]], element[prod[1]]);
    if (n == 1) return element[prod[0]].real();
    if (n == 0) return 1.0;

    dc val_p = element[prod[1]];
    for (size_t i = 2; i < n; ++i) val_p *= element[prod[i]];
    return prod_real(val_p, element[prod[0]]);
    **************************************************/
    switch (n) {
        case 2:
            return prod_real(e[p[0]], e[p[1]]);
        case 3:
            return prod_real(mul_fast(e[p[0]], e[p[1]]), e[p[2]]);
        case 4:
            return prod_real(mul_fast(e[p[0]], e[p[1]]),
                             mul_fast(e[p[2]], e[p[3]]));
        case 1:
            return e[p[0]].real();
        case 0:
            return 1.0;
        default: {
            dc val_p = mul_fast(e[p[0]], e[p[1]]);
            for (size_t i = 2; i + 1 < n; ++i) {
                val_p = mul_fast(val_p, e[p[i]]);
            }
            return prod_real(val_p, e[p[n - 1]]);
        }
    }
}

inline double compute_product_real(const vector1i& prod, const vector1dc& element) {
    return compute_product_real(prod.data(), prod.size(), element.data());
}

template <typename T>
inline T compute_product(const int* __restrict p, size_t n, const T* __restrict e) {
    switch (n) {
        case 1:
            return e[p[0]];
        case 2:
            return mul_fast(e[p[0]], e[p[1]]);
        case 3:
            return mul_fast(mul_fast(e[p[0]], e[p[1]]), e[p[2]]);
        case 4: {
            const T ab = mul_fast(e[p[0]], e[p[1]]);
            const T cd = mul_fast(e[p[2]], e[p[3]]);
            return mul_fast(ab, cd);
        }
        case 0:
            return T(1.0);
        default: {
            T v0 = mul_fast(e[p[0]], e[p[1]]);
            T v1 = mul_fast(e[p[2]], e[p[3]]);
            size_t i = 4;
            for (; i + 1 < n; i += 2) {
                v0 = mul_fast(v0, e[p[i]]);
                v1 = mul_fast(v1, e[p[i + 1]]);
            }
            T res = mul_fast(v0, v1);
            if (i < n) res = mul_fast(res, e[p[i]]);
            return res;
        }
    }
}

template <typename T>
inline T compute_product(const vector1i& prod, const std::vector<T>& element) {
    /*************************************************
    // Original code.

        const size_t n = prod.size();
        if (n == 1) return element[prod[0]];
        if (n == 0) return 1.0;

        T val_p = element[prod[0]];
        for (size_t i = 1; i < n; ++i) val_p *= element[prod[i]];
        return val_p;
    }
    ***************************************************/
    return compute_product<T>(prod.data(), prod.size(), element.data());
}

template <typename T>
void make_index_map(const std::set<T>& unique_ids, std::unordered_map<T, int>& map)
{
    int seq = 0;
    for (const auto& ids : unique_ids) {
        map[ids] = seq++;
    }
}

inline void make_index_map_vec1i(const std::set<vector1i>& unique_ids, MapFromVec& map)
{
    int seq = 0;
    for (const auto& ids : unique_ids) {
        map[ids] = seq++;
    }
}

inline void make_index_map_vec1i(
    const std::unordered_set<vector1i, HashVI>& unique_ids, MapFromVec& map)
{
    int seq = 0;
    for (const auto& ids : unique_ids) {
        map[ids] = seq++;
    }
}

#endif

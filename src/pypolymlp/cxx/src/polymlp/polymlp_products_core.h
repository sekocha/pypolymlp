/****************************************************************************

        Copyright (C) 2024 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_PRODUCTS_CORE
#define __POLYMLP_PRODUCTS_CORE

#include "polymlp_mlpcpp.h"


inline double prod_real(const dc& val1, const dc& val2){
    return val1.real() * val2.real() - val1.imag() * val2.imag();
}

inline double compute_product_real(const vector1i& prod, const vector1dc& element){
    const size_t n = prod.size();
    if (n == 4){
        const auto& e0 = element[prod[0]];
        const auto& e1 = element[prod[1]];
        const auto& e2 = element[prod[2]];
        const auto& e3 = element[prod[3]];
        return prod_real(e1 * e2 * e3, e0);
    }
    if (n == 3){
        const auto& e0 = element[prod[0]];
        const auto& e1 = element[prod[1]];
        const auto& e2 = element[prod[2]];
        return prod_real(e1 * e2, e0);
    }
    if (n == 2) return prod_real(element[prod[0]], element[prod[1]]);
    if (n == 1) return element[prod[0]].real();
    if (n == 0) return 1.0;

    dc val_p = element[prod[1]];
    for (size_t i = 2; i < n; ++i) val_p *= element[prod[i]];
    return prod_real(val_p, element[prod[0]]);
}


template<typename T>
inline T compute_product(const vector1i& prod, const std::vector<T>& element){

    const size_t n = prod.size();
    if (n == 0) return 1.0;
    if (n == 1) return element[prod[0]];

    T val_p = element[prod[0]];
    for (size_t i = 1; i < n; ++i) val_p *= element[prod[i]];
    return val_p;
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


#endif

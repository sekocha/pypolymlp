/****************************************************************************

        Copyright (C) 2024 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_PRODUCTS
#define __POLYMLP_PRODUCTS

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
    T val_p = element[prod[0]];
    for (size_t i = 1; i < n; ++i) val_p *= element[prod[i]];
    return val_p;
}


template<typename T>
void compute_products(
    const vector2i& map, const std::vector<T>& element, std::vector<T>& prod_vals
){
    const size_t m = map.size();
    prod_vals.resize(m);

    int idx(0);
    for (const auto& prod: map){
        prod_vals[idx] = compute_product<T>(prod, element);
        ++idx;
    }
}

//double compute_product_real(const vector1i& prod, const vector1dc& element);
void compute_products_real(
    const vector2i& map,
    const vector1dc& element,
    vector1d& prod_vals
);

// dc prod_real_and_complex(const double val1, const dc& val2);

#endif

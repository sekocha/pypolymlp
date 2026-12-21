/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#include "polymlp_products.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace {

using Arr2 = std::array<int, 2>;
using Arr3 = std::array<int, 3>;
using Arr4 = std::array<int, 4>;

struct SortedTerm {
    std::array<int, 8> ids;
    double coeff;
    int len;
};

template <typename T>
inline void sort_unique(std::vector<T>& vec) {
    std::sort(vec.begin(), vec.end());
    vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
}

template <typename T>
inline int find_sorted_index(const std::vector<T>& vec, const T& key) {
    return static_cast<int>(
        std::lower_bound(vec.begin(), vec.end(), key) - vec.begin());
}

template <size_t N>
vector2i arrays_to_vector2i(const std::vector<std::array<int, N>>& arrs) {
    vector2i out;
    out.reserve(arrs.size());
    for (const auto& a : arrs) {
        out.emplace_back(a.begin(), a.end());
    }
    return out;
}

inline void gather_prod(
    const vector1i& map, const vector1dc& tmp, Eigen::VectorXcd& prod)
{
    const Eigen::Index n = static_cast<Eigen::Index>(map.size());
    if (prod.size() != n) {
        prod.resize(n);
    }

    const int* __restrict m = map.data();
    const dc*  __restrict t = tmp.data();
    dc*        __restrict p = prod.data();

    for (Eigen::Index j = 0; j < n; ++j) {
        p[j] = t[m[j]];
    }
}

inline dc fast_sandwich(
    const SpMat& mat,
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j)
{
    const Eigen::Index outer_size = mat.outerSize();
    if (outer_size == 0 || mat.nonZeros() == 0) {
        return dc(0.0, 0.0);
    }
    if (!mat.isCompressed()) {
        return sandwich(mat, prod_i, prod_j);
    }

    const auto*   __restrict outer_ptr = mat.outerIndexPtr();
    const auto*   __restrict inner_ptr = mat.innerIndexPtr();
    const double* __restrict val_ptr   = mat.valuePtr();
    const dc*     __restrict pi        = prod_i.data();
    const dc*     __restrict pj        = prod_j.data();

    double sum_re = 0.0;
    double sum_im = 0.0;

    if (SpMat::IsRowMajor) {
        for (Eigen::Index r = 0; r < outer_size; ++r) {
            const auto start = outer_ptr[r];
            const auto end   = outer_ptr[r + 1];
            if (start == end) continue;

            double acc_re = 0.0;
            double acc_im = 0.0;
            for (auto k = start; k < end; ++k) {
                const double v = val_ptr[k];
                const dc& q = pj[inner_ptr[k]];
                acc_re += v * q.real();
                acc_im += v * q.imag();
            }
            const dc& p = pi[r];
            sum_re += p.real() * acc_re - p.imag() * acc_im;
            sum_im += p.real() * acc_im + p.imag() * acc_re;
        }
    } else {
        for (Eigen::Index c = 0; c < outer_size; ++c) {
            const auto start = outer_ptr[c];
            const auto end   = outer_ptr[c + 1];
            if (start == end) continue;

            double acc_re = 0.0;
            double acc_im = 0.0;
            for (auto k = start; k < end; ++k) {
                const double v = val_ptr[k];
                const dc& p = pi[inner_ptr[k]];
                acc_re += v * p.real();
                acc_im += v * p.imag();
            }
            const dc& q = pj[c];
            sum_re += acc_re * q.real() - acc_im * q.imag();
            sum_im += acc_re * q.imag() + acc_im * q.real();
        }
    }

    return dc(sum_re, sum_im);
}

} // namespace


ComputeProdSingleFeature::ComputeProdSingleFeature(){}
ComputeProdSingleFeature::ComputeProdSingleFeature(const SingleFeature& feature){

    coeff0 = 0.0;
    if (feature.terms.size() > 0)
        set_coeff_mats(feature);

}

ComputeProdSingleFeature::~ComputeProdSingleFeature(){}


void ComputeProdSingleFeature::set_coeff_mats(const SingleFeature& feature){

    const size_t n_terms = feature.terms.size();
    std::vector<SortedTerm> terms;
    terms.reserve(n_terms);

    std::vector<int>  u1, u2_i, u2_j, u3_j;
    std::vector<Arr2> u3_i, u4_i, u4_j, u5_j;
    std::vector<Arr3> u5_i, u6_i, u6_j, u7_j;
    std::vector<Arr4> u7_i, u8_i, u8_j;

    size_t counts[9] = {};

    for (const auto& feat : feature.terms) {
        const size_t sz = feat.nlmtp_ids.size();
        if (sz == 0) {
            coeff0 += feat.coeff;
            continue;
        }
        if (sz > 8) continue;

        SortedTerm t;
        t.coeff = feat.coeff;
        t.len = static_cast<int>(sz);
        for (size_t k = 0; k < sz; ++k) {
            t.ids[k] = feat.nlmtp_ids[k];
        }
        if (sz > 1) {
            std::sort(t.ids.begin(), t.ids.begin() + sz);
        }
        const auto& ids = t.ids;
        ++counts[sz];

        switch (sz) {
            case 1:
                u1.push_back(ids[0]);
                break;
            case 2:
                u2_i.push_back(ids[0]);
                u2_j.push_back(ids[1]);
                break;
            case 3:
                u3_i.push_back(Arr2{{ids[0], ids[1]}});
                u3_j.push_back(ids[2]);
                break;
            case 4:
                u4_i.push_back(Arr2{{ids[0], ids[1]}});
                u4_j.push_back(Arr2{{ids[2], ids[3]}});
                break;
            case 5:
                u5_i.push_back(Arr3{{ids[0], ids[1], ids[2]}});
                u5_j.push_back(Arr2{{ids[3], ids[4]}});
                break;
            case 6:
                u6_i.push_back(Arr3{{ids[0], ids[1], ids[2]}});
                u6_j.push_back(Arr3{{ids[3], ids[4], ids[5]}});
                break;
            case 7:
                u7_i.push_back(Arr4{{ids[0], ids[1], ids[2], ids[3]}});
                u7_j.push_back(Arr3{{ids[4], ids[5], ids[6]}});
                break;
            case 8:
                u8_i.push_back(Arr4{{ids[0], ids[1], ids[2], ids[3]}});
                u8_j.push_back(Arr4{{ids[4], ids[5], ids[6], ids[7]}});
                break;
        }
        terms.push_back(t);
    }

    sort_unique(u1);
    sort_unique(u2_i);
    sort_unique(u3_i);
    sort_unique(u4_i);
    sort_unique(u5_i);
    sort_unique(u6_i);
    sort_unique(u7_i);
    sort_unique(u8_i);

    sort_unique(u2_j);
    sort_unique(u3_j);
    sort_unique(u4_j);
    sort_unique(u5_j);
    sort_unique(u6_j);
    sort_unique(u7_j);
    sort_unique(u8_j);

    indices.combs1   = std::move(u1);
    indices.combs2_i = std::move(u2_i);
    indices.combs3_i = arrays_to_vector2i(u3_i);
    indices.combs4_i = arrays_to_vector2i(u4_i);
    indices.combs5_i = arrays_to_vector2i(u5_i);
    indices.combs6_i = arrays_to_vector2i(u6_i);
    indices.combs7_i = arrays_to_vector2i(u7_i);
    indices.combs8_i = arrays_to_vector2i(u8_i);

    indices.combs2_j = std::move(u2_j);
    indices.combs3_j = std::move(u3_j);
    indices.combs4_j = arrays_to_vector2i(u4_j);
    indices.combs5_j = arrays_to_vector2i(u5_j);
    indices.combs6_j = arrays_to_vector2i(u6_j);
    indices.combs7_j = arrays_to_vector2i(u7_j);
    indices.combs8_j = arrays_to_vector2i(u8_j);

    coeff1 = Eigen::VectorXd::Zero(indices.size1());

    std::vector<Triplet>
        triplets2, triplets3, triplets4, triplets5, triplets6, triplets7, triplets8;
    triplets2.reserve(counts[2]);
    triplets3.reserve(counts[3]);
    triplets4.reserve(counts[4]);
    triplets5.reserve(counts[5]);
    triplets6.reserve(counts[6]);
    triplets7.reserve(counts[7]);
    triplets8.reserve(counts[8]);

    for (const auto& t : terms) {
        const auto& ids = t.ids;
        int i, j;
        switch (t.len) {
            case 1:
                i = find_sorted_index(indices.combs1, ids[0]);
                coeff1[i] += t.coeff;
                break;
            case 2:
                i = find_sorted_index(indices.combs2_i, ids[0]);
                j = find_sorted_index(indices.combs2_j, ids[1]);
                triplets2.emplace_back(i, j, t.coeff);
                break;
            case 3:
                i = find_sorted_index(u3_i, Arr2{{ids[0], ids[1]}});
                j = find_sorted_index(indices.combs3_j, ids[2]);
                triplets3.emplace_back(i, j, t.coeff);
                break;
            case 4:
                i = find_sorted_index(u4_i, Arr2{{ids[0], ids[1]}});
                j = find_sorted_index(u4_j, Arr2{{ids[2], ids[3]}});
                triplets4.emplace_back(i, j, t.coeff);
                break;
            case 5:
                i = find_sorted_index(u5_i, Arr3{{ids[0], ids[1], ids[2]}});
                j = find_sorted_index(u5_j, Arr2{{ids[3], ids[4]}});
                triplets5.emplace_back(i, j, t.coeff);
                break;
            case 6:
                i = find_sorted_index(u6_i, Arr3{{ids[0], ids[1], ids[2]}});
                j = find_sorted_index(u6_j, Arr3{{ids[3], ids[4], ids[5]}});
                triplets6.emplace_back(i, j, t.coeff);
                break;
            case 7:
                i = find_sorted_index(u7_i, Arr4{{ids[0], ids[1], ids[2], ids[3]}});
                j = find_sorted_index(u7_j, Arr3{{ids[4], ids[5], ids[6]}});
                triplets7.emplace_back(i, j, t.coeff);
                break;
            case 8:
                i = find_sorted_index(u8_i, Arr4{{ids[0], ids[1], ids[2], ids[3]}});
                j = find_sorted_index(u8_j, Arr4{{ids[4], ids[5], ids[6], ids[7]}});
                triplets8.emplace_back(i, j, t.coeff);
                break;
        }
    }

    if (indices.size2() == 0)
        return;
    set_spmat_from_triplets(triplets2, indices.size2(), indices.size_j2(), coeff2);

    if (indices.size3() == 0)
        return;
    set_spmat_from_triplets(triplets3, indices.size3(), indices.size_j3(), coeff3);

    if (indices.size4() == 0)
        return;
    set_spmat_from_triplets(triplets4, indices.size4(), indices.size_j4(), coeff4);

    if (indices.size5() == 0)
        return;
    set_spmat_from_triplets(triplets5, indices.size5(), indices.size_j5(), coeff5);

    if (indices.size6() == 0)
        return;
    set_spmat_from_triplets(triplets6, indices.size6(), indices.size_j6(), coeff6);

    if (indices.size7() == 0)
        return;
    set_spmat_from_triplets(triplets7, indices.size7(), indices.size_j7(), coeff7);

    if (indices.size8() == 0)
        return;
    set_spmat_from_triplets(triplets8, indices.size8(), indices.size_j8(), coeff8);

}

void ComputeProdSingleFeature::set_spmat_from_triplets(
    const std::vector<Triplet>& triplets,
    const int size1,
    const int size2,
    SpMat& coeff)
{
    coeff.resize(size1, size2);
    coeff.setFromTriplets(triplets.begin(), triplets.end());
    coeff.prune([](int, int, double value) {
        return std::abs(value) > 1e-10;
    });
    coeff.makeCompressed();
}

void ComputeProdSingleFeature::compute0(dc& val_e, dc& val_f){
    val_f = coeff0;
    val_e = coeff0;
}

void ComputeProdSingleFeature::compute1(
    const Eigen::VectorXcd& prod,
    dc& val_e, dc& val_f)
{
    const Eigen::Index n = coeff1.size();
    const double* __restrict c = coeff1.data();
    const dc*     __restrict p = prod.data();

    double re = 0.0;
    double im = 0.0;
    for (Eigen::Index k = 0; k < n; ++k) {
        const double ck = c[k];
        re += ck * p[k].real();
        im += ck * p[k].imag();
    }
    val_f = dc(re, im);
    val_e = dc(re * 0.5, im * 0.5);
}

void ComputeProdSingleFeature::compute2(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    constexpr double kInv3 = 1.0 / 3.0;
    val_f = fast_sandwich(coeff2, prod_i, prod_j);
    val_e = dc(val_f.real() * kInv3, val_f.imag() * kInv3);
}

void ComputeProdSingleFeature::compute3(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    val_f = fast_sandwich(coeff3, prod_i, prod_j);
    val_e = dc(val_f.real() * 0.25, val_f.imag() * 0.25);
}

void ComputeProdSingleFeature::compute4(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    val_f = fast_sandwich(coeff4, prod_i, prod_j);
    val_e = dc(val_f.real() * 0.2, val_f.imag() * 0.2);
}

void ComputeProdSingleFeature::compute5(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    constexpr double kInv6 = 1.0 / 6.0;
    val_f = fast_sandwich(coeff5, prod_i, prod_j);
    val_e = dc(val_f.real() * kInv6, val_f.imag() * kInv6);
}

void ComputeProdSingleFeature::compute6(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    constexpr double kInv7 = 1.0 / 7.0;
    val_f = fast_sandwich(coeff6, prod_i, prod_j);
    val_e = dc(val_f.real() * kInv7, val_f.imag() * kInv7);
}

void ComputeProdSingleFeature::compute7(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    val_f = fast_sandwich(coeff7, prod_i, prod_j);
    val_e = dc(val_f.real() * 0.125, val_f.imag() * 0.125);
}

void ComputeProdSingleFeature::compute8(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    constexpr double kInv9 = 1.0 / 9.0;
    val_f = fast_sandwich(coeff8, prod_i, prod_j);
    val_e = dc(val_f.real() * kInv9, val_f.imag() * kInv9);
}

Indices& ComputeProdSingleFeature::get_indices() {
    return indices;
}


/***************************************************************************/


ComputeProd::ComputeProd(){}
ComputeProd::ComputeProd(const MultipleFeatures& features){
    set_maps(features);
}
ComputeProd::~ComputeProd(){}

void ComputeProd::set_maps(const MultipleFeatures& features){

    const size_t n_feat = features.size();
    compute_prod.reserve(n_feat);

    std::vector<Arr2> u2;
    std::vector<Arr3> u3;
    std::vector<Arr4> u4;

    for (const auto& acc : features) {
        compute_prod.emplace_back(acc);
        if (acc.terms.empty())
            continue;

        const auto& indices = compute_prod.back().get_indices();
        for (const auto& c : indices.combs3_i) u2.push_back(Arr2{{c[0], c[1]}});
        for (const auto& c : indices.combs4_i) u2.push_back(Arr2{{c[0], c[1]}});
        for (const auto& c : indices.combs5_i) u3.push_back(Arr3{{c[0], c[1], c[2]}});
        for (const auto& c : indices.combs6_i) u3.push_back(Arr3{{c[0], c[1], c[2]}});
        for (const auto& c : indices.combs7_i) u4.push_back(Arr4{{c[0], c[1], c[2], c[3]}});
        for (const auto& c : indices.combs8_i) u4.push_back(Arr4{{c[0], c[1], c[2], c[3]}});

        for (const auto& c : indices.combs4_j) u2.push_back(Arr2{{c[0], c[1]}});
        for (const auto& c : indices.combs5_j) u2.push_back(Arr2{{c[0], c[1]}});
        for (const auto& c : indices.combs6_j) u3.push_back(Arr3{{c[0], c[1], c[2]}});
        for (const auto& c : indices.combs7_j) u3.push_back(Arr3{{c[0], c[1], c[2]}});
        for (const auto& c : indices.combs8_j) u4.push_back(Arr4{{c[0], c[1], c[2], c[3]}});
    }

    sort_unique(u2);
    sort_unique(u3);
    sort_unique(u4);

    comb2 = arrays_to_vector2i(u2);
    comb3 = arrays_to_vector2i(u3);
    comb4 = arrays_to_vector2i(u4);

    map_to_each_prod3_i.reserve(n_feat);
    map_to_each_prod4_i.reserve(n_feat);
    map_to_each_prod5_i.reserve(n_feat);
    map_to_each_prod6_i.reserve(n_feat);
    map_to_each_prod7_i.reserve(n_feat);
    map_to_each_prod8_i.reserve(n_feat);
    map_to_each_prod4_j.reserve(n_feat);
    map_to_each_prod5_j.reserve(n_feat);
    map_to_each_prod6_j.reserve(n_feat);
    map_to_each_prod7_j.reserve(n_feat);
    map_to_each_prod8_j.reserve(n_feat);

    auto map_arr2 = [&](const vector2i& combs) {
        vector1i res;
        res.reserve(combs.size());
        for (const auto& c : combs) {
            res.push_back(find_sorted_index(u2, Arr2{{c[0], c[1]}}));
        }
        return res;
    };
    auto map_arr3 = [&](const vector2i& combs) {
        vector1i res;
        res.reserve(combs.size());
        for (const auto& c : combs) {
            res.push_back(find_sorted_index(u3, Arr3{{c[0], c[1], c[2]}}));
        }
        return res;
    };
    auto map_arr4 = [&](const vector2i& combs) {
        vector1i res;
        res.reserve(combs.size());
        for (const auto& c : combs) {
            res.push_back(find_sorted_index(u4, Arr4{{c[0], c[1], c[2], c[3]}}));
        }
        return res;
    };

    for (auto& comp : compute_prod) {
        const auto& indices = comp.get_indices();
        map_to_each_prod3_i.emplace_back(map_arr2(indices.combs3_i));
        map_to_each_prod4_i.emplace_back(map_arr2(indices.combs4_i));
        map_to_each_prod5_i.emplace_back(map_arr3(indices.combs5_i));
        map_to_each_prod6_i.emplace_back(map_arr3(indices.combs6_i));
        map_to_each_prod7_i.emplace_back(map_arr4(indices.combs7_i));
        map_to_each_prod8_i.emplace_back(map_arr4(indices.combs8_i));

        map_to_each_prod4_j.emplace_back(map_arr2(indices.combs4_j));
        map_to_each_prod5_j.emplace_back(map_arr2(indices.combs5_j));
        map_to_each_prod6_j.emplace_back(map_arr3(indices.combs6_j));
        map_to_each_prod7_j.emplace_back(map_arr3(indices.combs7_j));
        map_to_each_prod8_j.emplace_back(map_arr4(indices.combs8_j));
    }
}

void ComputeProd::compute(
    const vector1dc& anlmtp, vector1dc& res_e, vector1dc& res_f)
{
    const size_t n_prod = compute_prod.size();
    res_e.resize(n_prod);
    res_f.resize(n_prod);

    thread_local vector1dc tmp2, tmp3, tmp4;
    const dc* __restrict a = anlmtp.data();

    const size_t n2 = comb2.size();
    tmp2.resize(n2);
    dc* __restrict t2 = tmp2.data();
    for (size_t k = 0; k < n2; ++k) {
        const int* m = comb2[k].data();
        const dc& a0 = a[m[0]];
        const dc& a1 = a[m[1]];
        t2[k] = dc(a0.real() * a1.real() - a0.imag() * a1.imag(),
                   a0.real() * a1.imag() + a0.imag() * a1.real());
    }

    const size_t n3 = comb3.size();
    tmp3.resize(n3);
    dc* __restrict t3 = tmp3.data();
    for (size_t k = 0; k < n3; ++k) {
        const int* m = comb3[k].data();
        const dc& a0 = a[m[0]];
        const dc& a1 = a[m[1]];
        const dc& a2 = a[m[2]];
        const double r01 = a0.real() * a1.real() - a0.imag() * a1.imag();
        const double i01 = a0.real() * a1.imag() + a0.imag() * a1.real();
        t3[k] = dc(r01 * a2.real() - i01 * a2.imag(),
                   r01 * a2.imag() + i01 * a2.real());
    }

    const size_t n4 = comb4.size();
    tmp4.resize(n4);
    dc* __restrict t4 = tmp4.data();
    for (size_t k = 0; k < n4; ++k) {
        const int* m = comb4[k].data();
        const dc& a0 = a[m[0]];
        const dc& a1 = a[m[1]];
        const dc& a2 = a[m[2]];
        const dc& a3 = a[m[3]];
        const double r01 = a0.real() * a1.real() - a0.imag() * a1.imag();
        const double i01 = a0.real() * a1.imag() + a0.imag() * a1.real();
        const double r23 = a2.real() * a3.real() - a2.imag() * a3.imag();
        const double i23 = a2.real() * a3.imag() + a2.imag() * a3.real();
        t4[k] = dc(r01 * r23 - i01 * i23,
                   r01 * i23 + i01 * r23);
    }

    thread_local std::vector<Eigen::VectorXcd> pool_i, pool_j;
    thread_local Eigen::VectorXcd fallback_i, fallback_j;
    constexpr size_t kMaxPoolLen = 4096;

    auto get_buf = [](std::vector<Eigen::VectorXcd>& pool,
                      Eigen::VectorXcd& fallback,
                      size_t n) -> Eigen::VectorXcd& {
        if (n < kMaxPoolLen) {
            if (pool.size() <= n) {
                pool.resize(n + 1);
            }
            return pool[n];
        }
        return fallback;
    };

    dc val_e, val_f;
    for (size_t i = 0; i < n_prod; ++i) {
        auto& comp_obj = compute_prod[i];
        auto& indices = comp_obj.get_indices();

        dc sum_e, sum_f;
        comp_obj.compute0(sum_e, sum_f);

        do {
            if (indices.size1() == 0) break;
            {
                auto& prod_i = get_buf(pool_i, fallback_i, indices.combs1.size());
                gather_prod(indices.combs1, anlmtp, prod_i);
                comp_obj.compute1(prod_i, val_e, val_f);
                sum_e += val_e;
                sum_f += val_f;
            }

            if (indices.size2() == 0) break;
            {
                auto& prod_i = get_buf(pool_i, fallback_i, indices.combs2_i.size());
                auto& prod_j = get_buf(pool_j, fallback_j, indices.combs2_j.size());
                gather_prod(indices.combs2_i, anlmtp, prod_i);
                gather_prod(indices.combs2_j, anlmtp, prod_j);
                comp_obj.compute2(prod_i, prod_j, val_e, val_f);
                sum_e += val_e;
                sum_f += val_f;
            }

            if (indices.size3() == 0) break;
            {
                const auto& map3_i = map_to_each_prod3_i[i];
                auto& prod_i = get_buf(pool_i, fallback_i, map3_i.size());
                auto& prod_j = get_buf(pool_j, fallback_j, indices.combs3_j.size());
                gather_prod(map3_i, tmp2, prod_i);
                gather_prod(indices.combs3_j, anlmtp, prod_j);
                comp_obj.compute3(prod_i, prod_j, val_e, val_f);
                sum_e += val_e;
                sum_f += val_f;
            }

            if (indices.size4() == 0) break;
            {
                const auto& map4_i = map_to_each_prod4_i[i];
                const auto& map4_j = map_to_each_prod4_j[i];
                auto& prod_i = get_buf(pool_i, fallback_i, map4_i.size());
                auto& prod_j = get_buf(pool_j, fallback_j, map4_j.size());
                gather_prod(map4_i, tmp2, prod_i);
                gather_prod(map4_j, tmp2, prod_j);
                comp_obj.compute4(prod_i, prod_j, val_e, val_f);
                sum_e += val_e;
                sum_f += val_f;
            }

            if (indices.size5() == 0) break;
            {
                const auto& map5_i = map_to_each_prod5_i[i];
                const auto& map5_j = map_to_each_prod5_j[i];
                auto& prod_i = get_buf(pool_i, fallback_i, map5_i.size());
                auto& prod_j = get_buf(pool_j, fallback_j, map5_j.size());
                gather_prod(map5_i, tmp3, prod_i);
                gather_prod(map5_j, tmp2, prod_j);
                comp_obj.compute5(prod_i, prod_j, val_e, val_f);
                sum_e += val_e;
                sum_f += val_f;
            }

            if (indices.size6() == 0) break;
            {
                const auto& map6_i = map_to_each_prod6_i[i];
                const auto& map6_j = map_to_each_prod6_j[i];
                auto& prod_i = get_buf(pool_i, fallback_i, map6_i.size());
                auto& prod_j = get_buf(pool_j, fallback_j, map6_j.size());
                gather_prod(map6_i, tmp3, prod_i);
                gather_prod(map6_j, tmp3, prod_j);
                comp_obj.compute6(prod_i, prod_j, val_e, val_f);
                sum_e += val_e;
                sum_f += val_f;
            }

            if (indices.size7() == 0) break;
            {
                const auto& map7_i = map_to_each_prod7_i[i];
                const auto& map7_j = map_to_each_prod7_j[i];
                auto& prod_i = get_buf(pool_i, fallback_i, map7_i.size());
                auto& prod_j = get_buf(pool_j, fallback_j, map7_j.size());
                gather_prod(map7_i, tmp4, prod_i);
                gather_prod(map7_j, tmp3, prod_j);
                comp_obj.compute7(prod_i, prod_j, val_e, val_f);
                sum_e += val_e;
                sum_f += val_f;
            }

            if (indices.size8() == 0) break;
            {
                const auto& map8_i = map_to_each_prod8_i[i];
                const auto& map8_j = map_to_each_prod8_j[i];
                auto& prod_i = get_buf(pool_i, fallback_i, map8_i.size());
                auto& prod_j = get_buf(pool_j, fallback_j, map8_j.size());
                gather_prod(map8_i, tmp4, prod_i);
                gather_prod(map8_j, tmp4, prod_j);
                comp_obj.compute8(prod_i, prod_j, val_e, val_f);
                sum_e += val_e;
                sum_f += val_f;
            }
        } while (false);

        res_e[i] = sum_e;
        res_f[i] = sum_f;
    }
}

void ComputeProd::set_prod(
    const vector1i& map, const vector1dc& tmp, Eigen::VectorXcd& prod)
{
    gather_prod(map, tmp, prod);
}

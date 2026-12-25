/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_EIGEN
#define __POLYMLP_EIGEN

#include <Eigen/Sparse>
#include <Eigen/Dense>

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"


using SpMat = Eigen::SparseMatrix<double>;
using SpMatRow = Eigen::SparseMatrix<double, Eigen::RowMajor>;
using Triplet = Eigen::Triplet<double>;


inline dc sandwich(
    const SpMat& mat,
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j)
{
    /*******************************************
    // Original simple code.
    dc val_f = 0.0;
    for (int k = 0; k < coeff.outerSize(); ++k) {
        for (SpMat::InnerIterator it(coeff, k); it; ++it) {
            const int r = it.row();
            const int c = it.col();
            val_f += (it.value() * prod_i[r]) * prod_j[c];
        }
    }
    return val_f;
    *******************************************/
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


inline dc dot_product(const Eigen::VectorXd& vec1, const Eigen::VectorXcd& vec2){

    const Eigen::Index n = vec1.size();
    const double* __restrict c = vec1.data();
    const dc*     __restrict p = vec2.data();

    double re = 0.0;
    double im = 0.0;
    for (Eigen::Index k = 0; k < n; ++k) {
        const double ck = c[k];
        re += ck * p[k].real();
        im += ck * p[k].imag();
    }
    return dc(re, im);
}


#include <Eigen/Core>
#include <Eigen/Sparse>
#include <complex>
#include <vector>

using dc = std::complex<double>;

template <typename SpMat>
inline dc sandwich_single(
    const SpMat& mat,
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j)
{
    const Eigen::Index outer_size = mat.outerSize();
    if (outer_size == 0 || mat.nonZeros() == 0) {
        return dc(0.0, 0.0);
    }

    // 非圧縮（非 compressed）状態でも無限再帰にならないよう InnerIterator で処理
    if (!mat.isCompressed()) {
        double sum_re = 0.0;
        double sum_im = 0.0;
        for (Eigen::Index k = 0; k < outer_size; ++k) {
            for (typename SpMat::InnerIterator it(mat, k); it; ++it) {
                const double v = it.value();
                const dc& p = prod_i[it.row()];
                const dc& q = prod_j[it.col()];
                // (p * v) * q = v * (p * q)
                const double pq_re = p.real() * q.real() - p.imag() * q.imag();
                const double pq_im = p.real() * q.imag() + p.imag() * q.real();
                sum_re += v * pq_re;
                sum_im += v * pq_im;
            }
        }
        return dc(sum_re, sum_im);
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

template <typename SpMat>
inline dc sandwich(
    const std::vector<SpMat>& mats,
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    const Eigen::VectorXcd& prod_k)
{
    const std::size_t n_mats = mats.size();
    const Eigen::Index n_k = prod_k.size();
    const std::size_t count = std::min<std::size_t>(
        n_mats, n_k > 0 ? static_cast<std::size_t>(n_k) : 0);

    double total_re = 0.0;
    double total_im = 0.0;

    for (std::size_t m = 0; m < count; ++m) {
        const dc s = sandwich_single(mats[m], prod_i, prod_j);
        const dc& wk = prod_k[static_cast<Eigen::Index>(m)];
        // s * wk
        total_re += s.real() * wk.real() - s.imag() * wk.imag();
        total_im += s.real() * wk.imag() + s.imag() * wk.real();
    }

    return dc(total_re, total_im);
}



#endif

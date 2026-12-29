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


using SpVec = Eigen::SparseVector<double>;
using SpMat = Eigen::SparseMatrix<double>;
using SpMatRow = Eigen::SparseMatrix<double, Eigen::RowMajor>;
using Triplet = Eigen::Triplet<double>;

/*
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

inline dc dot_product(
    const Eigen::VectorXd& vec1,
    const vector1i& map,
    const vector1dc& map_target_values)
{

    const Eigen::Index n = vec1.size();
    const double* __restrict c = vec1.data();
    const dc*     __restrict p = map_target_values.data();

    double re = 0.0;
    double im = 0.0;
    for (Eigen::Index k = 0; k < n; ++k) {
        const double ck = c[k];
        const auto& pk = map_target_values[map[k]];
        re += ck * pk.real();
        im += ck * pk.imag();
    }
    return dc(re, im);
}
*/

inline dc dot_product(const SpVec& vec1, const Eigen::VectorXcd& vec2){

    const Eigen::Index nnz = vec1.nonZeros();
    if (nnz == 0) return dc(0.0, 0.0);

    const auto*   __restrict idx = vec1.innerIndexPtr();
    const double* __restrict val = vec1.valuePtr();
    const dc*     __restrict tgt = vec2.data();

    double sum_re = 0.0;
    double sum_im = 0.0;
    for (Eigen::Index k = 0; k < nnz; ++k) {
        const double v = val[k];
        const dc& p = tgt[idx[k]];
        sum_re += v * p.real();
        sum_im += v * p.imag();
    }
    return dc(sum_re, sum_im);
}

inline dc dot_product(
    const SpVec& vec1,
    const vector1i& map,
    const vector1dc& map_target_values)
{
    const Eigen::Index nnz = vec1.nonZeros();
    if (nnz == 0) return dc(0.0, 0.0);

    const auto*   __restrict idx = vec1.innerIndexPtr();
    const double* __restrict val = vec1.valuePtr();
    const auto*   __restrict mp  = map.data();
    const dc*     __restrict tgt = map_target_values.data();

    double sum_re = 0.0;
    double sum_im = 0.0;
    for (Eigen::Index k = 0; k < nnz; ++k) {
        const double v = val[k];
        const dc& p = tgt[mp[idx[k]]];
        sum_re += v * p.real();
        sum_im += v * p.imag();
    }
    return dc(sum_re, sum_im);
}

inline dc sandwich(
    const SpMat& mat,
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j)
{
    /*******************************************
    // Original simple code.
    return prod_i * mat * prod_j

    // Original simple code (2).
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


inline dc sandwich(
    const SpMat& mat,
    const Eigen::VectorXcd& prod_i,
    const vector1i& map_j,
    const vector1dc& map_target_values_j)
{
    const Eigen::Index outer_size = mat.outerSize();

    const auto*   __restrict outer_ptr = mat.outerIndexPtr();
    const auto*   __restrict inner_ptr = mat.innerIndexPtr();
    const double* __restrict val_ptr   = mat.valuePtr();
    const dc*     __restrict pi        = prod_i.data();
    const dc*     __restrict vj        = map_target_values_j.data();

    double sum_re = 0.0;
    double sum_im = 0.0;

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
        const int loc_j = map_j[c];
        const dc& q = vj[loc_j];
        sum_re += acc_re * q.real() - acc_im * q.imag();
        sum_im += acc_re * q.imag() + acc_im * q.real();
    }

    return dc(sum_re, sum_im);
}

inline dc sandwich_m_zero(
    const SpMat& mat,
    const Eigen::VectorXcd& prod_i,
    const vector1i& map_j,
    const vector1dc& map_target_values_j)
{
    const Eigen::Index outer_size = mat.outerSize();

    const auto*   __restrict outer_ptr = mat.outerIndexPtr();
    const auto*   __restrict inner_ptr = mat.innerIndexPtr();
    const double* __restrict val_ptr   = mat.valuePtr();
    const dc*     __restrict pi        = prod_i.data();
    const dc*     __restrict vj        = map_target_values_j.data();

    double sum_re = 0.0;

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
        const dc& q = vj[map_j[c]];
        sum_re += acc_re * q.real() - acc_im * q.imag();
    }
    return dc(sum_re, 0.0);
}

inline dc sandwich(
    const SpMat& mat,
    const vector1i& map_i,
    const vector1i& map_j,
    const vector1dc& map_target_values_i,
    const vector1dc& map_target_values_j)
{
    /* Original code.
    {
        const Eigen::Index outer_size = mat.outerSize();

        const auto*   __restrict outer_ptr = mat.outerIndexPtr();
        const auto*   __restrict inner_ptr = mat.innerIndexPtr();
        const double* __restrict val_ptr   = mat.valuePtr();

        double sum_re = 0.0;
        double sum_im = 0.0;

        for (Eigen::Index c = 0; c < outer_size; ++c) {
            const auto start = outer_ptr[c];
            const auto end   = outer_ptr[c + 1];
            if (start == end) continue;

            double acc_re = 0.0;
            double acc_im = 0.0;
            for (auto k = start; k < end; ++k) {
                const double v = val_ptr[k];
                const dc& p = map_target_values_i[map_i[inner_ptr[k]]];
                acc_re += v * p.real();
                acc_im += v * p.imag();
            }
            const dc& q = map_target_values_j[map_j[c]];
            sum_re += acc_re * q.real() - acc_im * q.imag();
            sum_im += acc_re * q.imag() + acc_im * q.real();
        }
        return dc(sum_re, sum_im);
    }
    */

    const Eigen::Index nnz = mat.nonZeros();
    if (nnz == 0) return dc(0.0, 0.0);

    const Eigen::Index outer_size = mat.outerSize();
    const Eigen::Index inner_size = mat.innerSize();

    const auto*   __restrict outer_ptr = mat.outerIndexPtr();
    const auto*   __restrict inner_ptr = mat.innerIndexPtr();
    const double* __restrict val_ptr   = mat.valuePtr();

    const auto* __restrict map_i_ptr = map_i.data();
    const auto* __restrict map_j_ptr = map_j.data();
    const dc*   __restrict val_i_ptr = map_target_values_i.data();
    const dc*   __restrict val_j_ptr = map_target_values_j.data();

    auto run = [&](auto get_p) -> dc {
        double sum_re = 0.0;
        double sum_im = 0.0;

        for (Eigen::Index c = 0; c < outer_size; ++c) {
            const auto start = outer_ptr[c];
            const auto end   = outer_ptr[c + 1];
            if (start == end) continue;

            const dc q = val_j_ptr[map_j_ptr[c]];
            const double q_re = q.real();
            const double q_im = q.imag();
            if (q_re == 0.0 && q_im == 0.0) continue;

            double acc_re0 = 0.0, acc_im0 = 0.0;
            double acc_re1 = 0.0, acc_im1 = 0.0;

            auto k = start;
            for (; k + 1 < end; k += 2) {
                const double v0 = val_ptr[k];
                const double v1 = val_ptr[k + 1];
                const dc& p0 = get_p(inner_ptr[k]);
                const dc& p1 = get_p(inner_ptr[k + 1]);

                acc_re0 += v0 * p0.real();
                acc_im0 += v0 * p0.imag();
                acc_re1 += v1 * p1.real();
                acc_im1 += v1 * p1.imag();
            }

            double acc_re = acc_re0 + acc_re1;
            double acc_im = acc_im0 + acc_im1;
            if (k < end) {
                const double v = val_ptr[k];
                const dc& p = get_p(inner_ptr[k]);
                acc_re += v * p.real();
                acc_im += v * p.imag();
            }

            sum_re += acc_re * q_re - acc_im * q_im;
            sum_im += acc_re * q_im + acc_im * q_re;
        }

        return dc(sum_re, sum_im);
    };

    if (nnz > inner_size * 2) {
        thread_local std::vector<dc> p_buf;
        if (static_cast<Eigen::Index>(p_buf.size()) < inner_size) {
            p_buf.resize(inner_size);
        }
        dc* __restrict p_flat = p_buf.data();
        for (Eigen::Index r = 0; r < inner_size; ++r) {
            p_flat[r] = val_i_ptr[map_i_ptr[r]];
        }
        return run([p_flat](auto idx) -> const dc& { return p_flat[idx]; });
    }

    return run([map_i_ptr, val_i_ptr](auto idx) -> const dc& {
        return val_i_ptr[map_i_ptr[idx]];
    });
}


inline dc sandwich_m_zero(
    const SpMat& mat,
    const vector1i& map_i,
    const vector1i& map_j,
    const vector1dc& map_target_values_i,
    const vector1dc& map_target_values_j)
{

    const Eigen::Index nnz = mat.nonZeros();
    if (nnz == 0) return dc(0.0, 0.0);

    const Eigen::Index outer_size = mat.outerSize();
    const Eigen::Index inner_size = mat.innerSize();

    const auto*   __restrict outer_ptr = mat.outerIndexPtr();
    const auto*   __restrict inner_ptr = mat.innerIndexPtr();
    const double* __restrict val_ptr   = mat.valuePtr();

    const auto* __restrict map_i_ptr = map_i.data();
    const auto* __restrict map_j_ptr = map_j.data();
    const dc*   __restrict val_i_ptr = map_target_values_i.data();
    const dc*   __restrict val_j_ptr = map_target_values_j.data();

    auto run = [&](auto get_p) -> dc {
        double sum_re = 0.0;
        for (Eigen::Index c = 0; c < outer_size; ++c) {
            const auto start = outer_ptr[c];
            const auto end   = outer_ptr[c + 1];
            if (start == end) continue;

            const dc q = val_j_ptr[map_j_ptr[c]];
            const double q_re = q.real();
            const double q_im = q.imag();
            if (q_re == 0.0 && q_im == 0.0) continue;

            double acc_re0 = 0.0, acc_im0 = 0.0;
            double acc_re1 = 0.0, acc_im1 = 0.0;

            auto k = start;
            for (; k + 1 < end; k += 2) {
                const double v0 = val_ptr[k];
                const double v1 = val_ptr[k + 1];
                const dc& p0 = get_p(inner_ptr[k]);
                const dc& p1 = get_p(inner_ptr[k + 1]);

                acc_re0 += v0 * p0.real();
                acc_im0 += v0 * p0.imag();
                acc_re1 += v1 * p1.real();
                acc_im1 += v1 * p1.imag();
            }

            double acc_re = acc_re0 + acc_re1;
            double acc_im = acc_im0 + acc_im1;
            if (k < end) {
                const double v = val_ptr[k];
                const dc& p = get_p(inner_ptr[k]);
                acc_re += v * p.real();
                acc_im += v * p.imag();
            }
            sum_re += acc_re * q_re - acc_im * q_im;
        }

        return dc(sum_re, 0.0);
    };

    if (nnz > inner_size * 2) {
        thread_local std::vector<dc> p_buf;
        if (static_cast<Eigen::Index>(p_buf.size()) < inner_size) {
            p_buf.resize(inner_size);
        }
        dc* __restrict p_flat = p_buf.data();
        for (Eigen::Index r = 0; r < inner_size; ++r) {
            p_flat[r] = val_i_ptr[map_i_ptr[r]];
        }
        return run([p_flat](auto idx) -> const dc& { return p_flat[idx]; });
    }

    return run([map_i_ptr, val_i_ptr](auto idx) -> const dc& {
        return val_i_ptr[map_i_ptr[idx]];
    });
}


#endif

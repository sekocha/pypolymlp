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


inline double sandwich_real(
    const SpMat& coeff,
    const Eigen::VectorXd& prod_i,
    const Eigen::VectorXd& prod_j)
{
    double val = 0.0;
    for (int k = 0; k < coeff.outerSize(); ++k) {
        for (SpMat::InnerIterator it(coeff, k); it; ++it) {
            const int r = it.row();
            const int c = it.col();
            val += (it.value() * prod_i[r]) * prod_j[c];
        }
    }
    return val;
}


inline dc sandwich(
    const SpMat& coeff,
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

    const double* __restrict vals                 = coeff.valuePtr();
    const SpMat::StorageIndex* __restrict row_idx = coeff.innerIndexPtr();
    const SpMat::StorageIndex* __restrict col_ptr = coeff.outerIndexPtr();
    const dc* __restrict pi                       = prod_i.data();
    const dc* __restrict pj                       = prod_j.data();
    const int cols                                = coeff.outerSize();

    double total_re = 0.0;
    double total_im = 0.0;

    for (int k = 0; k < cols; ++k) {
        const int start = col_ptr[k];
        const int end   = col_ptr[k + 1];
        if (start == end) continue;

        double sr = 0.0;
        double si = 0.0;
        for (int p = start; p < end; ++p) {
            const double v = vals[p];
            const dc& x    = pi[row_idx[p]];
            sr += v * x.real();
            si += v * x.imag();
        }

        const double jr = pj[k].real();
        const double ji = pj[k].imag();
        total_re += sr * jr - si * ji;
        total_im += sr * ji + si * jr;
    }
    return dc(total_re, total_im);
}

#endif

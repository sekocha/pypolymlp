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
    dc val_f = 0.0;
    for (int k = 0; k < coeff.outerSize(); ++k) {
        for (SpMat::InnerIterator it(coeff, k); it; ++it) {
            const int r = it.row();
            const int c = it.col();
            val_f += (it.value() * prod_i[r]) * prod_j[c];
        }
    }
    return val_f;
}



#endif

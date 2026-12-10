/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_PRODUCTS7
#define __POLYMLP_PRODUCTS7

#include <Eigen/Sparse>
#include <Eigen/Dense>

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_products_core.h"

using SpMat = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;


class ComputeProd7 {

    void set_maps(const SingleFeature& feature);

    vector2i comb_i, comb_j;
    SpMat coeff;

    public:

    ComputeProd7();
    ComputeProd7(const SingleFeature& feature);
    ~ComputeProd7();

    double compute_real(const vector1dc& anlmtp);
    dc compute(const vector1dc& anlmtp);

};

#endif

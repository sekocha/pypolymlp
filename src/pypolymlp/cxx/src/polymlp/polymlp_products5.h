/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_PRODUCTS5
#define __POLYMLP_PRODUCTS5

#include <Eigen/Sparse>
#include <Eigen/Dense>

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_products_core.h"

using SpMat = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;


class ComputeProd5 {

    void set_maps(const SingleFeature& feature);

    vector2i comb_i, comb_j;
    SpMat coeff;

    public:

    ComputeProd5();
    ComputeProd5(const SingleFeature& feature);
    ~ComputeProd5();

    double compute_real(const vector1dc& anlmtp);
    dc compute(const vector1dc& anlmtp);

};

#endif

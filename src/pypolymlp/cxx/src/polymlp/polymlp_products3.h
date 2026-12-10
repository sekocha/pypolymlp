/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_PRODUCTS3
#define __POLYMLP_PRODUCTS3

#include <Eigen/Sparse>
#include <Eigen/Dense>

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_products_core.h"

using SpMat = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;


class ComputeProd3 {

    void set_maps(const SingleFeature& feature);

    vector2i comb_i;
    vector1i comb_j;
    SpMat coeff;

    public:

    ComputeProd3();
    ComputeProd3(const SingleFeature& feature);
    ~ComputeProd3();

    double compute_real(const vector1dc& anlmtp);
    dc compute(const vector1dc& anlmtp);

};

#endif

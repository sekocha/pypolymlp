/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_PRODUCTS4
#define __POLYMLP_PRODUCTS4

#include <Eigen/Sparse>
#include <Eigen/Dense>

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"

using SpMat = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;

class ComputeProd4 {

    void set_maps(const SingleFeature& feature);

    vector2i comb2;
    SpMat coeff_mat;

    public:

    ComputeProd4();
    ComputeProd4(const SingleFeature& feature);
    ~ComputeProd4();

    dc compute(const vector1dc& anlmtp);
    double compute_real(const vector1dc& anlmtp);

};

#endif

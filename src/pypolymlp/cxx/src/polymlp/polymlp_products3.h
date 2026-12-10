/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_PRODUCTS3
#define __POLYMLP_PRODUCTS3

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_products_core.h"
#include "polymlp_eigen.h"


class ComputeProd3 {

    void set_maps(const SingleFeature& feature);

    vector2i comb_i;
    vector1i comb_j;
    SpMatRow coeff;

    double sandwich(
        const SpMat& coeff,
        const Eigen::VectorXd& prod_i,
        const Eigen::VectorXd& prod_j);
    public:

    ComputeProd3();
    ComputeProd3(const SingleFeature& feature);
    ~ComputeProd3();

    double compute_real(const vector1dc& anlmtp);
    dc compute(const vector1dc& anlmtp);

};

#endif

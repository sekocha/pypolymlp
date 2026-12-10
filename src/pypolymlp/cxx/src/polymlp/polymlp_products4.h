/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_PRODUCTS4
#define __POLYMLP_PRODUCTS4

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_products_core.h"
#include "polymlp_eigen.h"


class ComputeProd4 {

    void set_maps(const SingleFeature& feature);

    vector2i comb_i, comb_j;
    SpMat coeff;

    double sandwich(
        const SpMat& coeff,
        const Eigen::VectorXd& prod_i,
        const Eigen::VectorXd& prod_j);

    public:

    ComputeProd4();
    ComputeProd4(const SingleFeature& feature);
    ~ComputeProd4();

    double compute_real(const vector1dc& anlmtp);
    dc compute(const vector1dc& anlmtp);

};

#endif

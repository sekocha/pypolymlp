/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_PRODUCTS7
#define __POLYMLP_PRODUCTS7

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_products_core.h"
#include "polymlp_eigen.h"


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

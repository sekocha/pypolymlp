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
    SpMat coeff;

    public:

    ComputeProd3();
    ComputeProd3(const SingleFeature& feature);
    ~ComputeProd3();

    double compute_real(const vector1dc& anlmtp);
    dc compute(const vector1dc& anlmtp);

};

class DComputeProd3 {

    void set_maps(const DSingleFeature& feature);

    vector1i comb_i;
    vector2i comb_j;
    SpMat coeff;

    public:

    DComputeProd3();
    DComputeProd3(const DSingleFeature& feature);
    ~DComputeProd3();

    void compute_real(
        const vector1dc& anlmtp,
        const vector2dc& anlmtp_dfx,
        const vector2dc& anlmtp_dfy,
        const vector2dc& anlmtp_dfz,
        const vector2dc& anlmtp_ds,
        vector1d& res_x,
        vector1d& res_y,
        vector1d& res_z,
        vector1d& res_s);
};


#endif

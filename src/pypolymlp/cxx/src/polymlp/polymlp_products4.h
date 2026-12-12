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

class DComputeProd4 {

    void set_maps(const DSingleFeature& feature);

    vector1i comb_i, comb_j;
    vector2i comb_k;
    SpMat coeff;
    std::vector<SpMat> coeff_array;

    public:

    DComputeProd4();
    DComputeProd4(const DSingleFeature& feature);
    ~DComputeProd4();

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

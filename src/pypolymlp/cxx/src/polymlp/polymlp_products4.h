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
#include "polymlp_products.h"

using SpMat = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;

class ComputeProd4 {

    //void set_maps(const vector2i& nlmtp_ids);
    void set_maps(const SingleFeature& feature);

    vector2i nlmtp_ids_prod;
    vector1i prod_ids1, prod_ids2;

    vector2i comb2;
    //vector2d coeff_mat;
    SpMat coeff_mat;

    public:

    ComputeProd4();
    //ComputeProd4(const vector2i& nlmtp_ids);
    ComputeProd4(const SingleFeature& feature);
    ~ComputeProd4();

    void compute(const vector1dc& anlmtp, vector1dc& res);
    void compute_real(const vector1dc& anlmtp, vector1d& res);
    double compute_real(const vector1dc& anlmtp);

};

#endif

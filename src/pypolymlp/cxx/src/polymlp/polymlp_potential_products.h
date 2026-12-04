/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_POTENTIAL_PRODUCTS
#define __POLYMLP_POTENTIAL_PRODUCTS

#include <Eigen/Sparse>
#include <Eigen/Dense>

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_products.h"

using SpMat = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;

class ComputePotentialProd {

    vector2i comb;
    SpMat coeff_mat;

    void set_maps(const SingleFeature& feature, const vector1d& pot);
    void _switch(const vector1i& ids, std::set<vector1i>& unique_ids);
    void _switch(const vector1i& ids, MapFromVec& map, int& i, int& j);

    public:

    ComputePotentialProd();
    ComputePotentialProd(const SingleFeature& feature, const vector1d& pot);
    ~ComputePotentialProd();

    dc compute(const vector1dc& anlmtp);
    double compute_real(const vector1dc& anlmtp);

};

#endif

/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_POTENTIAL_PRODUCTS
#define __POLYMLP_POTENTIAL_PRODUCTS

#include <Eigen/Sparse>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_products.h"
#include "polymlp_graph.h"

using SpMat = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;


class ComputePotentialProd {

    vector2i comb;
    SpMat coeff_mat;

    void set_maps(const SingleFeature& feature);

    void _divide_product(const vector1i& ids, vector1i& tmp1, vector1i& tmp2);
    void _switch(const vector1i& ids, std::set<vector1i>& unique_ids);
    void _switch(const vector1i& ids, MapFromVec& map, int& i, int& j);

    public:

    ComputePotentialProd();
    ComputePotentialProd(const SingleFeature& feature);
    ~ComputePotentialProd();

//    dc compute(const Eigen::VectorXd& x, const Eigen::VectorXd& y);
    dc compute(const vector1dc& anlmtp);
    dc compute(const Eigen::VectorXcd& prod);
//    dc compute_from_prod(const Eigen::VectorXcd& tmp);

    const vector2i& get_anlmtp_combs() const;

};

class PotentialProd {

    vector2i comb;
    vector2i map_to_each_prod, order_array;
    std::vector<ComputePotentialProd> compute_prod;

    void set_maps(const MultipleFeatures& feature);

    public:

    PotentialProd();
    PotentialProd(const MultipleFeatures& features);
    ~PotentialProd();

    void compute(const vector1dc& anlmtp, vector1dc& res);

};


#endif

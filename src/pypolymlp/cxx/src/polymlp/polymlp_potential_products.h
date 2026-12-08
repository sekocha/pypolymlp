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
//#include "polymlp_graph.h"

using SpVec = Eigen::SparseVector<double>;
using SpMat = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;


template <typename T>
void make_index_map(const std::set<T>& unique_ids, std::unordered_map<T, int>& map)
{
    int seq = 0;
    for (const auto& ids : unique_ids) {
        map[ids] = seq++;
    }
}

inline void make_index_map_vec1i(const std::set<vector1i>& unique_ids, MapFromVec& map)
{
    int seq = 0;
    for (const auto& ids : unique_ids) {
        map[ids] = seq++;
    }
}


class ComputePotentialProd {

    vector2i comb;
    SpMat coeff_mat;

    // Separate
    vector1i comb1, comb2;
    vector2i comb3;

    double coeff0;
    Eigen::VectorXd coeff1;
    SpMat coeff2, coeff3;

    void set_maps(const SingleFeature& feature);
    void set_maps_separate(const SingleFeature& feature);

    void _divide_product(const vector1i& ids, vector1i& tmp1, vector1i& tmp2);
    void _switch(const vector1i& ids, std::set<vector1i>& unique_ids);
    void _switch(const vector1i& ids, MapFromVec& map, int& i, int& j);

    public:

    ComputePotentialProd();
    ComputePotentialProd(const SingleFeature& feature);
    ~ComputePotentialProd();

    void compute(
        const Eigen::VectorXcd& prod1,
        const Eigen::VectorXcd& prod2,
        const Eigen::VectorXcd& prod3,
        dc& res_e,
        dc& res_f);

    dc compute(const vector1dc& anlmtp);
    dc compute(const Eigen::VectorXcd& prod);

    const vector2i& get_anlmtp_combs() const;
    const vector1i& get_anlmtp_combs1() const;
    const vector1i& get_anlmtp_combs2() const;
    const vector2i& get_anlmtp_combs3() const;

};

class PotentialProd {

    vector2i comb;
    vector2i map_to_each_prod;
    std::vector<ComputePotentialProd> compute_prod;

    // Separate
    vector2i map_to_each_prod3;

    void set_maps(const MultipleFeatures& feature);
    void set_maps_separate(const MultipleFeatures& feature);

    public:

    PotentialProd();
    PotentialProd(const MultipleFeatures& features);
    ~PotentialProd();

    void compute_full(const vector1dc& anlmtp, vector1dc& res);
    void compute(const vector1dc& anlmtp, vector1dc& res_e, vector1dc& res_f);

};


#endif

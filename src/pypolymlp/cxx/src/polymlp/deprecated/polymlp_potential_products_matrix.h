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

    vector1i comb1, comb2;
    vector2i comb3, comb4, comb5, comb6, comb7;

    double coeff0;
    Eigen::VectorXd coeff1;
    SpMat coeff2, coeff3, coeff4, coeff5, coeff6, coeff7;

    void set_coeff_mats(const SingleFeature& feature);

    void set_spmat_from_triplets(
        const std::vector<Triplet>& triplets,
        const int size,
        SpMat& coeff);

    public:

    ComputePotentialProd();
    ComputePotentialProd(const SingleFeature& feature);
    ~ComputePotentialProd();

    void compute(
        const Eigen::VectorXcd& prod1,
        const Eigen::VectorXcd& prod2,
        const Eigen::VectorXcd& prod3,
        const Eigen::VectorXcd& prod4,
        const Eigen::VectorXcd& prod5,
        const Eigen::VectorXcd& prod6,
        const Eigen::VectorXcd& prod7,
        dc& res_e,
        dc& res_f);

    const vector1i& get_anlmtp_combs1() const;
    const vector1i& get_anlmtp_combs2() const;
    const vector2i& get_anlmtp_combs3() const;
    const vector2i& get_anlmtp_combs4() const;
    const vector2i& get_anlmtp_combs5() const;
    const vector2i& get_anlmtp_combs6() const;
    const vector2i& get_anlmtp_combs7() const;

};

class PotentialProd {

    std::vector<ComputePotentialProd> compute_prod;

    vector2i comb;
    vector2i map_to_each_prod3;
    vector2i map_to_each_prod4;
    vector2i map_to_each_prod5;
    vector2i map_to_each_prod6;
    vector2i map_to_each_prod7;

    void set_maps(const MultipleFeatures& feature);

    public:

    PotentialProd();
    PotentialProd(const MultipleFeatures& features);
    ~PotentialProd();

    void compute(const vector1dc& anlmtp, vector1dc& res_e, vector1dc& res_f);

};


#endif

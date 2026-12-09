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


struct Indices {
    vector1i combs1;
    vector1i combs2_i;
    vector1i combs2_j;
    vector2i combs3_i;
    vector1i combs3_j;
    vector2i combs4_i;
    vector2i combs4_j;
    vector2i combs5_i;
    vector2i combs5_j;
    vector2i combs6_i;
    vector2i combs6_j;
    vector2i combs7_i;
    vector2i combs7_j;

    int size1(){ return combs1.size(); };
    int size2(){ return combs2_i.size(); };
    int size3(){ return combs3_i.size(); };
    int size4(){ return combs4_i.size(); };
    int size5(){ return combs5_i.size(); };
    int size6(){ return combs6_i.size(); };
    int size7(){ return combs7_i.size(); };

    int size_j2(){ return combs2_j.size(); };
    int size_j3(){ return combs3_j.size(); };
    int size_j4(){ return combs4_j.size(); };
    int size_j5(){ return combs5_j.size(); };
    int size_j6(){ return combs6_j.size(); };
    int size_j7(){ return combs7_j.size(); };

};

struct ProdValues {
     Eigen::VectorXcd prod1;
     Eigen::VectorXcd prod2_i;
     Eigen::VectorXcd prod2_j;
     Eigen::VectorXcd prod3_i;
     Eigen::VectorXcd prod3_j;
     Eigen::VectorXcd prod4_i;
     Eigen::VectorXcd prod4_j;
     Eigen::VectorXcd prod5_i;
     Eigen::VectorXcd prod5_j;
     Eigen::VectorXcd prod6_i;
     Eigen::VectorXcd prod6_j;
     Eigen::VectorXcd prod7_i;
     Eigen::VectorXcd prod7_j;
};


class ComputePotentialProd {

    Indices indices;

    double coeff0;
    Eigen::VectorXd coeff1;
    SpMat coeff2, coeff3, coeff4, coeff5, coeff6, coeff7;

    void set_coeff_mats(const SingleFeature& feature);

    void set_spmat_from_triplets(
        const std::vector<Triplet>& triplets,
        const int size1,
        const int size2,
        SpMat& coeff);

    public:

    ComputePotentialProd();
    ComputePotentialProd(const SingleFeature& feature);
    ~ComputePotentialProd();

    void compute(const ProdValues& prod, dc& res_e, dc& res_f);
    Indices& get_indices();
};

class PotentialProd {

    std::vector<ComputePotentialProd> compute_prod;

    vector2i comb2, comb3, comb4;

    vector2i map_to_each_prod3_i;
    vector2i map_to_each_prod4_i;
    vector2i map_to_each_prod5_i;
    vector2i map_to_each_prod6_i;
    vector2i map_to_each_prod7_i;

    vector2i map_to_each_prod4_j;
    vector2i map_to_each_prod5_j;
    vector2i map_to_each_prod6_j;
    vector2i map_to_each_prod7_j;

    void set_maps(const MultipleFeatures& feature);
    void set_prod(const vector1i& map, const vector1dc& tmp, Eigen::VectorXcd& prod);

    public:

    PotentialProd();
    PotentialProd(const MultipleFeatures& features);
    ~PotentialProd();

    void compute(const vector1dc& anlmtp, vector1dc& res_e, vector1dc& res_f);

};


#endif

/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_PRODUCTS
#define __POLYMLP_PRODUCTS

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_products_core.h"
#include "polymlp_eigen.h"


struct Indices {
    vector1i combs1;
    vector1i combs2_i;
    vector1i combs2_j;

    vector1i combs3_i;
    vector2i combs3_j;

    vector2i combs4_i;
    vector2i combs4_j;

    vector2i combs5_i;
    vector2i combs5_j;

    vector2i combs6_i;
    vector2i combs6_j;

    vector2i combs7_i;
    vector2i combs7_j;

    vector2i combs8_i;
    vector2i combs8_j;

    int size1(){ return combs1.size(); };
    int size2(){ return combs2_i.size(); };
    int size3(){ return combs3_i.size(); };
    int size4(){ return combs4_i.size(); };
    int size5(){ return combs5_i.size(); };
    int size6(){ return combs6_i.size(); };
    int size7(){ return combs7_i.size(); };
    int size8(){ return combs8_i.size(); };

    int size_j2(){ return combs2_j.size(); };
    int size_j3(){ return combs3_j.size(); };
    int size_j4(){ return combs4_j.size(); };
    int size_j5(){ return combs5_j.size(); };
    int size_j6(){ return combs6_j.size(); };
    int size_j7(){ return combs7_j.size(); };
    int size_j8(){ return combs8_j.size(); };

};


class ComputeProdSingleFeature {

    Indices indices;
    double coeff0;
    Eigen::VectorXd coeff1;

    SpMat coeff2_rr, coeff2_ir, coeff2_ri, coeff2_ii;
    SpMat coeff2, coeff3, coeff4, coeff5, coeff6, coeff7, coeff8;

    void set_coeff_mats(const SingleFeature& feature, MapsType& maps_type);
    void set_spmat_from_triplets(
        const std::vector<Triplet>& triplets,
        const int size1,
        const int size2,
        SpMat& coeff);

    public:

    ComputeProdSingleFeature();
    ComputeProdSingleFeature(const SingleFeature& feature, MapsType& maps_type);
    ~ComputeProdSingleFeature();

    Indices& get_indices();

    void compute0(dc& val_e, dc& val_f);

    void compute1(const Eigen::VectorXcd& prod_i, dc& val_e, dc& val_f);
    void compute1(const vector1dc& anlmtp, dc& val_e, dc& val_f);

    void compute2(
        const Eigen::VectorXcd& prod_i,
        const Eigen::VectorXcd& prod_j,
        dc& val_e,
        dc& val_f);
    void compute2(
        const Eigen::VectorXcd& prod_i,
        const vector1dc& anlmtp,
        dc& val_e,
        dc& val_f);
    void compute2(
        const vector1dc& anlmtp,
        dc& val_e,
        dc& val_f);
    void compute2(
        const vector1d& anlmtp_r,
        const vector1d& anlmtp_i,
        dc& val_e,
        dc& val_f);

    void compute3(
        const Eigen::VectorXcd& prod_i,
        const Eigen::VectorXcd& prod_j,
        dc& val_e,
        dc& val_f);
    void compute3(
        const Eigen::VectorXcd& prod_i,
        const vector1i& map3_j,
        const vector1dc& tmp_prod_j,
        dc& val_e,
        dc& val_f);
    void compute3(
        const vector1dc& anlmtp,
        const vector1i& map3_j,
        const vector1dc& tmp_prod_j,
        dc& val_e,
        dc& val_f);

    void compute4(
        const Eigen::VectorXcd& prod_i,
        const Eigen::VectorXcd& prod_j,
        dc& val_e,
        dc& val_f);
    void compute4(
        const Eigen::VectorXcd& prod_i,
        const vector1i& map4_j,
        const vector1dc& tmp_prod_j,
        dc& val_e,
        dc& val_f);

    void compute5(
        const Eigen::VectorXcd& prod_i,
        const Eigen::VectorXcd& prod_j,
        dc& val_e,
        dc& val_f);
    void compute5(
        const Eigen::VectorXcd& prod_i,
        const vector1i& map5_j,
        const vector1dc& tmp_prod_j,
        dc& val_e,
        dc& val_f);

    void compute6(
        const Eigen::VectorXcd& prod_i,
        const Eigen::VectorXcd& prod_j,
        dc& val_e,
        dc& val_f);
    void compute6(
        const Eigen::VectorXcd& prod_i,
        const vector1i& map6_j,
        const vector1dc& tmp_prod_j,
        dc& val_e,
        dc& val_f);

    void compute7(
        const Eigen::VectorXcd& prod_i,
        const Eigen::VectorXcd& prod_j,
        dc& val_e,
        dc& val_f);
    void compute7(
        const Eigen::VectorXcd& prod_i,
        const vector1i& map7_j,
        const vector1dc& tmp_prod_j,
        dc& val_e,
        dc& val_f);

    void compute8(
        const Eigen::VectorXcd& prod_i,
        const Eigen::VectorXcd& prod_j,
        dc& val_e,
        dc& val_f);
    void compute8(
        const Eigen::VectorXcd& prod_i,
        const vector1i& map8_j,
        const vector1dc& tmp_prod_j,
        dc& val_e,
        dc& val_f);
};

class ComputeProd {

    std::vector<ComputeProdSingleFeature> compute_prod;
    int n_size, nlmtp_size;

    vector2i comb2, comb3, comb4;

    vector2i map_to_each_prod4_i;
    vector2i map_to_each_prod5_i;
    vector2i map_to_each_prod6_i;
    vector2i map_to_each_prod7_i;
    vector2i map_to_each_prod8_i;

    vector2i map_to_each_prod3_j;
    vector2i map_to_each_prod4_j;
    vector2i map_to_each_prod5_j;
    vector2i map_to_each_prod6_j;
    vector2i map_to_each_prod7_j;
    vector2i map_to_each_prod8_j;

    void set_maps(const MultipleFeatures& feature, MapsType& maps_type);
    void gather_prod(
        const vector1i& map, const vector1dc& tmp, Eigen::VectorXcd& prod);

    public:

    ComputeProd();
    ComputeProd(const MultipleFeatures& features, MapsType& maps_type);
    ~ComputeProd();

    void compute(const vector1dc& anlmtp, vector1dc& res_e, vector1dc& res_f);

};


#endif

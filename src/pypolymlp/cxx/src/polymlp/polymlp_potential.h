/****************************************************************************

        Copyright (C) 2024 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_POTENTIAL
#define __POLYMLP_POTENTIAL

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_features.h"

#include "polymlp_products.h"

//struct Term1 {
//    double coeff;
//};
//
//struct Term2 {
//    double coeff;
//    int local_id1;
//};
//
//struct Term3 {
//    double coeff;
//    int local_id1;
//    int local_id2;
//};


class Potential {

    int n_type;
    Features f_obj;
    bool elim_conj;

    std::vector<std::vector<std::vector<Term1>>> force_terms1;
    std::vector<std::vector<std::vector<Term2>>> force_terms2;
    std::vector<std::vector<std::vector<Term3>>> force_terms3;

    int resize_arrays();
    int set_force_terms_polynomial(const vector1d& pot);
    int set_force_terms_invariant();

//    vector3i prod_features;
//
//    std::vector<std::vector<PotentialModel> > potential_model;
//    std::vector<PotentialModel> potential_model_flat;
//    vector2i offset;

//    int set_mapping_prod_of_features();
//    int set_terms_using_mapping(const vector1d& pot);
//    void sort_potential_model();
//    void release_memory();

//    void flatten_potential_model();

    public:

    Potential();
    Potential(const feature_params& fp, const vector1d& pot);
    ~Potential();

//    void compute_features(
//        const vector1dc& anlmtp,
//        const int type1,
//        vector1d& feature_values
//    );
//
//    void compute_prod_anlmtp_deriv(
//        const vector1dc& anlmtp,
//        const int type1,
//        vector1dc& prod_anlmtp_deriv
//    );
//
//    void compute_prod_features(
//        const vector1d& features,
//        const int type1,
//        vector1d& prod_features
//    );

    void compute_sum(
        const vector1dc& anlmtp,
        const int type1,
        vector1dc& prod_sum_e,
        vector1dc& prod_sum_f
    );

    int convert_unit(const double energy_conv);
    Maps& get_maps();

};

#endif

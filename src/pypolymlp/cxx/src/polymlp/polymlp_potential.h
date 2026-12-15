/****************************************************************************

        Copyright (C) 2024 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_POTENTIAL
#define __POLYMLP_POTENTIAL

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_features.h"

#include "polymlp_features_utils.h"
#include "polymlp_products.h"
#include "polymlp_potential_utils.h"

class Potential {

    int n_type;
    Features f_obj;

    std::vector<std::vector<std::vector<Term1>>> force_terms1;
    std::vector<std::vector<std::vector<Term2>>> force_terms2;
    std::vector<std::vector<std::vector<Term3>>> force_terms3;

    std::vector<ComputeProd> compute_prod;

    int set_force_terms(const vector1d& pot);
    int set_potential_attrs(const vector1d& pot);
    void accumulate_polynomial_sums(
        const DMultipleFeatures& d_features,
        const std::vector<std::vector<Term2>>& fterms2,
        const std::vector<std::vector<Term3>>& fterms3,
        const vector1d& feature_vals,
        const vector1dc& anlmtp,
        vector1dc& prod_sum_e,
        vector1dc& prod_sum_f);

    public:

    Potential();
    Potential(const feature_params& fp, const vector1d& pot);
    ~Potential();

    void compute_sum(
        const vector1d& anlmtp,
        const int type1,
        vector1dc& prod_sum_e,
        vector1dc& prod_sum_f
    );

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

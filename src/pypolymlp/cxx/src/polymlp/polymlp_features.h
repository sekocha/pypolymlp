/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_FEATURES
#define __POLYMLP_FEATURES

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_mapping.h"
#include "polymlp_model_params.h"
#include "polymlp_features_polynomial.h"
#include "polymlp_products.h"

#include "polymlp_products4.h"
#include "polymlp_features_utils.h"


struct TypeAttr {

    std::vector<ComputeProd4> compute_prod4;
    vector1i feature_ids4;
};


class Features {

    int n_type, n_variables, max_order;
    bool use_potential;

    Mapping mapping;
    ModelParams modelp;
    std::vector<TypeAttr> attrs;

    int set_linear_features(const feature_params& fp);
    void set_use_polynomial();
    int set_potential_attrs();
    int set_uniq_products(Maps& maps);

    public:

    Features();
    Features(const feature_params& fp, const bool set_deriv);
    ~Features();

    void compute_features(const vector1dc& anlmtp, const int t1, vector1d& vals);
    void compute_features_model(const vector1dc& anlmtp, const int t1, vector1d& vals);
    void compute_features_potential(const vector1dc& anlmtp, const int t1, vector1d& vals);
    void compute_features_deriv(
        const vector2dc& anlmtp_d,
        const int type1,
        vector2d& dn_d
    );
    void compute_features_deriv(
        const vector1dc& anlmtp,
        const vector2dc& anlmtp_dfx,
        const vector2dc& anlmtp_dfy,
        const vector2dc& anlmtp_dfz,
        const vector2dc& anlmtp_ds,
        const int type1,
        vector2d& dn_dfx,
        vector2d& dn_dfy,
        vector2d& dn_dfz,
        vector2d& dn_ds
    );

    Maps& get_maps();
    void release_memory();
    const int get_n_variables() const;

    //MapFromVec& get_prod_map_deriv(const int type1);
    //MapFromVec& get_prod_features_map(const int type1);

    //void compute_prod_antp_deriv(const vector1d& antp, const int t1, vector1d& deriv);
    //void compute_prod_anlmtp_deriv(
    //    const vector1dc& anlmtp, const int t1, vector1dc& deriv
    //);

    //void compute_prod_features(const vector1d& features, const int t1, vector1d& vals);

};

#endif

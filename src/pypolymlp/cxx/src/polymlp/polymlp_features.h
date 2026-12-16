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
#include "polymlp_products_core.h"
#include "polymlp_features_utils.h"

//#include "polymlp_products3.h"
//#include "polymlp_products4.h"
//#include "polymlp_products5.h"
//#include "polymlp_products6.h"
//#include "polymlp_products7.h"
//#include "polymlp_products8.h"
/*
struct TypeAttr {

    // std::vector<ComputeProd4> compute_prod4;
    // std::vector<ComputeProd5> compute_prod5;
    // std::vector<ComputeProd6> compute_prod6;
    // std::vector<ComputeProd7> compute_prod7;
    // std::vector<ComputeProd8> compute_prod8;

    std::vector<DComputeProd3> d_compute_prod3;
    std::vector<DComputeProd4> d_compute_prod4;
    //std::vector<DComputeProd5> d_compute_prod5;
    //std::vector<DComputeProd6> d_compute_prod6;
    //std::vector<DComputeProd7> d_compute_prod7;
    //std::vector<DComputeProd8> d_compute_prod8;

    vector1i feature_ids3;
    vector1i feature_ids4;
    // vector1i feature_ids5;
    // vector1i feature_ids6;
    // vector1i feature_ids7;
    // vector1i feature_ids8;
};
*/


class Features {

    int n_type, n_variables, max_order;
    bool use_potential;

    Mapping mapping;
    ModelParams modelp;
    vector2i feature_ids;

    // std::vector<TypeAttr> attrs;

    void set_single_term(
        Maps& maps,
        const int t1,
        const double coeff,
        const vector1i& global_ids,
        SingleFeature& sfeature,
        DSingleFeature& d_sfeature);

    int set_linear_features(const feature_params& fp);
    void set_use_polynomial();

    // int set_prod_functions();

    void set_features_real();
    void set_terms_real(
        const nlmtpAttrRealArray& nlmtp_attrs_real,
        const std::vector<SingleTerm>& terms,
        std::vector<SingleTerm>& terms_real);

    void set_terms_real_deriv(
        const nlmtpAttrRealArray& nlmtp_attrs_real,
        const std::vector<DSingleTerm>& terms,
        std::vector<DSingleTerm>& terms_real);

    public:

    Features();
    Features(const feature_params& fp, const bool set_deriv);
    ~Features();

    void compute_features(const vector1d& anlmtp, const int t1, vector1d& vals);
    void compute_features(const vector1dc& anlmtp, const int t1, vector1d& vals);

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

    void release_memory();
    Maps& get_maps();
    const int get_n_variables() const;

};

#endif

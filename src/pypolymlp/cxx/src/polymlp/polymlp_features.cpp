/****************************************************************************

        Copyright (C) 2024 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

*****************************************************************************/

/*****************************************************************************

        SingleTerm: [coeff,[(n1,l1,m1,tc1), (n2,l2,m2,tc2), ...]]
            (n1,l1,m1,tc1) is represented with nlmtc_key.

        SingleFeature: [SingleTerms1, SingleTerms2, ...]

        MultipleFeatures: [SingleFeature1, SingleFeature2, ...]

*****************************************************************************/


#include "polymlp_features.h"


Features::Features(){}

Features::Features(const feature_params& fp, const bool use_potential_i = false)
    :use_potential(use_potential_i)
{
    n_type = fp.n_type;
    mapping = Mapping(fp);
    auto& maps = mapping.get_maps();
    modelp = ModelParams(fp, maps);

    attrs.resize(n_type);
    const int gtinv_order = (*(fp.l_comb.end() - 1)).size();
    if (use_potential){
        if (fp.model_type == 1) max_order = 0;
        else if (fp.model_type == 3) max_order = 1;
        else if (fp.model_type == 4) max_order = 2;
        else max_order = std::min(gtinv_order, 8);
    }
    else {
        max_order = std::min(gtinv_order, 8);
    }

    set_linear_features(fp);
    set_prod_functions();

    if (use_potential) {
        n_variables = set_polynomial(maps, modelp);
        set_use_polynomial();
    }
}

Features::~Features(){}


int Features::set_linear_features(const feature_params& fp){
    /*
        All sets of indices contain conjugate keys.
        This means that local full indices (noconj. and conj. indices)
        are used in features and feature derivatives.
    */
    auto& maps = mapping.get_maps();
    const vector3i& lm_array = fp.lm_array;
    const vector2d& lm_coeffs = fp.lm_coeffs;
    const auto& tp_combs = modelp.get_tp_combs();

    int global_feature_id(0);
    for (const auto& linear: modelp.get_linear_terms()){
        const auto& tp_comb = tp_combs[linear.order][linear.tp_comb_id];
        const auto& lm_list = lm_array[linear.lm_comb_id];
        const auto& coeff_list = lm_coeffs[linear.lm_comb_id];
        const int order = tp_comb.size();
        for (const int t: linear.type1){
            SingleFeature sfeature, sfeature_c;
            sfeature.order = order;
            sfeature.global_id = global_feature_id;
            sfeature_c.order = order;
            sfeature_c.global_id = global_feature_id;

            for (size_t i = 0; i < lm_list.size(); ++i){
                double coeff = coeff_list[i];
                const auto lm = lm_list[i];

                auto global_ids = maps.nlmtp_vec_to_global(linear.n, lm, tp_comb);
                std::sort(global_ids.begin(), global_ids.end());
                const auto local_ids = maps.nlmtp_global_vec_to_iloc(global_ids, t);
                SingleTerm single = {coeff, local_ids};
                sfeature.terms.emplace_back(single);

                auto global_ids_c = get_canonical_rep(maps, global_ids);
                auto local_ids_c = maps.nlmtp_global_vec_to_iloc(global_ids_c, t);
                single = {coeff, local_ids_c};
                sfeature_c.terms.emplace_back(single);
            }
            unique(sfeature);
            unique(sfeature_c);

            auto& maps_type = maps.maps_type[t];
            maps_type.features.emplace_back(sfeature);
            maps_type.features_for_calc.emplace_back(sfeature_c);
        }
        ++global_feature_id;
    }

    for (int t1 = 0; t1 < n_type; ++t1){
        auto& maps_type = maps.maps_type[t1];
        for (const auto& sfeature: maps_type.features){
            DSingleFeature d_sfeature;
            d_sfeature.order = sfeature.order;
            d_sfeature.global_id = sfeature.global_id;
            for (const auto& term: sfeature.terms){
                for (size_t j = 0; j < term.nlmtp_ids.size(); ++j){
                    const int head_id = term.nlmtp_ids[j];
                    const auto& remaining = erase_a_key(term.nlmtp_ids, j);
                    DSingleTerm d_single = {term.coeff, head_id, remaining};
                    d_sfeature.terms.emplace_back(d_single);
                }
            }
            unique(d_sfeature);
            maps_type.d_features.emplace_back(d_sfeature);
        }
    }

    return 0;
}

int Features::set_prod_functions(){

    auto& maps = mapping.get_maps();
    for (int t1 = 0; t1 < n_type; ++t1){
        auto& maps_type = maps.maps_type[t1];
        auto& attrs1 = attrs[t1];
        const auto& features = maps_type.features_for_calc;
        for (size_t f_id = 0; f_id < features.size(); ++f_id){
            const auto& sfeature = features[f_id];

            if (max_order < 4 or sfeature.order < 4) continue;
            ComputeProd4 comp4(sfeature);
            attrs1.compute_prod4.emplace_back(comp4);
            attrs1.feature_ids4.emplace_back(f_id);

            if (max_order < 5 or sfeature.order < 5) continue;
            ComputeProd5 comp5(sfeature);
            attrs1.compute_prod5.emplace_back(comp5);
            attrs1.feature_ids5.emplace_back(f_id);

            if (max_order < 6 or sfeature.order < 6) continue;
            ComputeProd6 comp6(sfeature);
            attrs1.compute_prod6.emplace_back(comp6);
            attrs1.feature_ids6.emplace_back(f_id);

            if (max_order < 7 or sfeature.order < 7) continue;
            ComputeProd7 comp7(sfeature);
            attrs1.compute_prod7.emplace_back(comp7);
            attrs1.feature_ids7.emplace_back(f_id);

            if (max_order < 8 or sfeature.order < 8) continue;
            ComputeProd8 comp8(sfeature);
            attrs1.compute_prod8.emplace_back(comp8);
            attrs1.feature_ids8.emplace_back(f_id);
        }
    }
    return 0;
}

void Features::set_use_polynomial(){

    auto& maps = mapping.get_maps();
    for (int t1 = 0; t1 < n_type; ++t1){
        auto& maps_type = maps.maps_type[t1];
        for (const auto& pterm: maps_type.polynomial){
            if (pterm.local_ids.size() <= 1)
                continue;

            for (int id: pterm.local_ids){
                maps_type.features[id].use_polynomial = true;
                maps_type.features_for_calc[id].use_polynomial = true;
                maps_type.d_features[id].use_polynomial = true;
            }
        }
    }
}

void Features::compute_features(
    const vector1dc& anlmtp,
    const int type1,
    vector1d& feature_values
){
    auto& maps = mapping.get_maps();
    const auto& features1 = maps.maps_type[type1].features_for_calc;
    feature_values = vector1d(features1.size(), 0.0);
    for (size_t i = 0; i < features1.size(); ++i){
        const auto& feat = features1[i];
        int order = feat.order;
        if (order > max_order)
            continue;
        if (order > 2)
            continue;

        double val = 0.0;
        for (const auto& sterm: feat.terms){
            double prod = compute_product_real(sterm.nlmtp_ids, anlmtp);
            if (fabs(prod) > 1e-20)
                val += sterm.coeff * prod;
        }
        feature_values[i] = val;
    }

    if (max_order < 4) return;
    auto& attrs1 = attrs[type1];

    auto& compute_prod4 = attrs1.compute_prod4;
    auto& feature_ids4 = attrs1.feature_ids4;
    for (int i = 0; i < compute_prod4.size(); ++i){
        auto& prod_obj = compute_prod4[i];
        double val = prod_obj.compute_real(anlmtp);
        const int f_id = feature_ids4[i];
        feature_values[f_id] = val;
    }
    if (max_order < 5) return;
    auto& compute_prod5 = attrs1.compute_prod5;
    auto& feature_ids5 = attrs1.feature_ids5;
    for (int i = 0; i < compute_prod5.size(); ++i){
        auto& prod_obj = compute_prod5[i];
        double val = prod_obj.compute_real(anlmtp);
        const int f_id = feature_ids5[i];
        feature_values[f_id] = val;
    }
    if (max_order < 6) return;
    auto& compute_prod6 = attrs1.compute_prod6;
    auto& feature_ids6 = attrs1.feature_ids6;
    for (int i = 0; i < compute_prod6.size(); ++i){
        auto& prod_obj = compute_prod6[i];
        double val = prod_obj.compute_real(anlmtp);
        const int f_id = feature_ids6[i];
        feature_values[f_id] = val;
    }
    if (max_order < 7) return;
    auto& compute_prod7 = attrs1.compute_prod7;
    auto& feature_ids7 = attrs1.feature_ids7;
    for (int i = 0; i < compute_prod7.size(); ++i){
        auto& prod_obj = compute_prod7[i];
        double val = prod_obj.compute_real(anlmtp);
        const int f_id = feature_ids7[i];
        feature_values[f_id] = val;
    }
    if (max_order < 8) return;
    auto& compute_prod8 = attrs1.compute_prod8;
    auto& feature_ids8 = attrs1.feature_ids8;
    for (int i = 0; i < compute_prod8.size(); ++i){
        auto& prod_obj = compute_prod8[i];
        double val = prod_obj.compute_real(anlmtp);
        const int f_id = feature_ids8[i];
        feature_values[f_id] = val;
    }
}

void Features::compute_features_deriv(
    const vector1dc& anlmtp,     // shape: (n_nlmtp)
    const vector2dc& anlmtp_dfx, // shape: (n_nlmtp, n_atom)
    const vector2dc& anlmtp_dfy, // shape: (n_nlmtp, n_atom)
    const vector2dc& anlmtp_dfz, // shape: (n_nlmtp, n_atom)
    const vector2dc& anlmtp_ds,  // shape: (n_nlmtp, 6)
    const int type1,
    vector2d& dn_dfx,
    vector2d& dn_dfy,
    vector2d& dn_dfz,
    vector2d& dn_ds
){
    auto& maps = mapping.get_maps();
    const auto& d_features1 = maps.maps_type[type1].d_features;

    const size_t n_features = d_features1.size();
    const size_t n_col = anlmtp_dfx[0].size();

    dn_dfx.resize(n_features);
    dn_dfy.resize(n_features);
    dn_dfz.resize(n_features);
    dn_ds.resize(n_features);

    for (size_t i = 0; i < n_features; ++i){
        const auto& dfeat = d_features1[i];
        vector1d dvals_x(n_col, 0.0);
        vector1d dvals_y(n_col, 0.0);
        vector1d dvals_z(n_col, 0.0);
        vector1d dvals_s(n_col, 0.0);
        // TODO: Opposite order is faster?
        for (const auto& sterm: dfeat.terms){
            dc prod = compute_product<dc>(sterm.nlmtp_ids, anlmtp);
            dc val = sterm.coeff * prod;

            const auto& adx = anlmtp_dfx[sterm.head_id];
            const auto& ady = anlmtp_dfy[sterm.head_id];
            const auto& adz = anlmtp_dfz[sterm.head_id];
            const auto& ads = anlmtp_ds[sterm.head_id];
            for (size_t j = 0; j < n_col; ++j){
                dvals_x[j] += prod_real(val, adx[j]);
                dvals_y[j] += prod_real(val, ady[j]);
                dvals_z[j] += prod_real(val, adz[j]);
                dvals_s[j] += prod_real(val, ads[j]);
            }
        }
        dn_dfx.emplace_back(std::move(dvals_x));
        dn_dfy.emplace_back(std::move(dvals_y));
        dn_dfz.emplace_back(std::move(dvals_z));
        dn_ds.emplace_back(std::move(dvals_s));
    }

//    compute_features_deriv(anlmtp_dfx, type1, dn_dfx);
//    compute_features_deriv(anlmtp_dfy, type1, dn_dfy);
//    compute_features_deriv(anlmtp_dfz, type1, dn_dfz);
//    compute_features_deriv(anlmtp_ds, type1, dn_ds);
}

//void Features::compute_features_deriv(
//    const vector2dc& anlmtp_d,
//    const int type1,
//    vector2d& dn_d
//){
//
//    auto& maps = mapping.get_maps();
//    const auto& d_features1 = maps.maps_type[type1].d_features;
//
//    const size_t n_features = d_features1.size();
//    const size_t n_col = anlmtp_d[0].size();
//    dn_d.resize(n_features);
//
//    for (size_t i = 0; i < n_features; ++i){
//        const auto& dfeat = d_features1[i];
//        vector1d dvals(n_col, 0.0);
//        // TODO: Opposite order is faster?
//        for (const auto& sterm: dfeat){
//            //prod = sterm.coeff * prod_anlmtp_d[sterm.prod_id];
//            dc prod = compute_product<dc>(sterm.nlmtp_ids, anlmtp);
//            dc val = sterm.coeff * prod;
//            const auto& ad = anlmtp_d[sterm.head_id];
//            for (size_t j = 0; j < n_col; ++j)
//                dvals[j] += prod_real(val, ad[j]);
//        }
//        dn_d.emplace_back(std::move(dvals));
//    }
//}

//void Features::compute_features(
//    const vector1dc& anlmtp,
//    const int type1,
//    vector1d& feature_values
//){
//    // for gtinv
//    auto& maps = mapping.get_maps();
//    const auto& prod1 = prod[type1];
//    const auto& mapped_features1 = mapped_features[type1];
//
//    feature_values = vector1d(feature_sizes[type1], 0.0);
//    if (prod1.size() > threshold_prod){
//        for (size_t i = 0; i < mapped_features1.size(); ++i){
//            double val = compute_product_real(prod1[i], anlmtp);
//            if (fabs(val) > 1e-20){
//                for (const auto& mf: mapped_features1[i]){
//                    feature_values[mf.id] += mf.coeff * val;
//                }
//            }
//        }
//    }
//    else {
//        vector1d prod_anlmtp;
//        compute_products_real(prod1, anlmtp, prod_anlmtp);
//        double val;
//        for (size_t i = 0; i < mapped_features1.size(); ++i){
//            val = 0.0;
//            for (const auto& sterm: mapped_features1[i]){
//                val += sterm.coeff * prod_anlmtp[sterm.id];
//            }
//            feature_values[i] = val;
//        }
//    }
//}
//
//void Features::compute_features_deriv(
//    const vector1dc& anlmtp,
//    const vector2dc& anlmtp_dfx,
//    const vector2dc& anlmtp_dfy,
//    const vector2dc& anlmtp_dfz,
//    const vector2dc& anlmtp_ds,
//    const int type1,
//    vector2d& dn_dfx,
//    vector2d& dn_dfy,
//    vector2d& dn_dfz,
//    vector2d& dn_ds
//){
//    //Calculate derivatives of gtinv features.
//    vector1dc prod_anlmtp_d;
//    compute_prod_anlmtp_deriv(anlmtp, type1, prod_anlmtp_d);
//    compute_features_deriv_single_component(anlmtp_dfx, type1, prod_anlmtp_d, dn_dfx);
//    compute_features_deriv_single_component(anlmtp_dfy, type1, prod_anlmtp_d, dn_dfy);
//    compute_features_deriv_single_component(anlmtp_dfz, type1, prod_anlmtp_d, dn_dfz);
//    compute_features_deriv_single_component(anlmtp_ds, type1, prod_anlmtp_d, dn_ds);
//}
//
//void Features::compute_features_deriv_single_component(
//    const vector2dc& anlmtp_d,
//    const int type1,
//    const vector1dc& prod_anlmtp_d,
//    vector2d& dn_d
//){
//
//    const auto& mapped_features_deriv1 = mapped_features_deriv[type1];
//    const size_t n_col = anlmtp_d[0].size();
//    dc val;
//    for (const auto& mf: mapped_features_deriv1){
//        vector1d dvals(n_col, 0.0);
//        for (const auto& sterm: mf){
//            val = sterm.coeff * prod_anlmtp_d[sterm.prod_id];
//            for (size_t j = 0; j < n_col; ++j)
//                dvals[j] += prod_real(val, anlmtp_d[sterm.head_id][j]);
//        }
//        dn_d.emplace_back(std::move(dvals));
//    }
//}
//

void Features::release_memory(){
    auto& maps = mapping.get_maps();
    maps.clear();
}

Maps& Features::get_maps() { return mapping.get_maps(); }

const int Features::get_n_variables() const {
    return n_variables;
}

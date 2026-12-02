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

//const int threshold_prod = 1000;


Features::Features(){}

Features::Features(const feature_params& fp, const bool use_potential_i = false)
    :use_potential(use_potential_i)
{
    n_type = fp.n_type;
    mapping = Mapping(fp);
    auto& maps = mapping.get_maps();
    modelp = ModelParams(fp, maps);
    model_type = fp.model_type;

    set_linear_features(fp, modelp, maps);
    n_variables = set_polynomial(mapping, modelp);

    if (use_potential) set_potential_attrs(maps);

    set_uniq_products(maps);

    //set_mappings_efficient(fp);
    //set_deriv_mappings();
    //if (set_features_deriv == true) set_mapped_features_deriv();
}


Features::~Features(){}

int Features::set_linear_features(
    const feature_params& fp,
    const ModelParams& modelp,
    Maps& maps
){
    /*
    All sets of indices contain conjugate keys.
    This means that local full indices (noconj. and conj. indices)
    are used in features and feature derivatives.
    */
    const vector3i& lm_array = fp.lm_array;
    const vector2d& lm_coeffs = fp.lm_coeffs;
    const auto& tp_combs = modelp.get_tp_combs();

    for (const auto& linear: modelp.get_linear_terms()){
        const auto& tp_comb = tp_combs[linear.order][linear.tp_comb_id];
        const auto& lm_list = lm_array[linear.lm_comb_id];
        const auto& coeff_list = lm_coeffs[linear.lm_comb_id];
        for (const int t: linear.type1){
            auto& maps_type = maps.maps_type[t];
            SingleFeature sfeature;
            DSingleFeature d_sfeature;
            for (size_t i = 0; i < lm_list.size(); ++i){
                double coeff = coeff_list[i];
                const auto lm = lm_list[i];
                /*
                int m0 = maps.lm_attrs[lm[0]].m;
                if (m0 > 0) continue;
                if (m0 < 0) coeff *= 2.0;
                */
                auto global_ids = maps.nlmtp_vec_to_global(linear.n, lm, tp_comb);
                std::sort(global_ids.begin(), global_ids.end());
                const auto local_ids = maps.nlmtp_global_vec_to_iloc(global_ids, t);

                SingleTerm single = {coeff, local_ids};
                sfeature.emplace_back(single);
                for (size_t j = 0; j < local_ids.size(); ++j){
                    const int head_id = local_ids[j];
                    const auto& remaining = erase_a_key(local_ids, j);
                    DSingleTerm d_single = {coeff, head_id, remaining};
                    d_sfeature.emplace_back(d_single);
                }
            }
            maps_type.features.emplace_back(sfeature);
            maps_type.d_features.emplace_back(d_sfeature);
        }
    }
    return 0;
}

int Features::set_uniq_products(Maps& maps){

    nlmtp_ids_prod2.resize(n_type);
    nlmtp_ids_prod3.resize(n_type);
    nlmtp_ids_prod4.resize(n_type);

    map1.resize(n_type);
    map2.resize(n_type);
    map3.resize(n_type);
    map4.resize(n_type);

    compute_prod4.resize(n_type);
    for (int t1 = 0; t1 < n_type; ++t1){
        auto& maps_type = maps.maps_type[t1];
        auto& features = maps_type.features;
        MapFromVec prod_map_from_keys2, prod_map_from_keys3, prod_map_from_keys4;
        convert_features_to_mappings(
            features,
            prod_map_from_keys2,
            prod_map_from_keys3,
            prod_map_from_keys4,
            nlmtp_ids_prod2[t1],
            nlmtp_ids_prod3[t1],
            nlmtp_ids_prod4[t1]);

        compute_prod4[t1] = ComputeProd4(nlmtp_ids_prod4[t1]);

        auto& map1_t = map1[t1];
        auto& map2_t = map2[t1];
        auto& map3_t = map3[t1];
        auto& map4_t = map4[t1];
        for (int f_id = 0; f_id < features.size(); ++f_id){
            auto& sfeature = features[f_id];
            int order = sfeature[0].nlmtp_ids.size();
            if (order == 1){
                auto& sterm = sfeature[0];
                MappedSingleTerm mst = {sterm.coeff, sterm.nlmtp_ids[0]};
                MappedSingleFeature msf = {mst};
                map1_t.emplace_back(msf);
                map_features1.emplace_back(f_id);
            }
            else if (order == 2){
                MappedSingleFeature msf
                    = convert_feature_to_mapped_feature(sfeature, prod_map_from_keys2);
                map2_t.emplace_back(msf);
                map_features2.emplace_back(f_id);
            }
            else if (order == 3){
                MappedSingleFeature msf
                    = convert_feature_to_mapped_feature(sfeature, prod_map_from_keys3);
                map3_t.emplace_back(msf);
                map_features3.emplace_back(f_id);
            }
            else if (order == 4){
                MappedSingleFeature msf
                    = convert_feature_to_mapped_feature(sfeature, prod_map_from_keys4);
                map4_t.emplace_back(msf);
                map_features4.emplace_back(f_id);
            }
        }
    }
    return 0;
}

int Features::set_potential_attrs(Maps& maps){

    for (int t1 = 0; t1 < n_type; ++t1){
        auto& maps_type = maps.maps_type[t1];
        for (auto& sfeature: maps_type.d_features){
            DSingleFeature d_feature_local_noconj;
            for (auto& term: sfeature){
                int head_id = term.head_id;
                if (maps_type.is_conj(head_id)) continue;
                int head_id_noconj = maps_type.get_noconj_id(head_id);
                DSingleTerm d_single = {term.coeff, head_id_noconj, term.nlmtp_ids};
                d_feature_local_noconj.emplace_back(d_single);
            }
            maps_type.d_features_noconj.emplace_back(d_feature_local_noconj);
        }
    }
    return 0;
}

void Features::compute_features(
    const vector1dc& anlmtp,
    const int type1,
    vector1d& feature_values
){
    if (use_potential) compute_features_potential(anlmtp, type1, feature_values);
    else compute_features_model(anlmtp, type1, feature_values);
}

void Features::compute_features_model(
    const vector1dc& anlmtp,
    const int type1,
    vector1d& feature_values
){

}

void Features::compute_features_potential(
    const vector1dc& anlmtp,
    const int type1,
    vector1d& feature_values
){

    auto& maps = mapping.get_maps();
    const auto& features1 = maps.maps_type[type1].features;
    feature_values = vector1d(features1.size(), 0.0);

    vector1d prod2, prod3, prod4;

    const auto& map1_t = map1[type1];
    int i = 0;
    for (const auto& sfeature: map1_t){
        auto& term = sfeature[0];
        double val = term.coeff * anlmtp[term.id].real();
        feature_values[map_features1[i]] = val;
        ++i;
    }

    //if (model_type == 2 or model_type == 4){
        compute_products_real(nlmtp_ids_prod2[type1], anlmtp, prod2);
        const auto& map2_t = map2[type1];
        i = 0;
        for (const auto& sfeature: map2_t){
            double val = 0.0;
            for (const auto& term: sfeature){
                val += term.coeff * prod2[term.id];
            }
            feature_values[map_features2[i]] = val;
            ++i;
        }
    //}

    //if (model_type == 2){
        compute_products_real(nlmtp_ids_prod3[type1], anlmtp, prod3);
        const auto& map3_t = map3[type1];
        i = 0;
        for (const auto& sfeature: map3_t){
            double val = 0.0;
            for (const auto& term: sfeature){
                val += term.coeff * prod3[term.id];
            }
            feature_values[map_features3[i]] = val;
            ++i;
        }
    //}
        compute_prod4[type1].compute_real(anlmtp, prod4);
        //compute_products_real(nlmtp_ids_prod4[type1], anlmtp, prod4);
        const auto& map4_t = map4[type1];
        i = 0;
        for (const auto& sfeature: map4_t){
            double val = 0.0;
            for (const auto& term: sfeature){
                val += term.coeff * prod4[term.id];
            }
            feature_values[map_features4[i]] = val;
            ++i;
        }

}

/* // Currently working well version.
void Features::compute_features(
    const vector1dc& anlmtp,
    const int type1,
    vector1d& feature_values
){
    auto& maps = mapping.get_maps();
    const auto& features1 = maps.maps_type[type1].features;
    feature_values = vector1d(features1.size(), 0.0);
    for (size_t i = 0; i < features1.size(); ++i){
        double val = 0.0;
        if (features1[i][0].nlmtp_ids.size() > 3)
            continue;
        for (const auto& sterm: features1[i]){
            double prod = compute_product_real(sterm.nlmtp_ids, anlmtp);
            val += sterm.coeff * prod;
        }
        feature_values[i] = val;
    }
}
*/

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
        for (const auto& sterm: dfeat){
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

//int Features::set_mappings_efficient(const feature_params& fp){
//
//    prod.resize(n_type);
//    mapped_features.resize(n_type);
//    auto& maps = mapping.get_maps();
//
//    std::vector<MultipleFeatures> features_for_map(n_type);
//    get_linear_features_gtinv_with_reps(fp, modelp, maps, features_for_map);
//
//    for (size_t t1 = 0; t1 < n_type; ++t1){
//        std::set<vector1i> nonequiv;
//        MapFromVec prod_map_from_keys;
//        get_nonequiv_ids(features_for_map[t1], nonequiv);
//        convert_set_to_mappings(nonequiv, prod_map_from_keys, prod[t1]);
//
//        if (prod[t1].size() > threshold_prod){
//            convert_to_mapped_features_algo1(
//                features_for_map[t1],
//                prod_map_from_keys,
//                prod[t1],
//                mapped_features[t1]
//            );
//        }
//        else {
//            convert_to_mapped_features_algo2(
//                features_for_map[t1],
//                prod_map_from_keys,
//                mapped_features[t1]
//            );
//        }
//    }
//    return 0;
//}
//
//int Features::set_deriv_mappings(){
//
//    prod_deriv.resize(n_type);
//    prod_map_deriv_from_keys.resize(n_type);
//    auto& maps = mapping.get_maps();
//    for (size_t t1 = 0; t1 < n_type; ++t1){
//        auto& maps_type = maps.maps_type[t1];
//        std::set<vector1i> nonequiv;
//        get_nonequiv_deriv_ids(maps_type.features, maps_type, eliminate_conj, nonequiv);
//        convert_set_to_mappings(nonequiv, prod_map_deriv_from_keys[t1], prod_deriv[t1]);
//    }
//    return 0;
//}
//
//
//int Features::set_mapped_features_deriv(){
//
//    mapped_features_deriv.resize(n_type);
//    auto& maps = mapping.get_maps();
//    for (size_t t1 = 0; t1 < n_type; ++t1){
//        auto& maps_type = maps.maps_type[t1];
//        convert_to_mapped_features_deriv_algo2(
//            maps_type.features,
//            prod_map_deriv_from_keys[t1],
//            mapped_features_deriv[t1]
//        );
//    }
//    return 0;
//}
//
//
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
//void Features::compute_prod_anlmtp_deriv(
//    const vector1dc& anlmtp,
//    const int type1,
//    vector1dc& prod_anlmtp_deriv
//){
//    compute_products<dc>(prod_deriv[type1], anlmtp, prod_anlmtp_deriv);
//}


//void Features::compute_prod_features(
//    const vector1d& features,
//    const int type1,
//    vector1d& values
//){
//    poly.compute_prod_features(features, type1, values);
//}



//MapFromVec& Features::get_prod_map_deriv(const int type1){
//    return prod_map_deriv_from_keys[type1];
//}


//MapFromVec& Features::get_prod_features_map(const int type1){
//    return poly.get_prod_features_map(type1);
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

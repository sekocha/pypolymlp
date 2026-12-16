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
    n_variables = set_polynomial(maps, modelp);

    if (use_potential) set_use_polynomial();

    // if (!use_potential) set_prod_functions();

    set_features_real();
}

Features::~Features(){}

void Features::set_single_term(
    Maps& maps,
    const int t1,
    const double coeff,
    const vector1i& global_ids,
    SingleFeature& sfeature,
    DSingleFeature& d_sfeature)
{
    const auto local_ids = maps.nlmtp_global_vec_to_iloc(global_ids, t1);
    SingleTerm single = {coeff, local_ids};
    sfeature.terms.emplace_back(single);

    for (size_t j = 0; j < local_ids.size(); ++j){
        const int head_id = local_ids[j];
        const auto& remaining = erase_a_key(local_ids, j);
        DSingleTerm d_single = {coeff, head_id, remaining};
        d_sfeature.terms.emplace_back(d_single);
    }
}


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

            DSingleFeature d_sfeature;
            d_sfeature.order = order;
            d_sfeature.global_id = global_feature_id;

            for (size_t i = 0; i < lm_list.size(); ++i){
                double coeff = coeff_list[i];
                const auto lm = lm_list[i];
                auto global_ids = maps.nlmtp_vec_to_global(linear.n, lm, tp_comb);
                std::sort(global_ids.begin(), global_ids.end());
                set_single_term(maps, t, coeff, global_ids, sfeature, d_sfeature);

                auto global_ids_c = get_canonical_rep(maps, global_ids);
                auto local_ids_c = maps.nlmtp_global_vec_to_iloc(global_ids_c, t);
                SingleTerm single = {coeff, local_ids_c};
                sfeature_c.terms.emplace_back(single);
            }
            unique(sfeature);
            unique(sfeature_c);
            unique(d_sfeature);

            auto& maps_type = maps.maps_type[t];
            maps_type.features.emplace_back(sfeature);
            maps_type.features_for_calc.emplace_back(sfeature_c);
            maps_type.d_features.emplace_back(d_sfeature);
        }
        ++global_feature_id;
    }

    feature_ids.resize(n_type);
    for (int t1 = 0; t1 < n_type; ++t1){
        const auto& features1 = maps.maps_type[t1].features_for_calc;
        for (size_t i = 0; i < features1.size(); ++i){
            const auto& feat = features1[i];
            if (feat.order <= max_order)
                feature_ids[t1].emplace_back(i);
        }
    }

    return 0;
}

void Features::set_features_real(){

    auto& maps = mapping.get_maps();
    for (int t1 = 0; t1 < n_type; ++t1){
        auto& maps_type = maps.maps_type[t1];
        const auto& features1 = maps_type.features;
        const auto& nlmtp_attrs_real = maps_type.nlmtp_attrs_real;
        for (size_t i = 0; i < features1.size(); ++i){
            auto feat = features1[i];
            std::vector<SingleTerm> terms_real;
            set_terms_real(nlmtp_attrs_real, feat.terms, terms_real);
            feat.terms = terms_real;
            unique(feat);
            maps_type.features_real.emplace_back(feat);
        }

        const auto& d_features1 = maps_type.d_features;
        for (size_t i = 0; i < d_features1.size(); ++i){
            auto d_feat = d_features1[i];
            std::vector<DSingleTerm> terms_real;
            set_terms_real_deriv(nlmtp_attrs_real, d_feat.terms, terms_real);
            d_feat.terms = terms_real;
            unique(d_feat);
            maps_type.d_features_real.emplace_back(d_feat);
        }
    }
}

void Features::set_terms_real(
    const nlmtpAttrRealArray& nlmtp_attrs_real,
    const std::vector<SingleTerm>& terms,
    std::vector<SingleTerm>& terms_real)
{

    int sign;
    SingleTerm single;
    vector1i ids;
    for (auto& t: terms){
        double coeff = t.coeff;
        const auto& complex_ids = t.nlmtp_ids;
        switch (complex_ids.size()){
            case 1: {
                single = {coeff, complex_ids};
                terms_real.emplace_back(single);
                break;
            }
            case 2: {
                const auto& attr1 = nlmtp_attrs_real[complex_ids[0]];
                const auto& attr2 = nlmtp_attrs_real[complex_ids[1]];
                ids = {attr1.real_id, attr2.real_id};
                std::sort(ids.begin(), ids.end());
                sign = attr1.sign_real * attr2.sign_real;
                single = {coeff * sign, ids};
                terms_real.emplace_back(single);

                ids = {attr1.imag_id, attr2.imag_id};
                std::sort(ids.begin(), ids.end());
                sign = - attr1.sign_imag * attr2.sign_imag;
                single = {coeff * sign, ids};
                terms_real.emplace_back(single);
                break;
            }
            case 3: {
                const auto& attr1 = nlmtp_attrs_real[complex_ids[0]];
                const auto& attr2 = nlmtp_attrs_real[complex_ids[1]];
                const auto& attr3 = nlmtp_attrs_real[complex_ids[2]];
                ids = {attr1.real_id, attr2.real_id, attr3.real_id};
                std::sort(ids.begin(), ids.end());
                sign = attr1.sign_real * attr2.sign_real * attr3.sign_real;
                single = {coeff * sign, ids};
                terms_real.emplace_back(single);

                ids = {attr1.real_id, attr2.imag_id, attr3.imag_id};
                std::sort(ids.begin(), ids.end());
                sign = - attr1.sign_real * attr2.sign_imag * attr3.sign_imag;
                single = {coeff * sign, ids};
                terms_real.emplace_back(single);

                ids = {attr1.imag_id, attr2.real_id, attr3.imag_id};
                std::sort(ids.begin(), ids.end());
                sign = - attr1.sign_imag * attr2.sign_real * attr3.sign_imag;
                single = {coeff * sign, ids};
                terms_real.emplace_back(single);

                ids = {attr1.imag_id, attr2.imag_id, attr3.real_id};
                std::sort(ids.begin(), ids.end());
                sign = - attr1.sign_imag * attr2.sign_imag * attr3.sign_real;
                single = {coeff * sign, ids};
                terms_real.emplace_back(single);
                break;
            }
            case 4: {
                const auto& attr1 = nlmtp_attrs_real[complex_ids[0]];
                const auto& attr2 = nlmtp_attrs_real[complex_ids[1]];
                const auto& attr3 = nlmtp_attrs_real[complex_ids[2]];
                const auto& attr4 = nlmtp_attrs_real[complex_ids[3]];

                ids = {attr1.real_id, attr2.real_id, attr3.real_id, attr4.real_id};
                std::sort(ids.begin(), ids.end());
                sign = attr1.sign_real * attr2.sign_real
                     * attr3.sign_real * attr4.sign_real;
                single = {coeff * sign, ids};
                terms_real.emplace_back(single);

                ids = {attr1.real_id, attr2.real_id, attr3.imag_id, attr4.imag_id};
                std::sort(ids.begin(), ids.end());
                sign = - attr1.sign_real * attr2.sign_real
                     * attr3.sign_imag * attr4.sign_imag;
                single = {coeff * sign, ids};
                terms_real.emplace_back(single);

                ids = {attr1.real_id, attr2.imag_id, attr3.real_id, attr4.imag_id};
                std::sort(ids.begin(), ids.end());
                sign = - attr1.sign_real * attr2.sign_imag
                     * attr3.sign_real * attr4.sign_imag;
                single = {coeff * sign, ids};
                terms_real.emplace_back(single);

                ids = {attr1.real_id, attr2.imag_id, attr3.imag_id, attr4.real_id};
                std::sort(ids.begin(), ids.end());
                sign = - attr1.sign_real * attr2.sign_imag
                     * attr3.sign_imag * attr4.sign_real;
                single = {coeff * sign, ids};
                terms_real.emplace_back(single);

                ids = {attr1.imag_id, attr2.real_id, attr3.real_id, attr4.imag_id};
                std::sort(ids.begin(), ids.end());
                sign = - attr1.sign_imag * attr2.sign_real
                     * attr3.sign_real * attr4.sign_imag;
                single = {coeff * sign, ids};
                terms_real.emplace_back(single);

                ids = {attr1.imag_id, attr2.real_id, attr3.imag_id, attr4.real_id};
                std::sort(ids.begin(), ids.end());
                sign = - attr1.sign_imag * attr2.sign_real
                     * attr3.sign_imag * attr4.sign_real;
                single = {coeff * sign, ids};
                terms_real.emplace_back(single);

                ids = {attr1.imag_id, attr2.imag_id, attr3.real_id, attr4.real_id};
                std::sort(ids.begin(), ids.end());
                sign = - attr1.sign_imag * attr2.sign_imag
                     * attr3.sign_real * attr4.sign_real;
                single = {coeff * sign, ids};
                terms_real.emplace_back(single);

                ids = {attr1.imag_id, attr2.imag_id, attr3.imag_id, attr4.imag_id};
                std::sort(ids.begin(), ids.end());
                sign = attr1.sign_imag * attr2.sign_imag
                     * attr3.sign_imag * attr4.sign_imag;
                single = {coeff * sign, ids};
                terms_real.emplace_back(single);
                break;
            }
        }
    }
    // TODO: Implement features_real_for_calc
}

void Features::set_terms_real_deriv(
    const nlmtpAttrRealArray& nlmtp_attrs_real,
    const std::vector<DSingleTerm>& terms,
    std::vector<DSingleTerm>& terms_real)
{

    int sign;
    DSingleTerm single;
    vector1i ids;
    for (auto& t: terms){
        double coeff = t.coeff;
        const int head_id = t.head_id;
        const auto& complex_ids = t.nlmtp_ids;
        switch (complex_ids.size()){
            case 1: {
                single = {coeff, head_id, complex_ids};
                terms_real.emplace_back(single);
                break;
            }
            case 2: {
                const auto& attr1 = nlmtp_attrs_real[complex_ids[0]];
                const auto& attr2 = nlmtp_attrs_real[complex_ids[1]];
                ids = {attr1.real_id, attr2.real_id};
                std::sort(ids.begin(), ids.end());
                sign = attr1.sign_real * attr2.sign_real;
                single = {coeff * sign, head_id, ids};
                terms_real.emplace_back(single);

                ids = {attr1.imag_id, attr2.imag_id};
                std::sort(ids.begin(), ids.end());
                sign = - attr1.sign_imag * attr2.sign_imag;
                single = {coeff * sign, head_id, ids};
                terms_real.emplace_back(single);
                break;
            }
            case 3: {
                const auto& attr1 = nlmtp_attrs_real[complex_ids[0]];
                const auto& attr2 = nlmtp_attrs_real[complex_ids[1]];
                const auto& attr3 = nlmtp_attrs_real[complex_ids[2]];
                ids = {attr1.real_id, attr2.real_id, attr3.real_id};
                std::sort(ids.begin(), ids.end());
                sign = attr1.sign_real * attr2.sign_real * attr3.sign_real;
                single = {coeff * sign, head_id, ids};
                terms_real.emplace_back(single);

                ids = {attr1.real_id, attr2.imag_id, attr3.imag_id};
                std::sort(ids.begin(), ids.end());
                sign = - attr1.sign_real * attr2.sign_imag * attr3.sign_imag;
                single = {coeff * sign, head_id, ids};
                terms_real.emplace_back(single);

                ids = {attr1.imag_id, attr2.real_id, attr3.imag_id};
                std::sort(ids.begin(), ids.end());
                sign = - attr1.sign_imag * attr2.sign_real * attr3.sign_imag;
                single = {coeff * sign, head_id, ids};
                terms_real.emplace_back(single);

                ids = {attr1.imag_id, attr2.imag_id, attr3.real_id};
                std::sort(ids.begin(), ids.end());
                sign = - attr1.sign_imag * attr2.sign_imag * attr3.sign_real;
                single = {coeff * sign, head_id, ids};
                terms_real.emplace_back(single);
                break;
            }
            //case 4: {
            //    const auto& attr1 = nlmtp_attrs_real[complex_ids[0]];
            //    const auto& attr2 = nlmtp_attrs_real[complex_ids[1]];
            //    const auto& attr3 = nlmtp_attrs_real[complex_ids[2]];
            //    const auto& attr4 = nlmtp_attrs_real[complex_ids[3]];

            //    ids = {attr1.real_id, attr2.real_id, attr3.real_id, attr4.real_id};
            //    std::sort(ids.begin(), ids.end());
            //    sign = attr1.sign_real * attr2.sign_real
            //         * attr3.sign_real * attr4.sign_real;
            //    single = {coeff * sign, ids};
            //    terms_real.emplace_back(single);

            //    ids = {attr1.real_id, attr2.real_id, attr3.imag_id, attr4.imag_id};
            //    std::sort(ids.begin(), ids.end());
            //    sign = - attr1.sign_real * attr2.sign_real
            //         * attr3.sign_imag * attr4.sign_imag;
            //    single = {coeff * sign, ids};
            //    terms_real.emplace_back(single);

            //    ids = {attr1.real_id, attr2.imag_id, attr3.real_id, attr4.imag_id};
            //    std::sort(ids.begin(), ids.end());
            //    sign = - attr1.sign_real * attr2.sign_imag
            //         * attr3.sign_real * attr4.sign_imag;
            //    single = {coeff * sign, ids};
            //    terms_real.emplace_back(single);

            //    ids = {attr1.real_id, attr2.imag_id, attr3.imag_id, attr4.real_id};
            //    std::sort(ids.begin(), ids.end());
            //    sign = - attr1.sign_real * attr2.sign_imag
            //         * attr3.sign_imag * attr4.sign_real;
            //    single = {coeff * sign, ids};
            //    terms_real.emplace_back(single);

            //    ids = {attr1.imag_id, attr2.real_id, attr3.real_id, attr4.imag_id};
            //    std::sort(ids.begin(), ids.end());
            //    sign = - attr1.sign_imag * attr2.sign_real
            //         * attr3.sign_real * attr4.sign_imag;
            //    single = {coeff * sign, ids};
            //    terms_real.emplace_back(single);

            //    ids = {attr1.imag_id, attr2.real_id, attr3.imag_id, attr4.real_id};
            //    std::sort(ids.begin(), ids.end());
            //    sign = - attr1.sign_imag * attr2.sign_real
            //         * attr3.sign_imag * attr4.sign_real;
            //    single = {coeff * sign, ids};
            //    terms_real.emplace_back(single);

            //    ids = {attr1.imag_id, attr2.imag_id, attr3.real_id, attr4.real_id};
            //    std::sort(ids.begin(), ids.end());
            //    sign = - attr1.sign_imag * attr2.sign_imag
            //         * attr3.sign_real * attr4.sign_real;
            //    single = {coeff * sign, ids};
            //    terms_real.emplace_back(single);

            //    ids = {attr1.imag_id, attr2.imag_id, attr3.imag_id, attr4.imag_id};
            //    std::sort(ids.begin(), ids.end());
            //    sign = attr1.sign_imag * attr2.sign_imag
            //         * attr3.sign_imag * attr4.sign_imag;
            //    single = {coeff * sign, ids};
            //    terms_real.emplace_back(single);
            //    break;
            //}
        }
    }
    // TODO: Implement features_real_for_calc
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

/*
int Features::set_prod_functions(){

    attrs.resize(n_type);
    auto& maps = mapping.get_maps();
    for (int t1 = 0; t1 < n_type; ++t1){
        auto& maps_type = maps.maps_type[t1];
        auto& attrs1 = attrs[t1];
        const auto& features = maps_type.features_for_calc;
        const auto& d_features = maps_type.d_features;
        for (size_t f_id = 0; f_id < features.size(); ++f_id){
            const auto& sfeature = features[f_id];
            const auto& dfeature = d_features[f_id];

            //if (max_order < 3 or sfeature.order < 3) continue;
            //DComputeProd3 dcomp3(dfeature);
            //attrs1.d_compute_prod3.emplace_back(dcomp3);
            //attrs1.feature_ids3.emplace_back(f_id);

            //if (max_order < 4 or sfeature.order < 4) continue;
            //ComputeProd4 comp4(sfeature);
            //attrs1.compute_prod4.emplace_back(comp4);
            //attrs1.feature_ids4.emplace_back(f_id);

            //DComputeProd4 dcomp4(dfeature);
            //attrs1.d_compute_prod4.emplace_back(dcomp4);
            //attrs1.feature_ids4.emplace_back(f_id);

            // if (max_order < 5 or sfeature.order < 5) continue;
            // ComputeProd5 comp5(sfeature);
            // attrs1.compute_prod5.emplace_back(comp5);
            // attrs1.feature_ids5.emplace_back(f_id);

            // //ComputeProd5 dcomp5(dfeature);
            // //attrs1._compute_prod5.emplace_back(dcomp5);

            // if (max_order < 6 or sfeature.order < 6) continue;
            // ComputeProd6 comp6(sfeature);
            // attrs1.compute_prod6.emplace_back(comp6);
            // attrs1.feature_ids6.emplace_back(f_id);

            // //ComputeProd6 dcomp6(dfeature);
            // //attrs1._compute_prod6.emplace_back(dcomp6);

            // if (max_order < 7 or sfeature.order < 7) continue;
            // ComputeProd7 comp7(sfeature);
            // attrs1.compute_prod7.emplace_back(comp7);
            // attrs1.feature_ids7.emplace_back(f_id);

            // //ComputeProd7 dcomp7(dfeature);
            // //attrs1._compute_prod7.emplace_back(dcomp7);

            // if (max_order < 8 or sfeature.order < 8) continue;
            // ComputeProd8 comp8(sfeature);
            // attrs1.compute_prod8.emplace_back(comp8);
            // attrs1.feature_ids8.emplace_back(f_id);

            // //ComputeProd8 dcomp8(dfeature);
            // //attrs1._compute_prod8.emplace_back(dcomp8);
        }
    }
    return 0;
}
*/

void Features::compute_features(
    const vector1d& anlmtp,
    const int type1,
    vector1d& feature_values
){
    auto& maps = mapping.get_maps();
    const auto& features1 = maps.maps_type[type1].features_real;
    feature_values = vector1d(features1.size(), 0.0);

    for (const int i : feature_ids[type1]){
        const auto& feat = features1[i];
        double val = 0.0;
        for (const auto& sterm : feat.terms) {
            double prod = compute_product<double>(sterm.nlmtp_ids, anlmtp);
            val += sterm.coeff * prod;
        }
        feature_values[i] = val;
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

    for (const int i : feature_ids[type1]){
        const auto& feat = features1[i];
        double val = 0.0;
        for (const auto& sterm : feat.terms) {
            double prod = compute_product_real(sterm.nlmtp_ids, anlmtp);
            val += sterm.coeff * prod;
        }
        feature_values[i] = val;
    }

    /*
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
    */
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
    const int n_features = d_features1.size();
    const int n_col = anlmtp_dfx[0].size();

    dn_dfx.resize(n_features);
    dn_dfy.resize(n_features);
    dn_dfz.resize(n_features);
    dn_ds.resize(n_features);

    const size_t n_head = anlmtp_dfx.size();
    vector1dc lc_buf(n_head);
    vector1i active_heads;
    vector1b is_active(n_head, false);
    active_heads.reserve(n_head);

    for (size_t i = 0; i < n_features; ++i) {
        const auto& dfeat = d_features1[i];
        // if (dfeat.order > 3) continue;

        for (const auto& sterm : dfeat.terms) {
            const dc prod = compute_product<dc>(sterm.nlmtp_ids, anlmtp);
            const dc val = sterm.coeff * prod;
            const int h = sterm.head_id;
            if (!is_active[h]) {
                is_active[h] = true;
                lc_buf[h] = val;
                active_heads.push_back(h);
            } else {
                lc_buf[h] += val;
            }
        }

        auto& dvals_x = dn_dfx[i];
        auto& dvals_y = dn_dfy[i];
        auto& dvals_z = dn_dfz[i];
        dvals_x.assign(n_col, 0.0);
        dvals_y.assign(n_col, 0.0);
        dvals_z.assign(n_col, 0.0);
        double ds_buf[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

        for (const int head_id : active_heads) {
            const dc val = lc_buf[head_id];
            is_active[head_id] = false;
            if (fabs(val.real()) < 1e-20 && fabs(val.imag()) < 1e-20) continue;

            const auto& adx = anlmtp_dfx[head_id];
            const auto& ady = anlmtp_dfy[head_id];
            const auto& adz = anlmtp_dfz[head_id];
            const auto& ads = anlmtp_ds[head_id];
            for (int c = 0; c < n_col; ++c) dvals_x[c] += prod_real(adx[c], val);
            for (int c = 0; c < n_col; ++c) dvals_y[c] += prod_real(ady[c], val);
            for (int c = 0; c < n_col; ++c) dvals_z[c] += prod_real(adz[c], val);
            for (int c = 0; c < 6; ++c)     ds_buf[c] += prod_real(ads[c], val);
        }
        dn_ds[i].assign(ds_buf, ds_buf + 6);
        active_heads.clear();
    }
    // if (max_order < 4) return;
    // auto& attrs1 = attrs[type1];

    // auto& compute_prod4 = attrs1.d_compute_prod4;
    // auto& feature_ids4 = attrs1.feature_ids4;
    // vector1d dvals_x, dvals_y, dvals_z, dvals_s;
    // for (int i = 0; i < compute_prod4.size(); ++i){
    //     auto& prod_obj = compute_prod4[i];
    //     prod_obj.compute_real(
    //         anlmtp, anlmtp_dfx, anlmtp_dfy, anlmtp_dfz, anlmtp_ds,
    //         dvals_x, dvals_y, dvals_z, dvals_s);

    //     const int f_id = feature_ids4[i];
    //     dn_dfx[f_id] = dvals_x;
    //     dn_dfy[f_id] = dvals_y;
    //     dn_dfz[f_id] = dvals_z;
    //     dn_ds[f_id] = dvals_s;
    // }
}

void Features::release_memory(){
    auto& maps = mapping.get_maps();
    maps.clear();
}

Maps& Features::get_maps() { return mapping.get_maps(); }

const int Features::get_n_variables() const {
    return n_variables;
}

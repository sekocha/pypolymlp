/****************************************************************************

        Copyright (C) 2024 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

*****************************************************************************/

/*****************************************************************************

        PotentialModel: [PotentialTerm1, PotentialTerm2, ...]

        PotentialTerm: anlmtp[head_key] * prod_anlmtp[prod_key]
                                        * feature[feature_key1]
                                        * feature[feature_key2]
                                        * ...

*****************************************************************************/

#include "polymlp_potential.h"
#include <chrono>



Potential::Potential(){}

Potential::Potential(const feature_params& fp, const vector1d& pot){

    f_obj = Features(fp, true);
    n_type = fp.n_type;

    set_force_terms(pot);
    set_potential_attrs(pot);
}

Potential::~Potential(){}

int Potential::set_force_terms(const vector1d& pot){

    auto& maps = f_obj.get_maps();
    set_force_terms_(force_terms1, force_terms2, force_terms3, maps, n_type, pot);
    return 0;
}


int Features::set_potential_attrs(){

    auto& maps = mapping.get_maps();
    for (int t1 = 0; t1 < n_type; ++t1){
        auto& maps_type = maps.maps_type[t1];
        for (auto& sfeature: maps_type.d_features){
            DSingleFeature d_feature_noconj(sfeature);
            for (auto& term: d_feature_noconj.terms){
                if (!maps_type.is_conj(term.head_id))
                    term.head_id = maps_type.get_noconj_id(term.head_id);
            }
            maps_type.d_features_noconj.emplace_back(d_feature_noconj);
        }
    }
    return 0;
}


int Potential::set_potential_attrs(const vector1d& pot){

    auto& maps = f_obj.get_maps();
    compute_prod.resize(n_type);
    for (int t1 = 0; t1 < n_type; ++t1){
        auto& maps_type = maps.maps_type[t1];
        const int n_head_ids = maps_type.nlmtp_attrs_noconj.size();

        MultipleFeatures accum_target(n_head_ids);
        for (auto& sfeature: maps_type.d_features){
            const double pot_coeff = pot[sfeature.global_id];
            DSingleFeature d_feature_noconj(sfeature);

            for (auto& term: d_feature_noconj.terms){
                const int head_id = term.head_id;
                if (maps_type.is_conj(head_id)) continue;

                const int head_id_noconj = maps_type.get_noconj_id(head_id);
                term.head_id = head_id_noconj;

                SingleTerm single = {pot_coeff * term.coeff, term.nlmtp_ids};
                accum_target[head_id_noconj].terms.emplace_back(single);
            }
        }
        compute_prod[t1] = PotentialProd(accum_target);
        //for (const auto& acc: accum_target){
        //    ComputePotentialProd comp(acc);
        //    compute_prod[t1].emplace_back(comp);
        //}
    }
    return 0;
}

void Potential::compute_sum(
    const vector1dc& anlmtp,
    const int type1,
    vector1dc& prod_sum_e,
    vector1dc& prod_sum_f
){
    vector1d feature_vals;
    auto start1 = std::chrono::high_resolution_clock::now();
    f_obj.compute_features(anlmtp, type1, feature_vals);
    auto end1 = std::chrono::high_resolution_clock::now();

    auto& maps = f_obj.get_maps();
    const auto& maps_type = maps.maps_type[type1];

    const int nlmtp_size = maps_type.nlmtp_attrs_noconj.size();
    prod_sum_e.resize(nlmtp_size);
    prod_sum_f.resize(nlmtp_size);

    const auto& d_features = maps_type.d_features_noconj;
    const int n_features = d_features.size();
    std::vector<Term1> fterms1;
    const auto& fterms2 = force_terms2[type1];
    const auto& fterms3 = force_terms3[type1];

    auto start2 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < n_features; ++i) {
        const auto& d_features_i = d_features[i];
        if (!d_features_i.use_polynomial)
            continue;

        double sum_e, sum_f;
        compute_polynomial_sum(
            fterms1, fterms2[i], fterms3[i], feature_vals, sum_e, sum_f);

        const double order_inv = d_features_i.order;
        std::unordered_map<int, dc> sum_inv(0.0);
        for (auto& term: d_features_i.terms){
            dc prod = term.coeff * compute_product<dc>(term.nlmtp_ids, anlmtp);
            sum_inv[term.head_id] += prod;
        }
        for (auto& sum: sum_inv){
            prod_sum_f[sum.first] += sum_f * sum.second;
            prod_sum_e[sum.first] += (sum_e / order_inv) * (sum.second);
        }
    }
    auto end2 = std::chrono::high_resolution_clock::now();

    auto start3 = std::chrono::high_resolution_clock::now();

    auto& compute_prod_t = compute_prod[type1];
    vector1dc vec;
    compute_prod_t.compute(anlmtp, vec);
    for (int i = 0; i < vec.size(); ++i){
        prod_sum_f[i] += vec[i];
        prod_sum_e[i] += vec[i];
    }
    //for (int nlmtp = 0; nlmtp < nlmtp_size; ++nlmtp) {
    //    dc prod = compute_prod_t[nlmtp].compute(anlmtp);
    //    prod_sum_f[nlmtp] += prod;
    //    prod_sum_e[nlmtp] += prod;
    //}
    auto end3 = std::chrono::high_resolution_clock::now();

    auto duration1 = std::chrono::duration_cast<std::chrono::microseconds>(end1 - start1);
    auto duration2 = std::chrono::duration_cast<std::chrono::microseconds>(end2 - start2);
    auto duration3 = std::chrono::duration_cast<std::chrono::microseconds>(end3 - start3);
    //std::cout << duration1.count() << " " << duration2.count() << " " << duration3.count()<< std::endl;

}


int Potential::convert_unit(const double energy_conv){
    convert_unit_(force_terms1, force_terms2, force_terms3, energy_conv);
    return 0;
}

Maps& Potential::get_maps() { return f_obj.get_maps(); }

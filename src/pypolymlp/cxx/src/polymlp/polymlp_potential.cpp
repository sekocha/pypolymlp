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

int Potential::set_potential_attrs(const vector1d& pot){

    auto& maps = f_obj.get_maps();
    compute_prod.resize(n_type);

    for (int t1 = 0; t1 < n_type; ++t1){
        auto& maps_type = maps.maps_type[t1];
        const int n_head_ids = maps_type.nlmtp_attrs_noconj.size();
        MultipleFeatures accum_target(n_head_ids);
        for (const auto& d_feature: maps_type.d_features){
            const double pot_coeff = pot[d_feature.global_id];
            for (const auto& term: d_feature.terms){
                const int head_id = term.head_id;
                if (maps_type.is_conj(head_id))
                    continue;

                const int head_id_noconj = maps_type.get_noconj_id(head_id);
                SingleTerm single = {pot_coeff * term.coeff, term.nlmtp_ids};
                accum_target[head_id_noconj].terms.emplace_back(single);
            }
        }

        const auto& nlmtp_attrs_noconj = maps_type.nlmtp_attrs_noconj;
        for (int nlmtp_id = 0; nlmtp_id < n_head_ids; ++nlmtp_id){
            int n_id = nlmtp_attrs_noconj[nlmtp_id].n_id;
            accum_target[nlmtp_id].n_id = n_id;
        }
        compute_prod[t1] = ComputeProd(accum_target);

        int feature_id = 0;
        std::vector<std::vector<Term2>> fterms_rev2;
        std::vector<std::vector<Term3>> fterms_rev3;
        for (const auto& d_feature: maps_type.d_features){
            if (!d_feature.use_polynomial){
                ++feature_id;
                continue;
            }
            DSingleFeature d_feature_noconj = {
                std::vector<DSingleTerm>{},
                d_feature.order,
                d_feature.global_id,
                d_feature.use_polynomial,
                feature_id,
                d_feature.n_id,
            };
            for (auto& term: d_feature.terms){
                const int head_id = term.head_id;
                if (maps_type.is_conj(head_id))
                    continue;

                const int head_id_noconj = maps_type.get_noconj_id(head_id);
                DSingleTerm d_single = {term.coeff, head_id_noconj, term.nlmtp_ids};
                d_feature_noconj.terms.emplace_back(d_single);
            }
            unique(d_feature_noconj);
            maps_type.d_features_noconj.emplace_back(d_feature_noconj);

            if (force_terms2[t1].size() > 0)
                fterms_rev2.emplace_back(force_terms2[t1][feature_id]);
            if (force_terms3[t1].size() > 0)
                fterms_rev3.emplace_back(force_terms3[t1][feature_id]);
            ++feature_id;
        }
        force_terms2[t1] = fterms_rev2;
        force_terms3[t1] = fterms_rev3;
    }
    return 0;
}

void Potential::compute_sum(
    const vector1d& anlmtp,
    const int type1,
    vector1dc& prod_sum_e,
    vector1dc& prod_sum_f
){
    auto& maps = f_obj.get_maps();
    auto& maps_type = maps.maps_type[type1];
    const int nlmtp_size = maps_type.nlmtp_attrs_noconj.size();
    prod_sum_e = vector1dc(nlmtp_size, 0.0);
    prod_sum_f = vector1dc(nlmtp_size, 0.0);

    //auto t1 = std::chrono::high_resolution_clock::now();

    auto& compute_prod_t = compute_prod[type1];
    compute_prod_t.compute(anlmtp, prod_sum_e, prod_sum_f);

    auto t2 = std::chrono::high_resolution_clock::now();

    vector1d feature_vals;
    f_obj.compute_features(anlmtp, type1, feature_vals);

    auto t3 = std::chrono::high_resolution_clock::now();

    const auto& d_features = maps_type.d_features_noconj;
    /*
    accumulate_polynomial_sums(
        d_features,
        force_terms2[type1],
        force_terms3[type1],
        feature_vals,
        anlmtp,
        prod_sum_e,
        prod_sum_f);
    */

    //auto t4 = std::chrono::high_resolution_clock::now();

    //auto dur1 = std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1);
    auto dur2 = std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2);
    //auto dur3 = std::chrono::duration_cast<std::chrono::nanoseconds>(t4 - t3);
    //std::cout << dur1.count() << " " << dur2.count() << " "
    //    << dur3.count() << std::endl;
    std::cout << dur2.count() << " " << std::endl;

}


void Potential::compute_sum(
    const vector1dc& anlmtp,
    const int type1,
    vector1dc& prod_sum_e,
    vector1dc& prod_sum_f
){
    auto& maps = f_obj.get_maps();
    auto& maps_type = maps.maps_type[type1];
    const int nlmtp_size = maps_type.nlmtp_attrs_noconj.size();
    prod_sum_e = vector1dc(nlmtp_size, 0.0);
    prod_sum_f = vector1dc(nlmtp_size, 0.0);

    //auto t1 = std::chrono::high_resolution_clock::now();

    auto& compute_prod_t = compute_prod[type1];
    compute_prod_t.compute(anlmtp, prod_sum_e, prod_sum_f);

    //auto t2 = std::chrono::high_resolution_clock::now();

    vector1d feature_vals;
    f_obj.compute_features(anlmtp, type1, feature_vals);

    //auto t3 = std::chrono::high_resolution_clock::now();

    const auto& d_features = maps_type.d_features_noconj;
    accumulate_polynomial_sums(
        d_features,
        force_terms2[type1],
        force_terms3[type1],
        feature_vals,
        anlmtp,
        prod_sum_e,
        prod_sum_f);

    //auto t4 = std::chrono::high_resolution_clock::now();

    //auto dur1 = std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1);
    //auto dur2 = std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2);
    //auto dur3 = std::chrono::duration_cast<std::chrono::nanoseconds>(t4 - t3);
    //std::cout << dur1.count() << " " << dur2.count() << " "
    //    << dur3.count() << std::endl;

}

void Potential::accumulate_polynomial_sums(
    const DMultipleFeatures& d_features,
    const std::vector<std::vector<Term2>>& fterms2,
    const std::vector<std::vector<Term3>>& fterms3,
    const vector1d& feature_vals,
    const vector1dc& anlmtp,
    vector1dc& prod_sum_e,
    vector1dc& prod_sum_f)
{
    /******************************************************
    // Original simple code.
    for (size_t i = 0; i < n_features; ++i) {
        const auto& feat = d_features[i];
        double sum_e, sum_f;
        compute_polynomial_sum(
            {}, fterms2[i], fterms3[i], feature_vals, sum_e, sum_f);
        const double order = feat.order;
        double sum_e_order = sum_e / order;
        for (auto& term: feat.terms){
            double sum_e_rev = term.coeff * sum_e_order;
            double sum_f_rev = term.coeff * sum_f;
            dc prod = compute_product<dc>(term.nlmtp_ids, anlmtp);
            prod_sum_f[term.head_id] += sum_f_rev * prod;
            prod_sum_e[term.head_id] += sum_e_rev * prod;
        }
    }
    **********************************************************/

    const size_t n_features = d_features.size();
    const dc* __restrict a  = anlmtp.data();
    dc* __restrict pe_ptr   = prod_sum_e.data();
    dc* __restrict pf_ptr   = prod_sum_f.data();

    for (size_t i = 0; i < n_features; ++i) {
        const auto& feat = d_features[i];
        double sum_e = 0.0, sum_f = 0.0;
        compute_polynomial_sum(
            {}, fterms2[i], fterms3[i], feature_vals, sum_e, sum_f);

        if (std::abs(sum_e) < 1e-20 && std::abs(sum_f) < 1e-20) continue;

        const double sum_e_order = sum_e / feat.order;
        for (const auto& term : feat.terms) {
            const double sum_e_rev = term.coeff * sum_e_order;
            const double sum_f_rev = term.coeff * sum_f;

            const dc prod = compute_product<dc>(
                term.nlmtp_ids.data(), term.nlmtp_ids.size(), a);
            const double pr = prod.real();
            const double pi = prod.imag();

            dc& pe = pe_ptr[term.head_id];
            dc& pf = pf_ptr[term.head_id];
            pe = dc(pe.real() + sum_e_rev * pr, pe.imag() + sum_e_rev * pi);
            pf = dc(pf.real() + sum_f_rev * pr, pf.imag() + sum_f_rev * pi);
        }
    }
}

int Potential::convert_unit(const double energy_conv){
    convert_unit_(force_terms1, force_terms2, force_terms3, energy_conv);
    return 0;
}

Maps& Potential::get_maps() { return f_obj.get_maps(); }

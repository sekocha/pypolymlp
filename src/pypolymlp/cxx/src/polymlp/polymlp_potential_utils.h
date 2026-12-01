/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

*****************************************************************************/

#ifndef __POLYMLP_POTENTIAL_UTILS
#define __POLYMLP_POTENTIAL_UTILS

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"


inline int set_force_terms_(
    std::vector<std::vector<std::vector<Term1>>>& force_terms1,
    std::vector<std::vector<std::vector<Term2>>>& force_terms2,
    std::vector<std::vector<std::vector<Term3>>>& force_terms3,
    Maps& maps,
    const int n_type,
    const vector1d& pot
){
    force_terms1.resize(n_type);
    force_terms2.resize(n_type);
    force_terms3.resize(n_type);
    for (int t1 = 0; t1 < n_type; ++t1){
        auto& maps_type = maps.maps_type[t1];
        const int n_features = maps_type.get_n_features();
        force_terms1[t1].resize(n_features);
        force_terms2[t1].resize(n_features);
        force_terms3[t1].resize(n_features);

        const auto& polynomial = maps_type.polynomial;
        for (const auto& term: polynomial){
            const double coeff = pot[term.global_id];
            const int n_prods = term.local_ids.size();
            int feature_id;
            if (n_prods == 1){
                feature_id = term.local_ids[0];
                Term1 term_add = {coeff};
                force_terms1[t1][feature_id].emplace_back(term_add);
            }
            else if (n_prods == 2){
                feature_id = term.local_ids[0];
                Term2 term_add = {coeff, term.local_ids[1]};
                force_terms2[t1][feature_id].emplace_back(term_add);

                feature_id = term.local_ids[1];
                term_add = {coeff, term.local_ids[0]};
                force_terms2[t1][feature_id].emplace_back(term_add);
            }
            else if (n_prods == 3){
                feature_id = term.local_ids[0];
                Term3 term_add = {coeff, term.local_ids[1], term.local_ids[2]};
                force_terms3[t1][feature_id].emplace_back(term_add);

                feature_id = term.local_ids[1];
                term_add = {coeff, term.local_ids[0], term.local_ids[2]};
                force_terms3[t1][feature_id].emplace_back(term_add);

                feature_id = term.local_ids[2];
                term_add = {coeff, term.local_ids[0], term.local_ids[1]};
                force_terms3[t1][feature_id].emplace_back(term_add);
            }
        }
    }
    return 0;
}

inline void compute_polynomial_sum(
    const std::vector<Term1>& t1,
    const std::vector<Term2>& t2,
    const std::vector<Term3>& t3,
    const vector1d& features,
    double& sum_e,
    double& sum_f)
{
    double sum_f1 = 0.0;
    double sum_f2 = 0.0;
    double sum_f3 = 0.0;
    for (const auto& term : t1) {
        sum_f1 += term.coeff;
    }
    for (const auto& term : t2) {
        sum_f2 += term.coeff * features[term.local_id1];
    }
    for (const auto& term : t3) {
        sum_f3 += term.coeff
              * features[term.local_id1]
              * features[term.local_id2];
    }
    sum_e = (sum_f1 + sum_f2 / 2.0 + sum_f3 / 3.0);
    sum_f = (sum_f1 + sum_f2 + sum_f3);
}


inline int convert_unit_(
    std::vector<std::vector<std::vector<Term1>>>& force_terms1,
    std::vector<std::vector<std::vector<Term2>>>& force_terms2,
    std::vector<std::vector<std::vector<Term3>>>& force_terms3,
    const double energy_conv
){

    for (auto& terms_t: force_terms1){
        for (auto& terms_f: terms_t){
            for (auto& term: terms_f){
                term.coeff *= energy_conv;
            }
        }
    }
    for (auto& terms_t: force_terms2){
        for (auto& terms_f: terms_t){
            for (auto& term: terms_f){
                term.coeff *= energy_conv;
            }
        }
    }
    for (auto& terms_t: force_terms3){
        for (auto& terms_f: terms_t){
            for (auto& term: terms_f){
                term.coeff *= energy_conv;
            }
        }
    }
    return 0;
}


#endif

/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

*****************************************************************************/


#include "polymlp_features_utils.h"


vector1i get_canonical_rep(MapsType& maps_type, const vector1i& local_ids){
    /*
        Get canonical representation by using
        real(a_l1m1 * a_l2m2 * ...) = real(a_l1m-1 * a_l2m-2 * ...).
        The sum of {m} must be zero in all invariants,
        so the coefficient (-1)^{m1+m2+..} becomes 1.
    */
    auto ids1 = local_ids;
    std::sort(ids1.begin(), ids1.end());
    vector1i ids2;
    for (const auto& id: ids1)
         ids2.emplace_back(maps_type.get_conj_id(id));
    std::sort(ids2.begin(), ids2.end());
    std::set<vector1i> sort;
    sort.insert(ids1);
    sort.insert(ids2);
    const auto& rep = *sort.begin();
    return rep;
}

int set_polynomial(Maps& maps, ModelParams& modelp){
    const int n_linear_features = modelp.get_n_linear_features();
    const auto& comb2 = modelp.get_comb2();
    const auto& comb3 = modelp.get_comb3();
    int n_variables = n_linear_features + comb2.size() + comb3.size();
    int n_type = maps.get_n_type();

    int c1, c2, c3, begin;
    for (int type1 = 0; type1 < n_type; ++type1){
        auto& polynomial = maps.maps_type[type1].polynomial;

        int local_id(0);
        std::unordered_map<int,int> map1;
        for (const auto& i: modelp.get_comb1_indices(type1)){
            PolynomialTerm pterm = {i, vector1i{local_id}};
            polynomial.emplace_back(pterm);
            map1[i] = local_id;
            ++local_id;
        }
        begin = n_linear_features;
        for (const auto& i: modelp.get_comb2_indices(type1)){
            c1 = comb2[i][0], c2 = comb2[i][1];
            PolynomialTerm pterm = {begin + i, vector1i{map1[c1], map1[c2]}};
            polynomial.emplace_back(pterm);
        }
        begin = n_linear_features + comb2.size();
        for (const auto& i: modelp.get_comb3_indices(type1)){
            c1 = comb3[i][0], c2 = comb3[i][1], c3 = comb3[i][2];
            PolynomialTerm pterm = {
                begin + i, vector1i{map1[c1], map1[c2], map1[c3]}
            };
            polynomial.emplace_back(pterm);
        }
    }
    return n_variables;
}

void unique(SingleFeature& sfeature){
    /* Original code.
    std::set<vector1i> uniq;
    MapFromVec map;
    for (const auto& term: sfeature.terms){
        uniq.insert(term.nlmtp_ids);
    }
    vector2i uniq_vec(uniq.begin(), uniq.end());

    int i = 0;
    for (const auto& ids: uniq){
        map[ids] = i;
        ++i;
    }

    std::unordered_map<int, double> smap;
    for (const auto& term: sfeature.terms){
        const int prod_id = map[term.nlmtp_ids];
        if (smap.count(prod_id) == 0)
            smap[prod_id] = term.coeff;
        else
            smap[prod_id] += term.coeff;
    }

    sfeature.terms.clear();
    for (auto& m: smap){
        SingleTerm single = {m.second, uniq_vec[m.first]};
        sfeature.terms.emplace_back(single);
    }
    */

    if (!sfeature.terms.empty()) {
        std::sort(sfeature.terms.begin(), sfeature.terms.end(),
                [](const SingleTerm& a, const SingleTerm& b) {
                return a.nlmtp_ids < b.nlmtp_ids;
                });

        size_t write_idx = 0;
        for (size_t read_idx = 1; read_idx < sfeature.terms.size(); ++read_idx) {
            if (sfeature.terms[read_idx].nlmtp_ids
                == sfeature.terms[write_idx].nlmtp_ids) {
                sfeature.terms[write_idx].coeff += sfeature.terms[read_idx].coeff;
            } else {
                ++write_idx;
                if (write_idx != read_idx) {
                    sfeature.terms[write_idx] = std::move(sfeature.terms[read_idx]);
                }
            }
        }
        sfeature.terms.resize(write_idx + 1);
    }
}

void unique(DSingleFeature& sfeature){

    /* Origninal code
    std::set<vector1i> uniq;
    MapFromVec map;
    for (const auto& term: sfeature.terms){
        uniq.insert(term.nlmtp_ids);
    }
    vector2i uniq_vec(uniq.begin(), uniq.end());

    int i = 0;
    for (const auto& ids: uniq){
        map[ids] = i;
        ++i;
    }

    std::unordered_map<vector1i, double, HashVI> smap;
    for (const auto& term: sfeature.terms){
        const int prod_id = map[term.nlmtp_ids];
        vector1i key = {term.head_id, prod_id};
        if (smap.count(key) == 0)
            smap[key] = term.coeff;
        else
            smap[key] += term.coeff;
    }

    sfeature.terms.clear();
    for (auto& m: smap){
        DSingleTerm single = {m.second, m.first[0], uniq_vec[m.first[1]]};
        sfeature.terms.emplace_back(single);
    }
    */

    if (!sfeature.terms.empty()) {
        std::sort(sfeature.terms.begin(), sfeature.terms.end(),
                [](const DSingleTerm& a, const DSingleTerm& b) {
                if (a.head_id != b.head_id) {
                return a.head_id < b.head_id;
                }
                return a.nlmtp_ids < b.nlmtp_ids;
                });

        size_t write_idx = 0;
        for (size_t read_idx = 1; read_idx < sfeature.terms.size(); ++read_idx) {
            if (sfeature.terms[read_idx].head_id
                == sfeature.terms[write_idx].head_id
                && sfeature.terms[read_idx].nlmtp_ids
                == sfeature.terms[write_idx].nlmtp_ids) {
                sfeature.terms[write_idx].coeff += sfeature.terms[read_idx].coeff;
            }
            else {
                ++write_idx;
                if (write_idx != read_idx) {
                    sfeature.terms[write_idx] = std::move(sfeature.terms[read_idx]);
                }
            }
        }
        sfeature.terms.resize(write_idx + 1);
    }
}

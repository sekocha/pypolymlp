/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

*****************************************************************************/


#include "polymlp_features_utils.h"


vector1i get_canonical_rep(Maps& maps, const vector1i& global_ids){
    /*
        Get canonical representation by using
        real(a_l1m1 * a_l2m2 * ...) = real(a_l1m-1 * a_l2m-2 * ...).
        The sum of {m} must be zero in all invariants,
        so the coefficient (-1)^{m1+m2+..} becomes 1.
    */
    auto ids1 = global_ids;
    std::sort(ids1.begin(), ids1.end());
    vector1i ids2;
    for (const auto& id: ids1)
         ids2.emplace_back(maps.global_to_global_conj[id]);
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

/*
MappedSingleFeature convert_feature_to_mapped_feature(
    const SingleFeature& sfeature,
    MapFromVec& prod_map_from_keys)
{
    //std::unordered_map<int, double> smap;
    MappedSingleFeature msf;
    for (const auto& sterm: sfeature){
        const int prod_id = prod_map_from_keys[sterm.nlmtp_ids];
        MappedSingleTerm mst = {sterm.coeff, prod_id};
        msf.emplace_back(mst);
        // smap[prod_id] = sterm.coeff;
        //if (sfeature_map.count(prod_id) == 0)
        //    sfeature_map[prod_id] = sterm.coeff;
        //else sfeature_map[prod_id] += sterm.coeff;
    }
    return msf;
}
*/

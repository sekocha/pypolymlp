/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

*****************************************************************************/

#include "polymlp_features_polynomial.h"


int set_polynomial(Mapping& mapping, ModelParams& modelp){

    auto& maps = mapping.get_maps();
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
        /*
        auto& use_polynomial = maps.maps_type[type1].use_polynomial;
        use_polynomial = std::vector<bool> (local_id, false);
        for (const auto& pterm: polynomial){
            if (pterm.local_ids.size() > 1){
                for (int id: pterm.local_ids){
                    use_polynomial[id] = true;
                }
            }
        }
        */
    }
    return n_variables;
}

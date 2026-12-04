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

/*
int convert_features_to_mappings(
    const MultipleFeatures& features,
    MapFromVec& prod_map_from_keys2,
    MapFromVec& prod_map_from_keys3,
    MapFromVec& prod_map_from_keys4,
    vector2i& nlmtp_ids_prod2,
    vector2i& nlmtp_ids_prod3,
    vector2i& nlmtp_ids_prod4)
{
    std::set<vector1i> set2, set3, set4;
    for (auto& feat: features){
        int order = feat[0].nlmtp_ids.size();
        if (order == 2){
            for (auto& sterm: feat){
                set2.insert(sterm.nlmtp_ids);
            }
        }
        else if (order == 3){
            for (auto& sterm: feat){
                set3.insert(sterm.nlmtp_ids);
            }
        }
        else if (order == 4){
            for (auto& sterm: feat){
                set4.insert(sterm.nlmtp_ids);
            }
        }
    }
    convert_set_to_mappings(set2, prod_map_from_keys2, nlmtp_ids_prod2);
    convert_set_to_mappings(set3, prod_map_from_keys3, nlmtp_ids_prod3);
    convert_set_to_mappings(set4, prod_map_from_keys4, nlmtp_ids_prod4);

    return 0;
}

int convert_d_features_to_mappings(
    const DMultipleFeatures& d_features,
    MapFromVec& prod_map_from_keys2,
    MapFromVec& prod_map_from_keys3,
    MapFromVec& prod_map_from_keys4,
    vector2i& nlmtp_ids_prod2,
    vector2i& nlmtp_ids_prod3,
    vector2i& nlmtp_ids_prod4)
{
    std::set<vector1i> set2, set3, set4;
    for (auto& feat: d_features){
        int order = feat[0].nlmtp_ids.size();
        if (order == 2){
            for (auto& sterm: feat){
                set2.insert(sterm.nlmtp_ids);
            }
        }
        else if (order == 3){
            for (auto& sterm: feat){
                set3.insert(sterm.nlmtp_ids);
            }
        }
        else if (order == 4){
            for (auto& sterm: feat){
                set4.insert(sterm.nlmtp_ids);
            }
        }
    }
    convert_set_to_mappings(set2, prod_map_from_keys2, nlmtp_ids_prod2);
    convert_set_to_mappings(set3, prod_map_from_keys3, nlmtp_ids_prod3);
    convert_set_to_mappings(set4, prod_map_from_keys4, nlmtp_ids_prod4);

    return 0;
}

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

// int get_linear_features_gtinv_with_reps(
//     const feature_params& fp,
//     const ModelParams& modelp,
//     Maps& maps,
//     std::vector<MultipleFeatures>& features_for_map
// ){
//
//     const vector3i& lm_array = fp.lm_array;
//     const vector2d& lm_coeffs = fp.lm_coeffs;
//     const auto& tp_combs = modelp.get_tp_combs();
//
//     for (const auto& linear: modelp.get_linear_terms()){
//         const auto& tp_comb = tp_combs[linear.order][linear.tp_comb_id];
//         const auto& lm_list = lm_array[linear.lm_comb_id];
//         const auto& coeff_list = lm_coeffs[linear.lm_comb_id];
//         for (const int t: linear.type1){
//             SingleFeature feature_local;
//             for (size_t i = 0; i < lm_list.size(); ++i){
//                 vector1i local_ids;
//                 find_local_ids(maps, t, linear.n, lm_list[i], tp_comb, local_ids);
//                 SingleTerm single = {coeff_list[i], local_ids};
//                 feature_local.emplace_back(single);
//             }
//             features_for_map[t].emplace_back(feature_local);
//         }
//     }
//     return 0;
// }
//
//
// int find_local_ids(
//     Maps& maps,
//     const int type1,
//     const int n,
//     const vector1i& lm_comb,
//     const vector1i& tp_comb,
//     vector1i& local_ids
// ){
//     auto global_ids1 = maps.nlmtp_vec_to_global(n, lm_comb, tp_comb);
//     std::sort(global_ids1.begin(), global_ids1.end());
//
//     vector1i global_ids2;
//     for (const auto& id: global_ids1)
//         global_ids2.emplace_back(maps.global_to_global_conj[id]);
//     std::sort(global_ids2.begin(), global_ids2.end());
//
//     std::set<vector1i> sort;
//     sort.insert(global_ids1);
//     sort.insert(global_ids2);
//     const auto& rep = *sort.begin();
//     local_ids = maps.nlmtp_global_vec_to_iloc(rep, type1);
//
//     return 0;
// }
*/

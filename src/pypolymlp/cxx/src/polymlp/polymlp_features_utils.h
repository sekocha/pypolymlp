/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_FEATURES_UTILS
#define __POLYMLP_FEATURES_UTILS

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"

vector1i get_canonical_rep(Maps& maps, const vector1i& global_ids);
/*
int convert_features_to_mappings(
    const MultipleFeatures& features,
    MapFromVec& prod_map_from_keys2,
    MapFromVec& prod_map_from_keys3,
    MapFromVec& prod_map_from_keys4,
    vector2i& nlmtp_ids_prod2,
    vector2i& nlmtp_ids_prod3,
    vector2i& nlmtp_ids_prod4);

int convert_d_features_to_mappings(
    const DMultipleFeatures& features,
    MapFromVec& prod_map_from_keys2,
    MapFromVec& prod_map_from_keys3,
    MapFromVec& prod_map_from_keys4,
    vector2i& nlmtp_ids_prod2,
    vector2i& nlmtp_ids_prod3,
    vector2i& nlmtp_ids_prod4);

MappedSingleFeature convert_feature_to_mapped_feature(
    const SingleFeature& sfeature,
    MapFromVec& prod_map_from_keys);

//int get_linear_features_gtinv_with_reps(
//    const feature_params& fp,
//    const ModelParams& modelp,
//    Maps& maps,
//    std::vector<MultipleFeatures>& features_for_map
//);
//
//int find_local_ids(
//    Maps& maps,
//    const int type1,
//    const int n,
//    const vector1i& lm_comb,
//    const vector1i& tp_comb,
//    vector1i& local_ids
//);
*/

#endif

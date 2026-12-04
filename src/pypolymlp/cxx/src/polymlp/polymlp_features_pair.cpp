/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

*****************************************************************************/


#include "polymlp_features_pair.h"

FeaturesPair::FeaturesPair(){}

FeaturesPair::FeaturesPair(const feature_params& fp){

    n_type = fp.n_type;
    mapping = Mapping(fp);
    auto& maps = mapping.get_maps();
    modelp = ModelParams(fp, maps);

    set_linear_features_pair();
    n_variables = set_polynomial(maps, modelp, true);
}

FeaturesPair::~FeaturesPair(){}

int FeaturesPair::set_linear_features_pair(){

    auto& maps = mapping.get_maps();
    for (const auto& ntp: maps.ntp_attrs){
        const auto& types = maps.tp_to_types[ntp.tp];
        const int type1 = types[0];
        const int type2 = types[1];

        vector1i key = {ntp.global_id, type1};
        int local_id = maps.ntp_global_to_iloc[key];
        maps.maps_type[type1].features_pair.emplace_back(local_id);
        if (type1 != type2){
            key = {ntp.global_id, type2};
            local_id = maps.ntp_global_to_iloc[key];
            maps.maps_type[type2].features_pair.emplace_back(local_id);
        }
    }
    return 0;
}

void FeaturesPair::compute_features(
    const vector1d& antp,
    const int type1,
    vector1d& feature_values
){
    auto& maps = mapping.get_maps();
    const auto& features1 = maps.maps_type[type1].features_pair;

    feature_values = vector1d({});
    for (int local_id: features1){
        feature_values.emplace_back(antp[local_id]);
    }
}

void FeaturesPair::release_memory(){
    auto& maps = mapping.get_maps();
    maps.clear();
}

Maps& FeaturesPair::get_maps() { return mapping.get_maps(); }

const int FeaturesPair::get_n_variables() const {
    return n_variables;
}

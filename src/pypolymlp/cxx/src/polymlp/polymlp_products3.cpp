/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#include "polymlp_products3.h"


ComputeProd3::ComputeProd3(){}
ComputeProd3::ComputeProd3(const vector2i& nlmtp_ids){
    set_maps(nlmtp_ids);
}

ComputeProd3::~ComputeProd3(){}

void ComputeProd3::set_maps(const vector2i& nlmtp_ids){

    std::set<vector1i> set2;
    for (auto& ids: nlmtp_ids){
        vector1i tmp = {ids[0], ids[1]};
        set2.insert(tmp);
    }
    MapFromVec prod_map_from_keys2;
    convert_set_to_mappings(set2, prod_map_from_keys2, nlmtp_ids_prod);

    for (auto& ids: nlmtp_ids){
        vector1i tmp = {ids[0], ids[1]};
        int prod_id = prod_map_from_keys2[tmp];
        prod_ids.emplace_back(prod_id);
        remaining.emplace_back(ids[2]);
    }
}

void ComputeProd3::compute(const vector1dc& anlmtp, vector1dc& res){
    vector1dc tmp;
    compute_products(nlmtp_ids_prod, anlmtp, tmp);

    res.resize(prod_ids.size());
    for (size_t i = 0; i < prod_ids.size(); ++i){
        res[i] = tmp[prod_ids[i]] * anlmtp[remaining[i]];
    }
}

void ComputeProd3::compute_real(const vector1dc& anlmtp, vector1d& res){
    vector1dc tmp;
    compute_products(nlmtp_ids_prod, anlmtp, tmp);

    res.resize(prod_ids.size());
    for (size_t i = 0; i < tmp.size(); ++i){
        res[i] = prod_real(tmp[prod_ids[i]], anlmtp[remaining[i]]);
    }
}

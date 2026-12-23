/****************************************************************************
        Copyright (C) 2025 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

*****************************************************************************/

#include "polymlp_mapping.h"


Mapping::Mapping(){}
Mapping::Mapping(const struct feature_params& fp){

    n_type = fp.n_type;
    n_fn = fp.params.size();
    maxl = fp.maxl;

    maps.maps_type.resize(n_type);
    set_type_pairs(fp);
    set_map_n_to_tplist();
    if (fp.feature_type == "pair"){
        set_ntp_attrs();
        set_ntp_local_attrs_compact();
    }
    else if (fp.feature_type == "gtinv"){
        set_lm_attrs();
        set_nlmtp_attrs();
        set_nlmtp_local_attrs_compact();
        set_nlmtp_calc_a();
        set_nlmtp_calc_sum_prod();
    }

    bool map_print = false;

    if (map_print){
        for (int t1 = 0; t1 < n_type; ++t1){
            auto& maps_type = maps.maps_type[t1];
            auto& nlmtp_attrs = maps_type.nlmtp_attrs;
            int i = 0;
            for (const auto& nlmtp: nlmtp_attrs){
                std::cout << t1 << " ";
                std::cout << nlmtp.n << " ";
                std::cout << nlmtp.n_id << " ";
                std::cout << nlmtp.tp << " ";
                std::cout << nlmtp.ilocal_id << " ";
                std::cout << nlmtp.ilocal_noconj_id << " ";
                std::cout << nlmtp.jlocal_noconj_id << " ";
                std::cout << nlmtp.ilocal_conj_id << std::endl;;
                ++i;
            }
        }
    }

}

Mapping::~Mapping(){}

void Mapping::set_type_pairs(const struct feature_params& fp){

    maps.type_pairs = vector2i(n_type, vector1i(n_type, 0));

    int tp = 0;
    for (int i = 0; i < n_type; ++i)
    for (int j = i; j < n_type; ++j){
        maps.type_pairs[i][j] = maps.type_pairs[j][i] = tp;
        maps.tp_to_types.emplace_back(vector1i({i, j}));

        const auto& target_conditional = fp.params_conditional[i][j];
        maps.tp_to_n.emplace_back(target_conditional);

        vector2d params_match;
        for (const auto& n: target_conditional){
            params_match.emplace_back(fp.params[n]);
        }
        maps.tp_to_params.emplace_back(params_match);
        ++tp;
    }
}

void Mapping::set_map_n_to_tplist(){

    const int n_type_pairs = maps.get_n_type_pairs();
    n_to_tp.resize(n_fn);
    tpn_to_n_id.resize(n_type_pairs);
    for (int tp = 0; tp < n_type_pairs; ++tp){
        tpn_to_n_id[tp].resize(n_fn);
        int id = 0;
        for (const int n: maps.tp_to_n[tp]){
            n_to_tp[n].emplace_back(tp);
            tpn_to_n_id[tp][n] = id;
            ++id;
        }
    }
}

/**********************************************************************************/

void Mapping::set_ntp_attrs(){

    auto& maps_type = maps.maps_type;
    const int n_type_pairs = maps.get_n_type_pairs();

    vector1i local_id(n_type, 0);
    for (int tp = 0; tp < n_type_pairs; ++tp){
        for (const auto& n: maps.tp_to_n[tp]){
            const int type1 = maps.tp_to_types[tp][0];
            const int type2 = maps.tp_to_types[tp][1];
            const int n_id = tpn_to_n_id[tp][n];
            const int local_id1 = local_id[type1];
            const int local_id2 = local_id[type2];

            vector1i key = {n, tp, type1};
            maps.ntp_to_iloc[key] = local_id1;

            ntpAttr ntp1 = {n, n_id, tp, local_id1, local_id2};
            maps.ntp_attrs.emplace_back(ntp1);
            maps_type[type1].ntp_attrs.emplace_back(ntp1);
            local_id[type1] += 1;

            if (type1 != type2){
                key = {n, tp, type2};
                maps.ntp_to_iloc[key] = local_id2;

                ntpAttr ntp2 = {n, n_id, tp, local_id2, local_id1};
                maps_type[type2].ntp_attrs.emplace_back(ntp2);
                local_id[type2] += 1;
            }
        }
    }
}

void Mapping::set_ntp_local_attrs_compact(){

    auto& maps_type = maps.maps_type;
    const int n_type_pairs = maps.get_n_type_pairs();
    for (int type1 = 0; type1 < n_type; ++type1){
        maps_type[type1].ntp_attrs_tp.resize(n_type_pairs);
        for (const auto& ntp: maps_type[type1].ntp_attrs){
            ntpAttrCompact ntp_compact = {ntp.n_id, ntp.ilocal_id, ntp.jlocal_id};
            maps_type[type1].ntp_attrs_tp[ntp.tp].emplace_back(ntp_compact);
        }
    }
}

/**********************************************************************************/

void Mapping::set_lm_attrs(){

    int ylm_key;
    for (int l = 0; l < maxl + 1; ++l){
        for (int m = -l; m < l + 1; ++m){
            if (m < 1) {
                ylm_key = (l+3)*l/2 + m;
            }
            else {
                ylm_key = (l+3)*l/2 - m;
            }
            lmAttr lm_attr = {l, m, ylm_key};
            lm_attrs.emplace_back(lm_attr);
        }
    }
}


void Mapping::set_nlmtp_attrs(){

    vector2i tp_size(n_fn, vector1i(n_type));
    for (int n = 0; n < n_fn; ++n){
        auto tp_n = n_to_tp[n];
        std::unordered_set<int> s(tp_n.begin(), tp_n.end());
        for (int t = 0; t < n_type; ++t){
            int size = 0;
            for (const auto& x : maps.type_pairs[t]) {
                if (s.count(x)) ++size;
            }
            tp_size[n][t] = size;
        }
    }

    const int n_lm = lm_attrs.size();
    auto& maps_type = maps.maps_type;

    vector1i local_id(n_type, 0), local_noconj_id(n_type, 0);
    for (int n = 0; n < n_fn; ++n){
        const auto& tp_n = n_to_tp[n];
        for (int lm = 0; lm < n_lm; ++lm){
            auto& lm_attr = lm_attrs[lm];
            for (const auto& tp: tp_n){
                const int type1 = maps.tp_to_types[tp][0];
                const int type2 = maps.tp_to_types[tp][1];
                const int n_id = tpn_to_n_id[tp][n];
                const int conj_subtract1 = 2 * lm_attr.m * tp_size[n][type1];
                const int conj_subtract2 = 2 * lm_attr.m * tp_size[n][type2];

                const int local_id1 = local_id[type1];
                const int local_id2 = local_id[type2];
                const int local_noconj_id1 = local_noconj_id[type1];
                const int local_noconj_id2 = local_noconj_id[type2];

                vector1i key = {n, lm, tp, type1};
                maps.nlmtp_to_iloc[key] = local_id1;

                const int local_conj_id1 = local_id1 - conj_subtract1;
                nlmtpAttr nlmtp_type1 = {
                    n, n_id, lm_attr, tp,
                    local_id1,
                    local_noconj_id1,
                    local_noconj_id2,
                    local_conj_id1};
                maps_type[type1].nlmtp_attrs.emplace_back(nlmtp_type1);
                local_id[type1] += 1;
                if (!lm_attr.is_conj()){
                    maps_type[type1].nlmtp_attrs_noconj.emplace_back(nlmtp_type1);
                    local_noconj_id[type1] += 1;
                }

                if (type1 != type2){
                    key = {n, lm, tp, type2};
                    maps.nlmtp_to_iloc[key] = local_id2;

                    const int local_conj_id2 = local_id2 - conj_subtract2;
                    nlmtpAttr nlmtp_type2 = {
                        n, n_id, lm_attr, tp,
                        local_id2,
                        local_noconj_id2,
                        local_noconj_id1,
                        local_conj_id2};

                    maps_type[type2].nlmtp_attrs.emplace_back(nlmtp_type2);
                    maps_type[type2].nlmtp_size += 1;
                    local_id[type2] += 1;
                    if (!lm_attr.is_conj()){
                        maps_type[type2].nlmtp_attrs_noconj.emplace_back(nlmtp_type2);
                        local_noconj_id[type2] += 1;
                    }
                }
            }
        }
    }
    for (int type1 = 0; type1 < n_type; ++type1){
        maps_type[type1].nlmtp_size = local_id[type1];
        maps_type[type1].nlmtp_noconj_size = local_noconj_id[type1];
    }
}

void Mapping::set_nlmtp_local_attrs_compact(){

    const int n_lm = lm_attrs.size();
    auto& maps_type = maps.maps_type;
    const int n_type_pairs = maps.get_n_type_pairs();
    for (int type1 = 0; type1 < n_type; ++type1){
        maps_type[type1].nlmtp_attrs_noconj_tp.resize(n_type_pairs);
        const auto& nlmtp_attrs1 = maps_type[type1].nlmtp_attrs_noconj;
        for (const auto& nlmtp: nlmtp_attrs1){
            const int tp = nlmtp.tp;
            nlmtpAttrCompact nlmtp_compact = {
                static_cast<uint8_t>(nlmtp.n_id),
                static_cast<uint16_t>(nlmtp.lm.ylm_key),
                nlmtp.lm.m == 0,
                nlmtp.lm.l % 2 == 0,
                nlmtp.ilocal_noconj_id,
                nlmtp.jlocal_noconj_id
            };
            maps_type[type1].nlmtp_attrs_noconj_tp[tp].emplace_back(nlmtp_compact);
        }
    }
}


void Mapping::set_nlmtp_calc_a(){

    const int n_type_pairs = maps.get_n_type_pairs();
    for (int type1 = 0; type1 < n_type; ++type1){
        auto& maps_type = maps.maps_type[type1];

        TermArray3 terms(n_type_pairs, TermArray2(n_fn));
        TermArray3 terms_d(n_type_pairs, TermArray2(n_fn));
        maps_type.n_groups.resize(n_type_pairs);

        for (const auto& nlmtp: maps_type.nlmtp_attrs_noconj){
            const int tp = nlmtp.tp;
            nlmtpTermCalcA nlmtp_a = {
                nlmtp.lm.ylm_key, nlmtp.ilocal_noconj_id};
            terms[tp][nlmtp.n_id].emplace_back(nlmtp_a);

            nlmtpTermCalcA nlmtp_ad = {
                nlmtp.lm.ylm_key, nlmtp.ilocal_id};
            terms_d[tp][nlmtp.n_id].emplace_back(nlmtp_ad);

            if (terms[tp][nlmtp.n_id].size() == 1){
                nGroup n_grp = {nlmtp.n_id};
                maps_type.n_groups[tp].emplace_back(n_grp);
            }
        }

        maps_type.nlmtp_attrs_calc_a.resize(n_type_pairs);
        maps_type.nlmtp_attrs_calc_ad.resize(n_type_pairs);
        for (int tp = 0; tp < n_type_pairs; ++tp) {
            auto& groups_tp = maps_type.n_groups[tp];
            int g_id(0), begin(0), end;
            for (const auto& t1: terms[tp]){
                int size = t1.size();
                if (size == 0) continue;

                for (const auto& t2: t1){
                    maps_type.nlmtp_attrs_calc_a[tp].emplace_back(t2);
                }
                end = begin + size;
                groups_tp[g_id].begin = begin;
                groups_tp[g_id].end = end;
                begin = end;
                ++g_id;
            }
            for (const auto& t1: terms_d[tp]){
                int size = t1.size();
                if (size == 0) continue;
                for (const auto& t2: t1){
                    maps_type.nlmtp_attrs_calc_ad[tp].emplace_back(t2);
                }
            }
        }
    }
}

void Mapping::set_nlmtp_calc_sum_prod(){

    const int n_lm = lm_attrs.size();
    const int n_type_pairs = maps.get_n_type_pairs();
    for (int type1 = 0; type1 < n_type; ++type1){
        auto& maps_type = maps.maps_type[type1];

        nlmtpTermArray3 terms(n_type_pairs, nlmtpTermArray2(n_lm));
        maps_type.ylm_groups.resize(n_type_pairs);
        maps_type.nlmtp_grp_terms.resize(n_type_pairs);

        for (const auto& nlmtp: maps_type.nlmtp_attrs_noconj){
            const int tp = nlmtp.tp;
            nlmtpTerm nlterm = {
                nlmtp.n_id, nlmtp.ilocal_noconj_id, nlmtp.jlocal_noconj_id};
            terms[tp][nlmtp.lm.ylm_key].emplace_back(nlterm);

            if (terms[tp][nlmtp.lm.ylm_key].size() == 1){
                YlmGroup group = {
                    nlmtp.lm.ylm_key, nlmtp.lm.m == 0, nlmtp.lm.l % 2 == 0};
                maps_type.ylm_groups[tp].emplace_back(group);
            }
        }

        for (int tp = 0; tp < n_type_pairs; ++tp) {
            auto& groups_tp = maps_type.ylm_groups[tp];
            int g_id(0), begin(0), end;
            for (const auto& t1: terms[tp]){
                int size = t1.size();
                if (size == 0) continue;

                for (const auto& t2: t1){
                    maps_type.nlmtp_grp_terms[tp].emplace_back(t2);
                }
                end = begin + size;
                groups_tp[g_id].begin = begin;
                groups_tp[g_id].end = end;
                begin = end;
                ++g_id;
            }
        }
    }

}

Maps& Mapping::get_maps() { return maps; }

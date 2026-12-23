/****************************************************************************

        Copyright (C) 2025 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_MAPPING
#define __POLYMLP_MAPPING

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"


typedef std::vector<std::vector<nlmtpTermCalcA>> TermArray2;
typedef std::vector<TermArray2> TermArray3;

typedef std::vector<std::vector<nlmtpTerm>> nlmtpTermArray2;
typedef std::vector<nlmtpTermArray2> nlmtpTermArray3;

class Mapping {

    int n_type, n_fn, maxl;
    Maps maps;

    lmAttrArray lm_attrs;

    vector2i n_to_tp;       // n --> type_pairs
    vector2i tpn_to_n_id;   // (type_pair, n) -> n_id for type_pair

    void set_type_pairs(const feature_params& fp);
    void set_map_n_to_tplist();

    void set_ntp_attrs();
    void set_ntp_local_attrs_compact();

    void set_lm_attrs();
    void set_nlmtp_attrs();
    void set_nlmtp_local_attrs_compact();
    void set_nlmtp_calc_a();
    void set_nlmtp_calc_sum_prod();

    public:

    Mapping();
    Mapping(const struct feature_params& fp);
    ~Mapping();

    Maps& get_maps();

};

#endif

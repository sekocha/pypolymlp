/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_PRODUCTS3
#define __POLYMLP_PRODUCTS3

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_products.h"


class ComputeProd3 {

    void set_maps(const vector2i& nlmtp_ids);

    vector2i nlmtp_ids_prod;
    vector1i prod_ids, remaining;

    public:

    ComputeProd3();
    ComputeProd3(const vector2i& nlmtp_ids);
    ~ComputeProd3();

    void compute(const vector1dc& anlmtp, vector1dc& res);
    void compute_real(const vector1dc& anlmtp, vector1d& res);

};

#endif

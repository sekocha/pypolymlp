/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_PRODUCTS4
#define __POLYMLP_PRODUCTS4

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_products.h"


class ComputeProd4 {

    void set_maps(const vector2i& nlmtp_ids);

    vector2i nlmtp_ids_prod;
    vector1i prod_ids1, prod_ids2;

    public:

    ComputeProd4();
    ComputeProd4(const vector2i& nlmtp_ids);
    ~ComputeProd4();

    void compute(const vector1dc& anlmtp, vector1dc& res);
    void compute_real(const vector1dc& anlmtp, vector1d& res);

};

#endif

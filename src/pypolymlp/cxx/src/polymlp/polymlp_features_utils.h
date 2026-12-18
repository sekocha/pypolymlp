/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_FEATURES_UTILS
#define __POLYMLP_FEATURES_UTILS

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_model_params.h"

vector1i get_canonical_rep(MapsType& maps_type, const vector1i& local_ids);

int set_polynomial(Maps& maps, ModelParams& modelp);

void unique(SingleFeature& sfeature);
void unique(DSingleFeature& sfeature);

#endif

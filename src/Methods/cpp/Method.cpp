#include "CprrSparse.hpp"
#include "LHRRSparse.hpp"
#include "RDPAC.hpp"
#include "RFE.hpp"
#include "BFSTree.hpp"
#include "RlRecom.hpp"

MethodRegister<CprrSparse> CprrSparse::signInMethod("CPRR_SPARSE");
MethodRegister<LHRRSparse> LHRRSparse::signInMethod("LHRR_SPARSE");
MethodRegister<RDPAC> RDPAC::signInMethod("RDPAC");
MethodRegister<RFE> RFE::signInMethod("RFE");
MethodRegister<BFSTree> BFSTree::signInMethod("BFSTree");
MethodRegister<RlRecom> RlRecom::signInMethod("RLRECOM");

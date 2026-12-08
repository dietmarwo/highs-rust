"""Counts the debug reports in a log written with HIGHS_ORACLE_LOG_TO
(stage 7c): which checks and reports of HEkkDebug the programs reached.

Usage: python3 -I tools/report_counts.py <file>
"""
import sys
s=open(sys.argv[1],'rb').read().decode('latin1')
keys=['has nonbasic flag','primal error','move error','has nonbasicFlag =','has nonbasicMove =','baseBound','primal phase 1 cost','max   basic dual','Should have %','Should have','Should be primal feasible','Should be dual feasible','max primal residual','max   dual residual',
'Numerical trouble or wrong sign','Incompatible signs','       exceeds','almost exceeds','clearly satisfies','UpdatedDual:  Large','UpdatedDual:  Small','UpdatedDual:  OK','Also sign error','but incorrect','too inaccurate','not consistent','nonbasicMove is incorrect','nonbasicFlag inconsistent','basicIndex size error','is not basic','is already basic','nonbasicFlag size error','basic variables','nonbasicMove size error','nonbasicMove errors',
'Not OK to solve','workLower_','workUpper_','workRange_','workCost_ should be zero','workCost_ should be ','Fixed variable %','so nonbasic move should be zero but','Fixed variable','Boxed variable','up/down','kNonbasicMoveUp so','kNonbasicMoveDn so','Finite lower bound','Finite upper bound','Free variable',
'NonbasicFreeColumnData: Number','HSet error','Set should have','in nonbasic free set','Call ','HEkk::debugDualSteepestEdgeWeights','debugComputeDual','Delta duals','dual infeasibilities is','DualChuzC','No change in loop 2','No group identified','No entries in heap','HEkk::solve basis','Zeroed row_ep','HEkk::proofOfPrimalInfeasibility row_ep','Row e_p','Proof','is basic with value','finite implied upper',
'Col   0 [','Row   0 [','NonBasic |','4294967295']
for k in keys:
    print(f"{s.count(k):7d}  {k}")

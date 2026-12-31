"""Exact real-arithmetic fallback for a fixed correspondence on two ordered traces."""
from fractions import Fraction


def _number(value):
    # Text preserves mmCIF decimals. A Python float denotes its binary value.
    return Fraction(value) if isinstance(value, float) else Fraction(str(value))


def decide(x, y, tau='0.8', d=None, timeout_ms=0, molecule='rna'):
    """Return 1 for attainable, -1 for impossible and 0 for solver unknown.

    Use decimal strings for published decimal inputs. A zero time limit requests
    an unbounded solve. Only the optional terminal stage imports z3-solver.
    """
    import z3
    from z3 import Real, RealVal, Sum

    n = len(x)
    if n < 1 or n != len(y) or any(len(row) != 3 for trace in (x,y) for row in trace):
        raise ValueError('two equally long, nonempty 3D traces required')
    cutoff = _number(tau)
    if not 0 < cutoff <= 1 or molecule not in ('rna', 'protein'):
        raise ValueError('expected 0 < tau <= 1 and molecule rna or protein')
    if not isinstance(timeout_ms,int) or not 0 <= timeout_ms < 2**32:
        raise ValueError('timeout_ms must be an unsigned 32-bit integer')
    solver = z3.SolverFor('QF_NRA')
    if timeout_ms:
        solver.set(timeout=timeout_ms)
    if d is not None:
        if _number(d) <= 0:
            raise ValueError('scale must be positive')
        scale = RealVal(str(_number(d)))
    elif molecule == 'rna' and n <= 29:
        tenths = next(t for end,t in ((11,3),(15,4),(19,5),(23,6),(29,7)) if n<=end)
        scale = RealVal(tenths)/10
    elif molecule == 'protein' and n <= 21:
        scale = RealVal('1/2')
    else:
        scale = Real('scale')
        solver.add(scale > 0)
        if molecule == 'rna':
            solver.add(50*(scale+RealVal('5/2'))**2 == 9*(2*n-1))
        else:
            solver.add((25*scale+45)**3 == 31**3*(n-15))

    if n == 2:
        # Align segments along one axis. Every split of the length discrepancy
        # is attainable; the minimizing shortfall occurs on this boundary.
        u, v = z3.Reals('u v')
        lengths = []
        for trace, name in ((x,'x_length'), (y,'y_length')):
            length = Real(name)
            squared = sum((_number(a)-_number(b))**2 for a,b in zip(*trace))
            solver.add(length>=0, length*length==RealVal(str(squared)))
            lengths.append(length)
        gap = lengths[0]-lengths[1]
        solver.add(u>=0, v>=0, (u+v)**2 * scale**2 == gap**2)
        solver.add(2+u*u+v*v >= RealVal(str(2*cutoff))*(1+u*u)*(1+v*v))
        return _check(solver)

    a,b,c,w = z3.Reals('a b c w')
    solver.add(a*a+b*b+c*c+w*w == 1, w >= 0)
    rotation = ((1-2*(b*b+c*c), 2*(a*b-c*w), 2*(a*c+b*w)),
                (2*(a*b+c*w), 1-2*(a*a+c*c), 2*(b*c-a*w)),
                (2*(a*c-b*w), 2*(b*c+a*w), 1-2*(a*a+b*b)))
    translation = z3.Reals('tx ty tz')
    scores = []
    for i,(left,right) in enumerate(zip(x,y)):
        point = [RealVal(str(_number(v))) for v in left]
        squared = []
        for row,t,v in zip(rotation,translation,right):
            residual = Sum([r*u for r,u in zip(row,point)]) + t - RealVal(str(_number(v)))
            squared.append(residual*residual)
        score = Real(f'site_{i}')
        # The denominator is strictly positive. This compact encoding avoids
        # expanding the product, at the cost of one extra variable per site.
        solver.add(score*(scale*scale+Sum(squared)) == scale*scale, score>0, score<=1)
        scores.append(score)
    solver.add(Sum(scores) >= RealVal(str(n*cutoff)))
    return _check(solver)


def _check(solver):
    import z3
    result = solver.check()
    if result == z3.sat:
        return 1
    if result == z3.unsat:
        return -1
    return 0


def resolve_open(decimals, ii, jj, states, sources, protein=False, timeout_ms=0):
    """Leave earlier certificates intact and retain unknowns on solver timeout."""
    for k, state in enumerate(states):
        if state != 0:
            continue
        states[k] = decide(decimals[ii[k]], decimals[jj[k]], timeout_ms=timeout_ms,
                           molecule='protein' if protein else 'rna')
        sources[k] = 'real_arithmetic' if states[k] else 'unknown'

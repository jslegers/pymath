import json, math, sys
print(json.dumps({
 "python":sys.version,
 "api":sorted(x for x in dir(math) if not x.startswith("_")),
 "cases":{"factorial_20":math.factorial(20),"comb_30_12":math.comb(30,12),
 "perm_12_4":math.perm(12,4),"hypot":math.hypot(3,4,12),
 "fsum":math.fsum([1e16,1,-1e16]),"remainder":math.remainder(7,4),
 "frexp":math.frexp(10),"modf":math.modf(-3.25)}
},indent=2))

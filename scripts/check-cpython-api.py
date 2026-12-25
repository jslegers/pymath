# Audits exported pymath math API names against the local CPython math module.
import json,subprocess,sys
expected=set(json.loads(subprocess.check_output([sys.executable,"-c","import math,json;print(json.dumps([x for x in dir(math) if not x.startswith('_')]))"],text=True)))
js='import * as m from "./src/index.js"; console.log(JSON.stringify(Object.keys(m.default)));'
actual=set(json.loads(subprocess.check_output(["node","--input-type=module","-e",js],text=True)))
print("Missing:",sorted(expected-actual));print("Extra:",sorted(actual-expected));print(f"Name coverage: {len(expected&actual)}/{len(expected)}")

import test from 'node:test';
import assert from 'node:assert/strict';
import { DataFrame, lazy, col, lit, when, scipy } from '../src/index.js';

test('v21 lazy query expressions and collection',()=>{
 const df=new DataFrame({team:['a','b','a'],score:[2,5,3]});
 const out=lazy(df).filter(col('score').gt(2))
  .withColumn('double',col('score').mul(lit(2)))
  .select('team',col('double')).sort('double',{descending:true}).collect();
 assert.deepEqual(out.toRecords(),[{team:'b',double:10},{team:'a',double:6}]);
});
test('v21 conditional expression and lazy grouping',()=>{
 const out=lazy([{x:1},{x:4}]).withColumn('ok',when(col('x').gt(2)).then(true).otherwise(false)).collect();
 assert.deepEqual(out.get('ok').toArray(),[false,true]);
 const grouped=lazy([{g:'a',v:2},{g:'a',v:4},{g:'b',v:5}]).filter(col('v').gt(2)).groupBy('g').agg({v:'sum'}).collect();
 assert.deepEqual(grouped.toRecords(),[{g:'a',v_sum:4},{g:'b',v_sum:5}]);
});
test('v21 scipy stats and numerical routines',()=>{
 assert.equal(scipy.stats.describe([1,2,3]).mean,2);
 assert.ok(Math.abs(scipy.stats.pearsonr([1,2,3],[2,4,6]).statistic-1)<1e-12);
 assert.ok(Math.abs(scipy.integrate.quad(Math.sin,0,Math.PI)-2)<1e-7);
 assert.ok(Math.abs(scipy.optimize.brentq(x=>x*x-2,0,2)-Math.sqrt(2))<1e-9);
 assert.ok(Math.abs(scipy.interpolate.interp1d([0,1],[0,2])(0.5)-1)<1e-12);
 assert.ok(Math.abs(scipy.special.erf(1)-0.84270079)<1e-6);
});

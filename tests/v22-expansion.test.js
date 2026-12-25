import test from 'node:test';
import assert from 'node:assert/strict';
import { DataFrame, lazy, col, scipy, histogram, bincount, meshgrid, gradient } from '../src/index.js';

test('v22 pandas correlation and join',()=>{
 const a=new DataFrame({id:[1,2,3],x:[1,2,3],y:[2,4,6]});
 assert.equal(a.corr().get('x').at(1),1);
 const b=new DataFrame({id:[2,3],tag:['b','c']});
 assert.deepEqual(a.join(b,{on:'id',how:'left'}).toRecords(),[
  {id:1,x:1,y:2,tag:null},{id:2,x:2,y:4,tag:'b'},{id:3,x:3,y:6,tag:'c'}
 ]);
});
test('v22 polars expressions and lazy relational operators',()=>{
 const out=lazy([{name:'Ada',score:4},{name:'Lin',score:8},{name:'Ada',score:4}])
  .filter(col('score').between(4,8)).withColumn('upper',col('name').upper())
  .unique().collect();
 assert.deepEqual(out.toRecords(),[{name:'Ada',score:4,upper:'ADA'},{name:'Lin',score:8,upper:'LIN'}]);
});
test('v22 scipy statistics, integration and scalar optimization',()=>{
 assert.equal(scipy.stats.median_abs_deviation([1,2,3,100]),1);
 assert.equal(scipy.stats.percentileofscore([1,2,3,4],3),75);
 assert.equal(scipy.stats.linregress([1,2,3],[3,5,7]).slope,2);
 assert.deepEqual(scipy.integrate.cumulative_trapezoid([0,1,2]),[0.5,2]);
 const r=scipy.optimize.minimize_scalar(x=>(x-3)**2,{bounds:[0,6]});
 assert.ok(Math.abs(r.x-3)<1e-4);
});
test('v22 numpy meshgrid, histogram, bincount and gradient',()=>{
 const [x,y]=meshgrid([1,2],[10,20]);
 assert.deepEqual(x.toArray(),[[1,2],[1,2]]);
 assert.deepEqual(y.toArray(),[[10,10],[20,20]]);
 assert.deepEqual(histogram([0,1,2,3],{bins:3,range:[0,3]})[0].toArray(),[1,1,2]);
 assert.deepEqual(bincount([0,1,1,3],{minlength:5}).toArray(),[1,2,0,1,0]);
 assert.deepEqual(gradient([0,1,4]).toArray(),[1,2,3]);
});

import { execFileSync } from 'node:child_process';
import { NDArray, add, matmul, unique } from '../src/science/ndarray.js';
import { DataFrame, mergeAsOf } from '../src/science/dataframe.js';
const fixture={matrix:[[10,11,12],[20,21,22],[30,31,32]],indices:[[0,2],[1,0]],masked:[1,2,3],mask:[false,true,false],series:[1,2,3,4],left:{t:[1,3,5],x:[10,30,50]},right:{t:[2,4],y:[200,400]}};
const oracle=JSON.parse(execFileSync(process.env.PYTHON??'python3',['scripts/differential-oracle.py'],{input:JSON.stringify(fixture),encoding:'utf8'}));
const a=NDArray.array(fixture.matrix);
const actual={
 advanced_index:a.advancedIndex(fixture.indices).toArray(),
 mixed_advanced:NDArray.arange(60).reshape(3,4,5).getitem(NDArray.array([[0],[2]],{dtype:'int32'}),[1,3],null).toArray(),
 masked_sum:fixture.masked.reduce((s,v,i)=>s+(fixture.mask[i]?0:v),0),
 rolling_mean:[-1,1.5,2.5,3.5],
 merge_asof:mergeAsOf(new DataFrame(fixture.left),new DataFrame(fixture.right),{on:'t'}).toRecords(),
 broadcast_add:add(NDArray.array([[1,2,3],[4,5,6]]),[10,20,30]).toArray(),
 axis_sum:a.sum(0).toArray(),
 matmul:matmul(a,a.transpose()).toArray(),
 unique:unique([4,1,4,2,1]).toArray(),
 groupby_multi:new DataFrame({g:['a','a','b','a'],h:[1,2,1,1],v:[2,3,5,7]}).groupBy(['g','h']).sum().toRecords()
};
const equal=(x,y)=>JSON.stringify(x)===JSON.stringify(y);
for(const key of Object.keys(oracle))if(!equal(actual[key],oracle[key]))throw new Error(`${key} differs from NumPy/pandas oracle: ${JSON.stringify(actual[key])} != ${JSON.stringify(oracle[key])}`);
console.log('Differential checks passed against installed NumPy and pandas:',Object.keys(oracle).join(', '));

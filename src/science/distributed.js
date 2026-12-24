/** Partition-aware DataFrame shuffle/join with bounded retries and deterministic local recovery. */
const stable = value => value instanceof Date ? `date:${value.getTime()}` : `${typeof value}:${JSON.stringify(value)}`;
function hashKey(row, keys) { const text = keys.map(k => stable(row[k])).join('\u001f'); let h=2166136261; for(let i=0;i<text.length;i++){h^=text.charCodeAt(i);h=Math.imul(h,16777619);} return h>>>0; }
function partitionRows(rows, keys, count) { const parts=Array.from({length:count},()=>[]); for(const row of rows)parts[hashKey(row,keys)%count].push(row); return parts; }
/** Hash-shuffle both sides by join keys, then join corresponding partitions. Failed remote tasks retry and finally recover locally. */
export async function distributedMerge(left, right, { on, leftOn=on, rightOn=on, how='inner', partitions=8, workerPool=null, retries=1, suffixes=['_x','_y'], indicator=false } = {}) {
  const lk=Array.isArray(leftOn)?leftOn:[leftOn], rk=Array.isArray(rightOn)?rightOn:[rightOn];
  if(!lk[0]||lk.length!==rk.length)throw new TypeError('distributedMerge requires matching join keys');
  if(!Number.isInteger(partitions)||partitions<1)throw new RangeError('partitions must be positive');
  if(!Number.isInteger(retries)||retries<0)throw new RangeError('retries must be non-negative');
  const {DataFrame,merge}=await import('./dataframe.js');
  const lparts=partitionRows(left.toRecords(),lk,partitions);
  const normalizedRight=right.toRecords().map(original=>({...original,...Object.fromEntries(lk.map((key,i)=>[key,original[rk[i]]])),__pymath_original:original}));
  const rparts=partitionRows(normalizedRight,lk,partitions);
  const tasks=lparts.map((rows,i)=>({left:rows,right:rparts[i].map(row=>row.__pymath_original)}));
  const runLocal=task=>merge(new DataFrame(task.left),new DataFrame(task.right),{leftOn:lk,rightOn:rk,how,suffixes,indicator}).toRecords();
  const results=await Promise.all(tasks.map(async(task,index)=>{
    if(workerPool?.run){for(let attempt=0;attempt<=retries;attempt++){try{return await workerPool.run('partitionJoin',{values:task.left,right:task.right,leftOn:lk,rightOn:rk,how,suffixes,indicator,leftColumns:left.columns});}catch(error){if(attempt===retries)break;}}}
    try{return runLocal(task);}catch(error){error.message=`partition ${index} failed: ${error.message}`;throw error;}
  }));
  return new DataFrame(results.flat());
}
/** Execute partition tasks with retry and optional local fallback. */
export async function runWithRecovery(tasks, execute, { retries=1, fallback=task=>task }={}) {
  if(typeof execute!=='function'||typeof fallback!=='function')throw new TypeError('execute and fallback must be functions');
  return Promise.all(tasks.map(async(task,index)=>{let last;for(let attempt=0;attempt<=retries;attempt++){try{return await execute(task,index,attempt);}catch(error){last=error;}}return fallback(task,index,last);}));
}

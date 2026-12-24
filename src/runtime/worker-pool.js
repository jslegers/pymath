/** Browser module-worker pool for offloading batch numerical operations off the main thread. */
export class WorkerPool{
 constructor(url,size=Math.max(1,Math.min(4,(globalThis.navigator?.hardwareConcurrency||2)-1))){if(typeof Worker==="undefined")throw new Error("Workers unavailable");this.workers=[];this.pending=new Map();this.id=1;this.cursor=0;for(let i=0;i<size;i++){const w=new Worker(url,{type:"module"});w.onmessage=e=>{const p=this.pending.get(e.data.id);if(!p)return;this.pending.delete(e.data.id);e.data.error?p.reject(new Error(e.data.error.message)):p.resolve(e.data.result)};this.workers.push(w)}}
 run(operation,payload={}){const id=this.id++,w=this.workers[this.cursor++%this.workers.length];return new Promise((resolve,reject)=>{this.pending.set(id,{resolve,reject});w.postMessage({id,operation,...payload})})}
 close(){for(const w of this.workers)w.terminate();this.workers=[];for(const p of this.pending.values())p.reject(new Error("pool closed"));this.pending.clear()}
}

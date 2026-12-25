import {NDArray, asarray, zeros, flatten} from './ndarray.js';

/** NumPy-style masked array. A true mask entry denotes a missing/invalid value. */
export class MaskedArray {
  constructor(data, mask = null) {
    this.data = asarray(data).copy();
    this.mask = mask == null ? new Uint8Array(this.data.size) : Uint8Array.from(mask, Boolean);
    if (this.mask.length !== this.data.size) throw new RangeError('mask length must equal array size');
    this.shape = this.data.shape; this.ndim = this.data.ndim; this.size = this.data.size;
  }
  get(...index) { const i = this.data._offset(index); let flat=0; for(let d=0;d<index.length;d++){let c=index[d];if(c<0)c+=this.shape[d];flat=flat*this.shape[d]+c;} return this.mask[flat] ? null : this.data.data[i]; }
  filled(value = NaN) { const out = this.data.copy(); for (let i=0;i<out.size;i++) if(this.mask[i]) out.data[i]=value; return out; }
  count() { let n=0; for(const m of this.mask) if(!m)n++; return n; }
  compressed() { const vals=[]; for(let i=0;i<this.size;i++) if(!this.mask[i]) vals.push(this.data._valueAtFlat(i)); return asarray(vals); }
  sum() { let s=0; for(let i=0;i<this.size;i++) if(!this.mask[i]) s+=this.data._valueAtFlat(i); return s; }
  mean() { return this.count()?this.sum()/this.count():NaN; }
  map(fn) { const out=this.data.copy(); for(let i=0;i<this.size;i++) if(!this.mask[i]) out.data[i]=fn(out._valueAtFlat(i),i); return new MaskedArray(out,this.mask); }
  toArray() { return this.filled(null).toArray(); }
}

/** Gather arbitrary flat positions; accepts integer or boolean selectors. */
export function take(a, indices, axis = null) {
  a=asarray(a); const ix=Array.from(indices);
  if(axis===null){const flat=flatten(a);return asarray(ix.map(i=>{i=Number(i);if(i<0)i+=flat.size;if(!Number.isInteger(i)||i<0||i>=flat.size)throw new RangeError('index out of bounds');return flat._valueAtFlat(i);}));}
  axis=axis<0?axis+a.ndim:axis;if(!Number.isInteger(axis)||axis<0||axis>=a.ndim)throw new RangeError('axis out of bounds');
  const selected=ix.flatMap((v,i)=>typeof v==='boolean'?(v?[i]:[]):[v]);
  const shape=[...a.shape];shape[axis]=selected.length;const out=zeros(shape,a.dtype);
  for(let p=0;p<out.size;p++){const c=unravel(p,shape),src=[...c];let k=selected[c[axis]];if(k<0)k+=a.shape[axis];if(!Number.isInteger(k)||k<0||k>=a.shape[axis])throw new RangeError('index out of bounds');src[axis]=k;out.data[p]=a.get(...src);}return out;
}
function unravel(i,shape){const c=Array(shape.length);for(let d=shape.length-1;d>=0;d--){c[d]=i%shape[d];i=Math.floor(i/shape[d]);}return c;}
export function put(a, indices, values) { a=asarray(a); const ix=Array.from(indices),v=Array.isArray(values)||ArrayBuffer.isView(values)?Array.from(values):null;ix.forEach((raw,j)=>{let i=Number(raw);if(i<0)i+=a.size;if(!Number.isInteger(i)||i<0||i>=a.size)throw new RangeError('index out of bounds');const c=unravel(i,a.shape);a.set(...c,v?v[j%v.length]:values);});return a; }

export function maskedArray(data,mask){return new MaskedArray(data,mask);}

export const linalg = Object.freeze({
  norm(a,ord=2){const x=flatten(asarray(a));if(ord==='inf')return Math.max(0,...Array.from({length:x.size},(_,i)=>Math.abs(x._valueAtFlat(i))));if(ord===1){let s=0;for(let i=0;i<x.size;i++)s+=Math.abs(x._valueAtFlat(i));return s;}let s=0;for(let i=0;i<x.size;i++)s+=Math.abs(x._valueAtFlat(i))**2;return Math.sqrt(s);},
  solve(A,b){A=asarray(A);b=flatten(asarray(b));if(A.ndim!==2||A.shape[0]!==A.shape[1]||b.size!==A.shape[0])throw new RangeError('solve requires square A and matching b');const n=b.size,m=Array.from({length:n},(_,i)=>[...Array.from({length:n},(_,j)=>A.get(i,j)),b._valueAtFlat(i)]);for(let k=0;k<n;k++){let p=k;for(let i=k+1;i<n;i++)if(Math.abs(m[i][k])>Math.abs(m[p][k]))p=i;if(Math.abs(m[p][k])<1e-14)throw new RangeError('singular matrix');[m[k],m[p]]=[m[p],m[k]];const q=m[k][k];for(let j=k;j<=n;j++)m[k][j]/=q;for(let i=0;i<n;i++)if(i!==k){const f=m[i][k];for(let j=k;j<=n;j++)m[i][j]-=f*m[k][j];}}return asarray(m.map(r=>r[n]));},
  det(A){A=asarray(A);if(A.ndim!==2||A.shape[0]!==A.shape[1])throw new RangeError('det requires square matrix');const n=A.shape[0],m=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>A.get(i,j)));let d=1;for(let k=0;k<n;k++){let p=k;for(let i=k+1;i<n;i++)if(Math.abs(m[i][k])>Math.abs(m[p][k]))p=i;if(Math.abs(m[p][k])<1e-14)return 0;if(p!==k){[m[k],m[p]]=[m[p],m[k]];d=-d;}const q=m[k][k];d*=q;for(let i=k+1;i<n;i++){const f=m[i][k]/q;for(let j=k+1;j<n;j++)m[i][j]-=f*m[k][j];}}return d;},
  inv(A){A=asarray(A);const n=A.shape[0];if(A.ndim!==2||A.shape[1]!==n)throw new RangeError('inv requires square matrix');const cols=[];for(let j=0;j<n;j++){const e=Array(n).fill(0);e[j]=1;cols.push(this.solve(A,e).toArray());}return asarray(Array.from({length:n},(_,i)=>cols.map(c=>c[i])));},
  /** Moore-Penrose pseudoinverse via normal equations for full-rank tall/wide/square (simple). */
  pinv(A,{rcond=1e-15}={}){
    A=asarray(A); if(A.ndim!==2) throw new RangeError('pinv requires 2-D');
    const [m,n]=A.shape;
    // Build ATA or AAT and solve
    if(m>=n){
      // (A^T A) x = A^T b  -> pinv = (A^T A)^{-1} A^T
      const ATA=Array.from({length:n},()=>Array(n).fill(0));
      for(let i=0;i<m;i++) for(let j=0;j<n;j++) for(let k=0;k<n;k++) ATA[j][k]+=A.get(i,j)*A.get(i,k);
      const AT=Array.from({length:n},()=>Array(m).fill(0));
      for(let i=0;i<m;i++) for(let j=0;j<n;j++) AT[j][i]=A.get(i,j);
      const invATA=this.inv(asarray(ATA));
      // invATA @ AT
      const out=Array.from({length:n},()=>Array(m).fill(0));
      for(let i=0;i<n;i++) for(let j=0;j<m;j++){let s=0; for(let k=0;k<n;k++) s+=invATA.get(i,k)*AT[k][j]; out[i][j]=s;}
      return asarray(out);
    } else {
      // A A^T path: pinv = A^T (A A^T)^{-1}
      const AAT=Array.from({length:m},()=>Array(m).fill(0));
      for(let i=0;i<m;i++) for(let j=0;j<m;j++) for(let k=0;k<n;k++) AAT[i][j]+=A.get(i,k)*A.get(j,k);
      const invAAT=this.inv(asarray(AAT));
      const out=Array.from({length:n},()=>Array(m).fill(0));
      for(let i=0;i<n;i++) for(let j=0;j<m;j++){let s=0; for(let k=0;k<m;k++) s+=A.get(k,i)*invAAT.get(k,j); out[i][j]=s;}
      return asarray(out);
    }
  }
});

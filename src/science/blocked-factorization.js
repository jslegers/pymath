/**
 * Blocked, numerically checked factorization reference kernels.
 * These are CPU reference implementations for validating tiled GPU implementations;
 * they do not claim GPU execution.
 */
const square = A => {
  const n = A?.length;
  if (!Number.isInteger(n) || n < 1 || A.some(r => !Array.isArray(r) && !ArrayBuffer.isView(r) || r.length !== n)) throw new TypeError('expected a non-empty square matrix');
  const M = A.map(r => Array.from(r, Number));
  if (M.some(r => r.some(x => !Number.isFinite(x)))) throw new TypeError('matrix entries must be finite');
  return M;
};
const zeros = n => Array.from({length:n},()=>Array(n).fill(0));
const checkBlock = b => { if (!Number.isInteger(b) || b < 1) throw new RangeError('blockSize must be a positive integer'); };
/** Blocked right-looking LU with partial pivoting: P*A = L*U. */
export function blockedLU(input,{blockSize=32,tolerance=1e-12}={}) {
  checkBlock(blockSize); const A=square(input), n=A.length, L=zeros(n), pivots=Array.from({length:n},(_,i)=>i);
  for(let k=0;k<n;k+=blockSize) {
    const end=Math.min(n,k+blockSize);
    for(let j=k;j<end;j++) {
      let pivot=j; for(let i=j+1;i<n;i++) if(Math.abs(A[i][j])>Math.abs(A[pivot][j])) pivot=i;
      if(Math.abs(A[pivot][j])<=tolerance) throw new RangeError('singular matrix');
      if(pivot!==j){[A[pivot],A[j]]=[A[j],A[pivot]];[pivots[pivot],pivots[j]]=[pivots[j],pivots[pivot]];for(let c=0;c<j;c++)[L[pivot][c],L[j][c]]=[L[j][c],L[pivot][c]];}
      L[j][j]=1;
      for(let i=j+1;i<n;i++){const f=A[i][j]/A[j][j];L[i][j]=f;A[i][j]=0;for(let c=j+1;c<n;c++)A[i][c]-=f*A[j][c];}
    }
  }
  return {method:'lu',backend:'cpu-blocked-reference',L,U:A,pivots,blockSize};
}
/** Blocked Householder QR reference, storing explicit Q and R. */
export function blockedQR(input,{blockSize=32,tolerance=1e-12}={}) {
  checkBlock(blockSize); const A=square(input),n=A.length,Q=zeros(n),R=A.map(r=>r.slice());for(let i=0;i<n;i++)Q[i][i]=1;
  for(let k0=0;k0<n;k0+=blockSize) for(let k=k0;k<Math.min(n,k0+blockSize);k++){
    let norm=0;for(let i=k;i<n;i++)norm=Math.hypot(norm,R[i][k]);if(norm<=tolerance)throw new RangeError('rank-deficient matrix');
    const v=Array(n).fill(0);for(let i=k;i<n;i++)v[i]=R[i][k];v[k]+=Math.sign(v[k]||1)*norm;
    let vv=0;for(let i=k;i<n;i++)vv+=v[i]*v[i];if(vv<=tolerance)continue;const beta=2/vv;
    for(let j=k;j<n;j++){let d=0;for(let i=k;i<n;i++)d+=v[i]*R[i][j];d*=beta;for(let i=k;i<n;i++)R[i][j]-=d*v[i];}
    for(let i=0;i<n;i++){let d=0;for(let j=k;j<n;j++)d+=Q[i][j]*v[j];d*=beta;for(let j=k;j<n;j++)Q[i][j]-=d*v[j];}
  }
  for(let i=0;i<n;i++)for(let j=0;j<i;j++)R[i][j]=0;
  return {method:'qr',backend:'cpu-blocked-reference',Q,R,blockSize};
}
/** Tiled Cholesky reference for symmetric positive-definite matrices: A=L*L^T. */
export function blockedCholesky(input,{blockSize=32,tolerance=1e-12}={}) {
  checkBlock(blockSize);const A=square(input),n=A.length,L=zeros(n);
  for(let kk=0;kk<n;kk+=blockSize)for(let k=kk;k<Math.min(n,kk+blockSize);k++){
    let d=A[k][k];for(let j=0;j<k;j++)d-=L[k][j]*L[k][j];if(d<=tolerance)throw new RangeError('matrix is not positive definite');L[k][k]=Math.sqrt(d);
    for(let i=k+1;i<n;i++){let x=A[i][k];for(let j=0;j<k;j++)x-=L[i][j]*L[k][j];L[i][k]=x/L[k][k];}
  }
  return {method:'cholesky',backend:'cpu-blocked-reference',L,blockSize};
}

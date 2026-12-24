/** Dense row-major Matrix class with partial-pivoting Gaussian elimination for determinant and linear solve. */
export class Matrix{
 constructor(rows,cols,data){if(!Number.isInteger(rows)||!Number.isInteger(cols)||rows<0||cols<0)throw new RangeError("invalid dimensions");this.rows=rows;this.cols=cols;this.data=data?Float64Array.from(data):new Float64Array(rows*cols);if(this.data.length!==rows*cols)throw new RangeError("data length mismatch")}
 static from(a){const c=a[0]?.length??0;if(a.some(r=>r.length!==c))throw new RangeError("matrix must be rectangular");return new Matrix(a.length,c,a.flat())}
 static zeros(r,c){return new Matrix(r,c)}
 static identity(n){const m=new Matrix(n,n);for(let i=0;i<n;i++)m.set(i,i,1);return m}
 index(r,c){if(!Number.isInteger(r)||!Number.isInteger(c)||r<0||r>=this.rows||c<0||c>=this.cols)throw new RangeError("index out of bounds");return r*this.cols+c}
 get(r,c){return this.data[this.index(r,c)]} set(r,c,v){this.data[this.index(r,c)]=v;return this}
 toArray(){return Array.from({length:this.rows},(_,r)=>Array.from({length:this.cols},(_,c)=>this.get(r,c)))}
 transpose(){const o=new Matrix(this.cols,this.rows);for(let r=0;r<this.rows;r++)for(let c=0;c<this.cols;c++)o.set(c,r,this.get(r,c));return o}
 multiply(b){if(!(b instanceof Matrix)||this.cols!==b.rows)throw new RangeError("incompatible dimensions");const o=new Matrix(this.rows,b.cols);for(let i=0;i<this.rows;i++)for(let k=0;k<this.cols;k++){const v=this.get(i,k);for(let j=0;j<b.cols;j++)o.data[i*b.cols+j]+=v*b.get(k,j)}return o}
 determinant(){if(this.rows!==this.cols)throw new RangeError("square matrix required");const a=this.toArray(),n=this.rows;let d=1,s=1;for(let i=0;i<n;i++){let p=i;for(let r=i+1;r<n;r++)if(Math.abs(a[r][i])>Math.abs(a[p][i]))p=r;if(a[p][i]===0)return 0;if(p!==i){[a[p],a[i]]=[a[i],a[p]];s=-s}const v=a[i][i];d*=v;for(let r=i+1;r<n;r++){const f=a[r][i]/v;for(let c=i+1;c<n;c++)a[r][c]-=f*a[i][c]}}return d*s}
 solve(rhs){if(this.rows!==this.cols||rhs.length!==this.rows)throw new RangeError("invalid dimensions");const a=this.toArray(),b=Array.from(rhs),n=this.rows;for(let i=0;i<n;i++){let p=i;for(let r=i+1;r<n;r++)if(Math.abs(a[r][i])>Math.abs(a[p][i]))p=r;if(a[p][i]===0)throw new RangeError("singular matrix");[a[p],a[i]]=[a[i],a[p]];[b[p],b[i]]=[b[i],b[p]];for(let r=i+1;r<n;r++){const f=a[r][i]/a[i][i];for(let c=i;c<n;c++)a[r][c]-=f*a[i][c];b[r]-=f*b[i]}}const x=Array(n);for(let i=n-1;i>=0;i--){let v=b[i];for(let j=i+1;j<n;j++)v-=a[i][j]*x[j];x[i]=v/a[i][i]}return x}
}

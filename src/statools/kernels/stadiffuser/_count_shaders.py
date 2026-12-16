"""NB reconstruction and pathwise Gaussian gradients for the single-GAT VAE."""

from statools.kernels.stadiffuser._mlp_shaders import elementwise
from statools.kernels.stadiffuser._notes import HDR1


def row(inputs, outputs, body):
    code = HDR1 + "@group(0) @binding(0) var<uniform> p:P;\n"
    for k, key in enumerate(inputs + outputs, 1):
        mode = "read" if key in inputs else "read_write"
        code += f"@group(0) @binding({k}) var<storage,{mode}> {key}:array<f32>;\n"
    return (
        code
        + """
var<workgroup> sums:array<f32,64>;
fn reduce(v:f32,l:u32,largest:bool)->f32 {
    sums[l]=v;
    workgroupBarrier();
    for(var s=32u;s>0;s>>=1u){
        if(l<s){
            let a=sums[l];let b=sums[l+s];
            sums[l]=select(a+b,max(a,b),largest);
        }
        workgroupBarrier();
    }
    let result=sums[0];
    workgroupBarrier();
    return result;
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg:vec3<u32>,@builtin(local_invocation_id) li:vec3<u32>){
    let r=wg.x;let l=li.x;
    let base=r*p.a;
"""
        + body
        + "\n}"
    )


SHADERS = {
    "nb_soft": row(
        "X",
        "QO",
        """
    var peak=-3.4e38;
    for(var j=l;j<p.a;j+=64){peak=max(peak,X[base+j]);}
    let m=reduce(peak,l,true);
    var total=0.;
    for(var j=l;j<p.a;j+=64){total+=exp(X[base+j]-m);}
    let den=reduce(total,l,false);
    for(var j=l;j<p.a;j+=64){
        let i=base+j;
        let prob=exp(X[i]-m)/den;
        Q[i]=prob;
        O[i]=log(1.+1e4*prob);
    }
""",
    ),
    "nb_loss": elementwise(
        "XQDT",
        "RVW",
        """
    let x=X[i];let lt=T[i%p.c];let t=exp(clamp(lt,-8.,8.));
    let mu=Q[i]*D[i/p.c];
    let den=mu+t;
    // Integer counts allow exact finite sums for log-gamma and digamma differences.
    var ll=t*log(t/den)+x*(log(max(mu,1e-12))-log(den));
    var d=log(t/den)+1.-(t+x)/den;
    for(var k=0u;k<u32(x);k++){
        let a=t+f32(k);
        ll+=log(a/f32(k+1));
        d+=1./a;
    }
    R[i]=-ll;
    V[i]=(t+x)*mu/den-select(0.,x,mu>=1e-12);
    W[i]=select(0.,-t*d/f32(p.a),abs(lt)<=8.);
""",
    ),
    "nb_center": row(
        "VQR",
        "BL",
        """
    var total=0.;var loss=0.;
    for(var j=l;j<p.a;j+=64){total+=V[base+j];loss+=R[base+j];}
    let sum=reduce(total,l,false);
    let nll=reduce(loss,l,false);
    if(l==0){L[r]=nll;}
    for(var j=l;j<p.a;j+=64){
        let i=base+j;
        B[i]=(V[i]-Q[i]*sum)/f32(p.b);
    }
""",
    ),
    "nb_sample": elementwise("MVE", "Z", "Z[i]=M[i]+E[i]*exp(.5*clamp(V[i],-12.,6.));"),
    "nb_path": elementwise(
        "MVED",
        "AB",
        """
    let v=clamp(V[i],-12.,6.);
    A[i]=D[i]+ff(p.c)*M[i];
    B[i]=select(0.,.5*(D[i]*E[i]*exp(.5*v)+ff(p.c)*(exp(v)-1.)),V[i]>=-12. && V[i]<=6.);
""",
    ),
    "nb_bias": elementwise("T", "X", "X[i]+=T[i%p.c];"),
}

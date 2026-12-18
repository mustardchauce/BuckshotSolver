#pragma once
// Header included in the separate opt-in build only. The Python owner
// validates sizes and finite parameters before installing an immutable blob.
namespace bs {
constexpr int NEURAL_MARKER=-4107;
constexpr int NEURAL_TABLE=1470;
inline double neural_activation(double value,int act) {
    switch(act) {
    case 0: return value/(1.+std::exp(-value));
    case 1: return std::max(0.,value);
    case 2: return std::tanh(value);
    case 3: return value/(1.+std::abs(value));
    default: throw Abort{BAD_INPUT};
    }
}
inline double net_logit(const Fit &fit,const double *x) {
    const int kind=int(x[0])+2*int(x[2]);
    const int flag=(x[30]>0)+2*(x[41]>0);
    int indices[21];
    indices[0]=(((kind*5+int(x[6]))*5+int(x[7]))*5+int(x[8]))*2+int(x[9]);
    require(indices[0]>=0 && indices[0]<750 && (x[0]+x[1])==1);
    for(int i=0;i<20;++i) {
        const int value=int(x[30+i+(i>=10)]);
        require(value>=0 && value<=8);
        indices[i+1]=750+36*i+9*flag+value;
    }
    // nodes is a tagged in-process pointer to an aligned array of doubles
    // (never to an array of Split when the neural tag is present).
    const auto *data=reinterpret_cast<const double *>(fit.nodes);
    const int count=int(fit.weights[0]);
    require(count>0 && count<=8 && data && fit.trees==NEURAL_MARKER);
    int start=0;
    double total=0.;
    for (int j=0;j<count;j++) {
        const auto *meta=fit.weights+8+j*4;
        const int h=int(meta[0]),k=int(meta[1]),act=int(meta[2]);
        require(h>0 && h<=128 && k>0 && k<=64);
        const int next=start+NEURAL_TABLE*h+h*k+k+k+1;
        require(next<=fit.size);
        const auto *lut=data+start;
        const auto *w=lut+NEURAL_TABLE*h;
        const auto *bias=w+h*k;
        const auto *out=bias+k;
        alignas(16) double a[128],b[64];
        std::copy_n(lut+indices[0]*h,h,a);
        for (int n=1;n<=20;++n) {
            const auto *u=lut+indices[n]*h;
            for (int i=0;i<h;++i) a[i]+=u[i];
        }
        std::copy_n(bias,k,b);
        for (int i=0;i<h;++i) {
            const double v=neural_activation(a[i],act);
            const double *row=w+i*k;
            for (int t=0;t<k;++t) b[t]+=v*row[t];
        }
        double y=out[k];
        for (int i=0;i<k;++i) y+=neural_activation(b[i],act)*out[i];
        total+=meta[3]*y;
        start=next;
    }
    require(start==fit.size);
    return fit.weights[1+2*kind]*total+fit.weights[2+2*kind];
}
} // namespace bs


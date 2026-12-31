// Maximize the score of an increasing partial match with free skips.
#include <vector>
extern "C" int ordered(const double *q, int m, int n, int *a, int *b) {
    std::vector<double> f((m+1)*(n+1));
    const int stride=n+1;
    for(int i=1;i<=m;i++) for(int j=1;j<=n;j++){
        int k=i*stride+j;
        f[k]=std::max(std::max(f[k-1],f[k-stride]),f[k-stride-1]+q[(i-1)*n+j-1]);
    }
    int i=m,j=n,l=0;
    while(i && j){
        int k=i*stride+j;
        if(f[k]==f[k-1]) --j;
        else if(f[k]==f[k-stride]) --i;
        else {a[l]=--i; b[l]=--j; ++l;}
    }
    return l;
}

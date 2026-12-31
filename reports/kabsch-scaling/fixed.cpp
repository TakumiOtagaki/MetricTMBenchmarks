// Thin adapter for upstream US-align, no file parsing or residue search.
#include "TMalign.h"
#ifdef EXPORT_MOTION
extern "C" double motion(double *x, double *y, int n, double scale, double *outxyz) {
#else
extern "C" double fixed(double *x, double *y, int n, double scale) {
#endif
    vector<double*> a(n), b(n);
    for(int k=0;k<n;k++){a[k]=x+3*k; b[k]=y+3*k;}
    string s(n,'a'), sec(n,'.'), m,s1,s2;
    vector<double> distances;
    double t[3],u[3][3],tm[5]={},d=0,score=0,da=0,db=0,du=0,dc=0,out=5,
           rms=0,id=0,ali=0,ra=0;
    int l=0,na=0,nb=0;
    int status=TMalign_main(a.data(),b.data(),s.c_str(),s.c_str(),sec.c_str(),
        sec.c_str(),t,u,tm[0],tm[1],tm[2],tm[3],tm[4],d,score,da,db,du,dc,
        out,m,s1,s2,distances,rms,l,id,ali,ra,na,nb,n,n,{s,s},0,0,3,0,
        false,false,false,2,-1,0);
    if(status || nb!=n || fabs(da-scale)>1e-9) return -1;
#ifdef EXPORT_MOTION
    for(int k=0;k<n;k++) for(int j=0;j<3;j++)
        outxyz[3*k+j]=t[j]+u[j][0]*a[k][0]+u[j][1]*a[k][1]+u[j][2]*a[k][2];
#endif
    return tm[0];
}

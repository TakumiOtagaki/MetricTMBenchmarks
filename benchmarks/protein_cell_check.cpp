// Exercise rotation and translation cell upper bounds on retained feasible poses.
#include "protein_stationary.cpp"
#include <iostream>
#include <random>

int main(){
    std::mt19937_64 rng(20261207);
    auto integer=[&](int a,int b){return std::uniform_int_distribution<int>(a,b)(rng);};
    int kept=0,stationary=0;
    for(int test=0;test<6000;test++){
        ProteinSearch box;
        I d=integer(500,1000000);
        int L=2*integer(4,55),depth=integer(2,21),chart=integer(0,3);
        Q q{};q[chart]=1;
        for(int h=0;h<depth;h++){
            for(int k=0;k<4;k++)q[k]=2*q[k]+(k==chart?0:2*integer(0,1)-1);
        }
        Q at;for(int k=0;k<4;k++)at[k]=31*q[k]+(k==chart?0:integer(-31,31));
        I w=at[0],a=at[1],b=at[2],c=at[3],n=w*w+a*a+b*b+c*c;
        I m[3][3]={{n-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)},
                   {2*(a*b+c*w),n-2*(a*a+c*c),2*(b*c-a*w)},
                   {2*(a*c-b*w),2*(b*c+a*w),n-2*(a*a+b*b)}};
        V t={integer(-90000,90000),integer(-90000,90000),integer(-90000,90000)};
        box.d=box.d_lower=d;box.d2=d*d;box.use_curvature=true;box.length=L;
        I total=0;
        V previous_x{},previous_y{},previous_err{};
        for(int i=0;i<L;i++){
            V x,y,err;
            for(int k=0;k<3;k++)x[k]=integer(-4500000,4500000);
            if(test%7==1)x[2]=0;
            if(test%7==2)x[1]=x[2]=0;
            if(test%7==3 && i<L-1)x={0,0,0};
            for(int k=0;k<3;k++){
                Wide z=0;
                for(int j=0;j<3;j++)z+=Wide(m[k][j])*x[j];
                int span=i%5==0?d:std::max<I>(1,d/5);
                err[k]=integer(-span,span);
                y[k]=static_cast<I>(z/n)+t[k]+err[k];
            }
            if(test%2==0 && i%2==1) {
                for(int k=0;k<3;k++){x[k]=-previous_x[k];y[k]=2*t[k]-previous_y[k];err[k]=-previous_err[k];}
            }
            previous_x=x;previous_y=y;previous_err=err;
            I r=floor_root(norm2(err))+3;
            total+=PRECISION*d*d/(d*d+r*r);
            box.x.push_back(x);box.y.push_back(y);box.size2.push_back(norm2(x));box.weights.push_back(integer(0,1024));
        }
        box.tau_num=total/L-1;box.tau_den=PRECISION;
        if(box.tau_num<=100000)continue;
        box.prepare();Cell cell;
        if(box.pairs_exclude(q) || !box.geometry(q,cell) || box.separable(cell,4))return 1;
        for(int k=0;k<3;k++)if(t[k]<cell.translation[0][k]||t[k]>cell.translation[1][k])return 2;
        if(test%2==0){
            if(!box.mass_center(cell) || !box.mass_contract(cell))return 3;
            for(int k=0;k<3;k++)if(t[k]<cell.translation[0][k] || t[k]>cell.translation[1][k])return 4;
            stationary++;
        }
        kept++;
    }
    std::cout<<kept<<" qualifying poses and "<<stationary<<" qualifying stationary translations preserved\n";
}

// Perspective ray casting against the original labelled MP3D mesh, including occluders.
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
struct Vec {float v[3];};
static Vec minusv(const Vec&a,const Vec&b){return {{a.v[0]-b.v[0],a.v[1]-b.v[1],a.v[2]-b.v[2]}};}
static Vec cross(const Vec&a,const Vec&b){return {{a.v[1]*b.v[2]-a.v[2]*b.v[1],a.v[2]*b.v[0]-a.v[0]*b.v[2],a.v[0]*b.v[1]-a.v[1]*b.v[0]}};}
static float dot(const Vec&a,const Vec&b){return a.v[0]*b.v[0]+a.v[1]*b.v[1]+a.v[2]*b.v[2];}
struct Tri{Vec p,e,f,center;int id;};
struct Node{Vec lo,hi;int a,b,begin,end;};
static std::vector<Tri> triangles;
static std::vector<Node> nodes;
static int build(int begin,int end){
    Node n{{{1e20f,1e20f,1e20f}},{{-1e20f,-1e20f,-1e20f}},-1,-1,begin,end};
    for(int i=begin;i<end;i++)for(int k=0;k<3;k++){
        const Tri&t=triangles[i];float p=t.p.v[k],q=p+t.e.v[k],r=p+t.f.v[k];
        n.lo.v[k]=std::min(n.lo.v[k],std::min(p,std::min(q,r)));
        n.hi.v[k]=std::max(n.hi.v[k],std::max(p,std::max(q,r)));
    }
    int index=nodes.size();nodes.push_back(n);
    if(end-begin>8){
        int k=0;for(int t=1;t<3;t++)if(n.hi.v[t]-n.lo.v[t]>n.hi.v[k]-n.lo.v[k])k=t;
        int mid=(begin+end)/2;
        std::nth_element(triangles.begin()+begin,triangles.begin()+mid,triangles.begin()+end,[k](const Tri&a,const Tri&b){return a.center.v[k]<b.center.v[k];});
        int left=build(begin,mid),right=build(mid,end);nodes[index].a=left;nodes[index].b=right;
    }
    return index;
}
extern "C" void load_mesh(const Vec*points,const int*faces,const int*ids,int count){
    triangles.resize(count);nodes.clear();
    for(int i=0;i<count;i++){
        const Vec&p=points[faces[i*3]],&q=points[faces[i*3+1]],&r=points[faces[i*3+2]];
        triangles[i]={p,minusv(q,p),minusv(r,p),{{(p.v[0]+q.v[0]+r.v[0])/3,(p.v[1]+q.v[1]+r.v[1])/3,(p.v[2]+q.v[2]+r.v[2])/3}},ids[i]};
    }
    build(0,count);
}
static float box(const Node&n,const Vec&o,const Vec&inv,float best){
    float lo=.015f,hi=best;
    for(int k=0;k<3;k++){
        float a=(n.lo.v[k]-o.v[k])*inv.v[k],b=(n.hi.v[k]-o.v[k])*inv.v[k];if(a>b)std::swap(a,b);
        lo=std::max(lo,a);hi=std::min(hi,b);
    }return lo<=hi?lo:1e20f;
}
static void hit(int at,const Vec&o,const Vec&d,const Vec&inv,float&best,int&obj){
    const Node&n=nodes[at];
    if(n.a>=0){
        float a=box(nodes[n.a],o,inv,best),b=box(nodes[n.b],o,inv,best);
        if(a<b){if(a<=best)hit(n.a,o,d,inv,best,obj);if(b<=best)hit(n.b,o,d,inv,best,obj);}
        else{if(b<=best)hit(n.b,o,d,inv,best,obj);if(a<=best)hit(n.a,o,d,inv,best,obj);}
        return;
    }
    for(int j=n.begin;j<n.end;j++){
        const Tri&t=triangles[j];Vec h=cross(d,t.f);float det=dot(t.e,h);if(std::abs(det)<1e-10f)continue;
        float invdet=1/det;Vec s=minusv(o,t.p);float u=invdet*dot(s,h);if(u<0||u>1)continue;
        Vec q=cross(s,t.e);float v=invdet*dot(d,q);if(v<0||u+v>1)continue;
        float dist=invdet*dot(t.f,q);if(dist>.015f&&dist<best){best=dist;obj=t.id;}
    }
}
extern "C" void view(float x,float y,float z,float yaw,int width,int height,int*ids,float*depth){
    float a=yaw*3.14159265359f/180,si=std::sin(a),co=std::cos(a),focal=.5f*width/std::tan(79.f*3.14159265359f/360.f);
    Vec o{{x,-z,y}};
    for(int v=0;v<height;v++)for(int u=0;u<width;u++){
        float r=(u+.5f-width*.5f)/focal,up=(height*.5f-v-.5f)/focal;
        Vec d{{si+r*co,co-r*si,up}},inv;for(int k=0;k<3;k++)inv.v[k]=1.f/(std::abs(d.v[k])>1e-15f?d.v[k]:1e-15f);
        int obj=-1;float best=30;hit(0,o,d,inv,best,obj);ids[v*width+u]=obj;depth[v*width+u]=best;
    }
}

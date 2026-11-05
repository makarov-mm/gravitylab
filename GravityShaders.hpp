#pragma once
#include <string>
namespace gravity::shaders {
inline const std::string common = R"GLSL(#version 430 core
layout(std430,binding=0) buffer Positions {vec4 positions[];};
layout(std430,binding=1) buffer Velocities {vec4 velocities[];};
layout(std430,binding=2) buffer Accelerations {vec4 accelerations[];};
layout(std430,binding=3) buffer History {vec4 history[];};
layout(std430,binding=4) buffer Tracks {uint tracks[];};
struct Metric {vec4 energy;vec4 momentum;vec4 angular;vec4 center;vec4 bounds;};
layout(std430,binding=5) buffer Metrics {Metric metrics[];};
struct Line {vec4 p;vec4 color;};
layout(std430,binding=6) buffer Lines {Line lines[];};
uniform int count,externalActive,trackCount,head,samples,showTrails,colorMode;
uniform float dt,softening,externalMass,initialSpeed,markerSize;
uniform vec3 attractor;
vec3 population(float group) {return group<.5?vec3(.20,.68,1.):(group<1.5?vec3(1.,.40,.13):vec3(.65,.49,1.));}
bool invalid(vec3 v) {return any(isnan(v))||any(isinf(v));}
)GLSL";
inline const std::string force = R"GLSL(
layout(local_size_x=128) in;
shared vec4 tile[128];
void main() {
    uint id=gl_GlobalInvocationID.x,k=gl_LocalInvocationID.x;
    bool validLane=id<uint(count); vec3 p=validLane?positions[id].xyz:vec3(0);
    vec4 sum=vec4(0),correction=vec4(0);
    for(int base=0;base<count;base+=128) {
        int source=base+int(k); tile[k]=source<count?positions[source]:vec4(0); barrier();
        if(validLane) for(int j=0;j<min(128,count-base);++j) {
            if(base+j==int(id)) continue;
            vec3 delta=tile[j].xyz-p; float inverse=inversesqrt(dot(delta,delta)+softening*softening);
            vec4 term=vec4(delta*(tile[j].w*inverse*inverse*inverse),-tile[j].w*inverse);
            // Compensated accumulation reduces single-precision summation error.
            vec4 adjusted=term-correction,updated=sum+adjusted;
            correction=(updated-sum)-adjusted; sum=updated;
        }
        // Tail lanes must reach both barriers, even when id >= count.
        barrier();
    }
    if(validLane) {
        if(externalActive!=0) {
            vec3 delta=attractor-p; float e=max(softening,.12);
            float inverse=inversesqrt(dot(delta,delta)+e*e);
            sum.xyz+=externalMass*delta*inverse*inverse*inverse;
        }
        accelerations[id]=sum; // w contains INTERNAL potential only, excluding self.
    }
}
)GLSL";
inline const std::string drift = R"GLSL(
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;if(i>=uint(count))return;
    velocities[i].xyz+=.5*dt*accelerations[i].xyz;
    positions[i].xyz+=dt*velocities[i].xyz;
}
)GLSL";
inline const std::string kick = R"GLSL(
layout(local_size_x=128) in;
void main() {uint i=gl_GlobalInvocationID.x;if(i<uint(count))velocities[i].xyz+=.5*dt*accelerations[i].xyz;}
)GLSL";
inline const std::string normalize = R"GLSL(
layout(local_size_x=128) in;
void main() {
    uint i=gl_GlobalInvocationID.x;if(i>=uint(count))return;
    float factor=sqrt(max(0.,-.5*metrics[0].energy.y/max(metrics[0].energy.x,1e-20)))*initialSpeed;
    velocities[i].xyz*=factor;
}
)GLSL";
inline const std::string reduce = R"GLSL(
layout(local_size_x=128) in;
shared vec4 e[128],p[128],l[128],c[128],b[128];
void main() {
    uint i=gl_GlobalInvocationID.x,k=gl_LocalInvocationID.x;
    e[k]=vec4(0);p[k]=vec4(0);l[k]=vec4(0);c[k]=vec4(0);b[k]=vec4(0,0,1e30,0);
    if(i<uint(count)) {
        vec4 pos=positions[i],vel=velocities[i],acc=accelerations[i];
        bool bad=invalid(pos.xyz)||invalid(vel.xyz)||invalid(acc.xyz)||isnan(acc.w)||isinf(acc.w)||isnan(pos.w)||isinf(pos.w)||pos.w<=0.;
        if(bad) e[k].z=1.;
        else {
            e[k]=vec4(.5*pos.w*dot(vel.xyz,vel.xyz),.5*pos.w*acc.w,0,pos.w);
            p[k]=vec4(pos.w*vel.xyz,pos.w*length(vel.xyz));
            l[k]=vec4(pos.w*cross(pos.xyz,vel.xyz),length(pos.xyz));
            c[k]=vec4(pos.w*pos.xyz,length(vel.xyz));
            b[k]=vec4(length(acc.xyz),abs(pos.z),pos.w,pos.w);
        }
    }
    barrier();
    for(uint s=64;s>0;s>>=1) {if(k<s) {
        e[k]+=e[k+s];p[k]+=p[k+s];l[k]=vec4(l[k].xyz+l[k+s].xyz,max(l[k].w,l[k+s].w));
        c[k]=vec4(c[k].xyz+c[k+s].xyz,max(c[k].w,c[k+s].w));
        b[k]=vec4(max(b[k].xy,b[k+s].xy),min(b[k].z,b[k+s].z),max(b[k].w,b[k+s].w));
    }barrier();}
    if(k==0) {uint outId=gl_WorkGroupID.x+1;metrics[outId].energy=e[0];metrics[outId].momentum=p[0];metrics[outId].angular=l[0];metrics[outId].center=c[0];metrics[outId].bounds=b[0];}
}
)GLSL";
inline const std::string finalReduce = R"GLSL(
layout(local_size_x=128) in;
void main() {
    if(gl_GlobalInvocationID.x!=0)return;
    Metric result;result.energy=vec4(0);result.momentum=vec4(0);result.angular=vec4(0);result.center=vec4(0);result.bounds=vec4(0,0,1e30,0);
    for(int i=1;i<=(count+127)/128;++i) {
        result.energy+=metrics[i].energy;result.momentum+=metrics[i].momentum;
        result.angular=vec4(result.angular.xyz+metrics[i].angular.xyz,max(result.angular.w,metrics[i].angular.w));
        result.center=vec4(result.center.xyz+metrics[i].center.xyz,max(result.center.w,metrics[i].center.w));
        result.bounds=vec4(max(result.bounds.xy,metrics[i].bounds.xy),min(result.bounds.z,metrics[i].bounds.z),max(result.bounds.w,metrics[i].bounds.w));
    }
    metrics[0]=result;
}
)GLSL";
inline const std::string record = R"GLSL(
layout(local_size_x=128) in;
void main() {uint i=gl_GlobalInvocationID.x;if(i<uint(trackCount))history[head*trackCount+i]=positions[tracks[i]];}
)GLSL";
inline const std::string packLines = R"GLSL(
layout(local_size_x=128) in;
void main() {
    int i=int(gl_GlobalInvocationID.x),segments=showTrails!=0?max(samples-1,0):0;
    int vertices=trackCount*segments*2;
    if(i<vertices) {
        int segment=(i/2)%segments,track=(i/2)/segments,endpoint=i%2;
        int slot=(head-(samples-1)+segment+endpoint+256)%256;
        lines[i].p=vec4(history[slot*trackCount+track].xyz,1);
        float age=float(segment+endpoint)/max(float(segments),1.);
        lines[i].color=vec4(population(velocities[tracks[track]].w),.04+.40*age*age);
    } else if(i<vertices+6) {
        int j=i-vertices,axis=j/2;vec3 d=vec3(0);d[axis]=markerSize*(j%2==0?-1.:1.);
        lines[i].p=vec4(attractor+d,1);lines[i].color=vec4(1.,.88,.25,externalActive!=0?1.:0.);
    }
}
)GLSL";
// Rendering uses vertex attributes, so no vertex-stage SSBO support is required.
inline const std::string pointVertex = R"GLSL(#version 430 core
layout(location=0) in vec4 position;
layout(location=1) in vec4 velocity;
layout(location=2) in vec4 acceleration;
uniform mat4 view,projection;
uniform float pointSize,maxPointSize;
uniform int colorMode;
out vec3 tint;
vec3 population(float group){return group<.5?vec3(.2,.68,1.):(group<1.5?vec3(1.,.4,.13):vec3(.65,.49,1.));}
void main() {
    gl_Position=projection*view*vec4(position.xyz,1);
    gl_PointSize=clamp(pointSize*(position.w>.05?5.:1.),1.,maxPointSize);
    tint=population(velocity.w);
    if(colorMode==1) tint=mix(vec3(.12,.35,1.),vec3(1.,.85,.18),1.-exp(-.6*length(velocity.xyz)));
    if(colorMode==2) tint=mix(vec3(.20,.8,.85),vec3(1.,.22,.32),1.-exp(.25*acceleration.w));
    if(position.w>.05)tint=mix(tint,vec3(1),.35);
}
)GLSL";
inline const std::string pointFragment = R"GLSL(#version 430 core
in vec3 tint;out vec4 color;
void main() {
    vec2 d=gl_PointCoord*2.-1.;float r2=dot(d,d);if(r2>1.)discard;
    float halo=exp(-3.*r2),core=pow(max(0.,1.-r2),4.);
    color=vec4(mix(tint,vec3(1),core*.55),halo*.85);
}
)GLSL";
inline const std::string lineVertex = R"GLSL(#version 430 core
layout(location=0) in vec4 position;layout(location=1) in vec4 vertexColor;
uniform mat4 view,projection;out vec4 tint;
void main(){gl_Position=projection*view*vec4(position.xyz,1);tint=vertexColor;}
)GLSL";
inline const std::string lineFragment = R"GLSL(#version 430 core
in vec4 tint;out vec4 color;void main(){color=tint;}
)GLSL";
} // namespace gravity::shaders


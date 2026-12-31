// gather/scatter against the per-texel loop on random surfaces
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include "gcn_tiling.h"
static uint32_t R(uint32_t n){return (uint32_t)rand()%n;}
int main(void){ int n=0,skip=0; for(int k=0;k<6000;k++){ GcnTiling t; memset(&t,0,sizeof t);
 static const uint32_t bits[]={8,16,32,64,128}; static const uint32_t arr[]={2,4}; static const uint32_t sp[]={64,128,256,512,1024,2048};
 t.bits=bits[R(5)]; t.array=arr[R(2)]; t.macro=t.array==4; t.micro=R(3); if(t.micro==GCN_ROTATED_MICRO) t.micro=0;
 t.pipe=R(2)?GCN_P8_32x32_16x16:GCN_P8_32x32_8x16; t.samples=1; t.thick=1; t.banks=R(2)?16:8; t.bw=1<<R(2); t.bh=1<<R(3); t.aspect=1<<R(2); t.split=sp[R(6)];
 t.levels=1; t.layers=1+R(3); t.width=1+R(200); t.height=1+R(200);
 uint32_t mw=8*t.bw*8*t.aspect, mh=8*t.bh*t.banks/t.aspect; if(!t.macro) mw=mh=8;
 t.mip_pitch[0]=(t.width+mw-1)/mw*mw; t.mip_height[0]=(t.height+mh-1)/mh*mh;
 t.size=(uint64_t)t.mip_pitch[0]*t.mip_height[0]*t.layers*t.bits/8; uint32_t bpe=t.bits/8;
 uint8_t*src=malloc(t.size),*a=calloc(1,(size_t)t.width*t.height*t.layers*bpe),*b=calloc(1,(size_t)t.width*t.height*t.layers*bpe),*back=calloc(1,t.size),*back2=calloc(1,t.size);
 for(uint64_t i=0;i<t.size;i++) src[i]=(uint8_t)rand(); size_t sl=(size_t)t.width*t.height*bpe; bool out=false;
 for(uint32_t z=0;z<t.layers;z++)for(uint32_t y=0;y<t.height;y++)for(uint32_t x=0;x<t.width;x++){ uint32_t o=GcnTiledOffset(&t,0,x,y,z); if(o+bpe>t.size){out=true;continue;} memcpy(a+z*sl+((size_t)y*t.width+x)*bpe,src+o,bpe); memcpy(back+o,src+o,bpe);}
 const char*e=GcnGatherMipStridedRows(&t,0,0,0,src,b,t.width,sl,0,~0u);
 if(out||e){skip++; if(!!e!=out){printf("bounds differ %s\n",e?e:"-");return 1;}} else { if(memcmp(a,b,sl*t.layers)){printf("gather differs k=%d bits=%u arr=%u\n",k,t.bits,t.array);return 1;}
 e=GcnScatterMipStridedRange(&t,0,0,b,t.width,sl,back2,0,~0u); if(e||memcmp(back,back2,t.size)){printf("scatter differs %s\n",e?e:"");return 1;} n++; }
 free(src);free(a);free(b);free(back);free(back2);} printf("ok %d same, %d out of bounds in both\n",n,skip); }

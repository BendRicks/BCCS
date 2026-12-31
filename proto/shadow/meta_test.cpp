// What a fill of a CMASK or HTILE surface says about its picture (capture/native/meta.h).
// c++ -std=c++20 -fsanitize=address,undefined -Ishadow/stub -Icapture/native -o /tmp/meta_test shadow/meta_test.cpp && /tmp/meta_test
#include <cassert>
#include "meta.h"
int main(){ Native::MetaTable t;
 t.Note(0x1000,1,false,0x9000,256); t.Note(0x2000,2,true,0x1A000);
 for(u32 s=0;s<6;s++){assert(t.IsMetaCleared(0x9000,s)); t.TouchMeta(0x9000,s,false);assert(!t.IsMetaCleared(0x9000,s));}
 assert(t.FillMeta(0x9100,512,0)==1); assert(!t.IsMetaCleared(0x9000,0)&&t.IsMetaCleared(0x9000,1)&&t.IsMetaCleared(0x9000,2)&&!t.IsMetaCleared(0x9000,3));
 t.FillMeta(0x9000,256*64,0xCCCCCCCC); for(u32 s=0;s<64;s++)assert(!t.IsMetaCleared(0x9000,s));
 t.TouchMeta(0x1A000,0,false); assert(!t.IsStencilCleared(0x1A000,0));
 t.FillMeta(0x1A000,4096,0xfffff30f); assert(!t.IsMetaCleared(0x1A000,0)&&!t.IsStencilCleared(0x1A000,0));
 t.FillMeta(0x1A000,4096,0xfffff300); assert(t.IsMetaCleared(0x1A000,0)&&!t.IsStencilCleared(0x1A000,0));
 t.FillMeta(0x1A000,4096,0); assert(t.IsStencilCleared(0x1A000,0)); t.TouchStencil(0x1A000,0); assert(!t.IsStencilCleared(0x1A000,0)&&t.IsMetaCleared(0x1A000,0));
 t.TouchMeta(0x9000,0,false);t.TouchMeta(0x1A000,0,false);
 assert(t.FillMeta(0x8000,0x14000,0)==2); assert(t.IsMetaCleared(0x9000,0)&&t.IsMetaCleared(0x1A000,0));
 assert(t.FillMeta(0x8000,0x1000,0)==0); puts("meta ok"); }

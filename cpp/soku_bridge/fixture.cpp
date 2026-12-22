// Native ABI oracle. Test both directions without loading a game DLL into Python.
#include "wire.hpp"
#include "ext_budget.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <io.h>
#include <fcntl.h>
template<class T> bool check(u16 kind,const T& expected) {
 Header h{};T body{};
 return fread(&h,sizeof h,1,stdin)==1 && h.tag==magic && h.ver==version &&
   h.kind==kind && h.length==sizeof(T) && h.seq==0x12345678 &&
   fread(&body,sizeof body,1,stdin)==1 && !memcmp(&body,&expected,sizeof body);
}
Frame sample(int n) {
 Frame f{21,u16(n),12,996,5,2,3,1,1,0}; f.p[0].x=-12.5f; f.p[0].face=-1; f.p[1].hp=-32768;f.p[1].cards[4]=65535;f.p[1].keys={-1,1,63};
 f.p[0].maxSpirit=800;f.p[0].spiritRegenDelay=117;f.p[1].timeWithBrokenOrb=293;f.p[1].groundDashCount=2;
 f.p[0].grazeTimer=7; f.p[1].grazeFrame=1; f.p[1].hits=5; f.p[1].damage=1252; return f;
}
// Exercise the exact allocation-free selector linked into the bridge.
static int wideSample(){
 using namespace ext_budget;
 static_assert(priority(true,1,0,0,6,0,0x20000)==live);
 static_assert(priority(true,1,0,0,6,0,0x30000)==boxed);
 static_assert(priority(true,1,0,0,7,0,0x30000)==live);
 static_assert(priority(true,1,0,0,1,0,0)==boxed);
 static_assert(priority(true,0,0,0,0,0,0)==active);
 static_assert(priority(false,0,0,0,0,1,0)==inactive);
 constexpr unsigned n=extObjCap+8;
 ExtObjV3 objects[n]{};
 for(unsigned i=0;i<n;++i){objects[i].id=i+1;objects[i].active=1;}
 auto* tail=objects+extObjCap;
 tail[0].nAttack=1;tail[0].aflags=0x41000F;
 tail[1].nAttack=1;tail[1].collisionType=1;
 tail[2].collisionLimit=1;tail[3].nHurt=1;tail[4].hp=1;tail[5].aflags=0x404;
 tail[7].active=0;
 auto rank=[](const ExtObjV3* o){
  return priority(o->active,o->nAttack,o->nHurt,o->hp,o->collisionType,o->collisionLimit,o->aflags);
 };
 auto walk=[&](auto visit){for(auto& o:objects)visit(&o);};
 unsigned selected[extObjCap]{};u16 total=0;
 for(unsigned cap:{0u,1u,16u,64u,128u,extLegacyCap,384u,extObjCap}){
  unsigned used=0;
  auto take=[&](const ExtObjV3* o){selected[used++]=o->id;};
  if(ext_budget::write(n,cap,total,walk,rank,take)!=cap || used!=cap || total!=n)return 3;
  if(cap==1 && selected[0]!=extObjCap+1)return 4;
  for(unsigned k=0;k<used;++k)if(k && selected[k-1]>=selected[k])return 5;
  if(cap>=6 && (selected[cap-6]!=extObjCap+1 || selected[cap-1]!=extObjCap+6))return 6;
 }
 unsigned calls=0,used=0;
 auto all=[&](auto visit){for(unsigned k=0;k<extObjCap;++k)visit(&objects[k]);};
 if(ext_budget::write(extObjCap,extObjCap,total,all,[&](auto o){++calls;return rank(o);},
    [&](auto){++used;})!=extObjCap || calls || used!=extObjCap)return 7;
 ExtHead head{1,0,0,0,u8(extObjV2|extObjV3|extV14|extWideObjects),{n,extObjCap},{extObjCap,extObjCap}};
 ExtPlayer players[2]{};ExtPlayerV14 v[2]{};
 ExtBox box{10,20,30,40};
 Header h{magic,version,6,u32(sizeof head+sizeof players+sizeof v+2*extObjCap*sizeof(ExtObjV3)+3*sizeof box),1};
 auto emit=[](const auto& x){return fwrite(&x,sizeof x,1,stdout)==1;};
 if(!emit(h)||!emit(head)||!emit(players))return 8;
 for(unsigned id:selected){
  const auto& o=objects[id-1];
  if(!emit(o))return 9;
  if((o.nHurt || o.nAttack) && !emit(box))return 10;
 }
 for(unsigned k=0;k<extObjCap;++k)if(!emit(objects[k]))return 11;
 return !emit(v);
}
int main(int argc,char** argv){
 if(argc!=2)return 2;
 _setmode(_fileno(stdout),_O_BINARY);_setmode(_fileno(stdin),_O_BINARY);
 if(!strcmp(argv[1],"ext-wide"))return wideSample();
 if(!strcmp(argv[1],"dual")){
  Header h{magic,version,5,sizeof(DualInput),0x12345678};
  DualInput d{{{-1,1,63},{1,-1,17}}};
  return !(fwrite(&h,sizeof h,1,stdout)==1 && fwrite(&d,sizeof d,1,stdout)==1);
 }
 if(!strcmp(argv[1],"check-frame"))return !(check(2,sample(0)) && getchar()==EOF);
 if(!strcmp(argv[1],"check")){
  return !(check(1,Hello{2,1,128}) && check(3,Input{-1,1,63}) && check(4,Control{1}) && check(5,DualInput{{{-1,1,63},{1,-1,17}}}) && getchar()==EOF);
 }
 const bool isExt=!strcmp(argv[1],"ext"), isExtNet=!strcmp(argv[1],"ext-net"),
            isExtV14=!strcmp(argv[1],"ext-v14"), isExtNetV14=!strcmp(argv[1],"ext-net-v14"),
            isExtV14Obj3=!strcmp(argv[1],"ext-v14-obj3");
 if(isExt || isExtNet || isExtV14 || isExtNetV14 || isExtV14Obj3){
  const bool withNet=isExtNet || isExtNetV14;
  const bool withConf=isExtNetV14;
  const bool withV14=isExtV14 || isExtNetV14 || isExtV14Obj3;
  const bool withObj3=isExtV14Obj3;
  auto bits=[](float f){u32 v;memcpy(&v,&f,4);return v;};
  ExtHead head{0x01020304,17,18,33,u8(extObjV2|(withObj3?extObjV3:0)|(withNet?extNet:0)|(withConf?extConfirmed:0)|(withV14?extV14:0)),{3,1},{2,1}};
  ExtNet net{2,5,4,3,0x0102,3,1};
  ExtConfirmed conf{4321,0};
  ExtPlayer pl[2]{};
  auto& a=pl[0];
  a.frame=123456;a.image=0x00050011;a.fflags=0x25;a.aflags=0x400008;a.hitstop=-3;a.nAttack=1;a.nHurt=2;a.hurtRot=2;a.attackRot=1;
  a.hurt[0]={1,2,3,4};a.hurt[1]={-5,-6,7,8};a.attack[0]={10,20,30,40};a.attackRotBox[0]={-1,-2,-3,-4};
  a.timeStop=-1;a.correction=0x28;a.cardCount=3;a.comboRate=bits(0.85f);a.comboLimit=40;a.cardGauge=499;
  a.speedPower=bits(1.5f);a.attackPower=bits(1.25f);a.defensePower=bits(0.75f);
  for(int i=0;i<5;i++)a.cardCost[i]=u16(i<3?i+1:65535);
  for(int i=0;i<16;i++)a.skills[i]=u8(i<4?i:255);
  a.sorTimer=-1;a.healTimer=300;a.grimoires=2;a.fans=3;a.dolls=bits(1.0f);a.rod=bits(4.0f);a.dragonStar=7;a.drops=3;a.dropTimer=600;
  a.keyValid=1;a.tailLen=0x5C;for(int i=0;i<8;i++)a.keys[i]=i*3-5;a.tail[0]=1;a.tail[0x46]=0x34;a.tail[0x47]=0x12;a.tail[0x5B]=0xEE;
  pl[1].frame=0xFFFFFFFF;pl[1].image=0x80000000;pl[1].hitstop=12;pl[1].keyValid=2;pl[1].keys[2]=77;pl[1].tailLen=4;pl[1].tail[3]=9;
  ExtObj o[3]{};
  o[0]={0x12345678,bits(1.5f),bits(-2.5f),bits(3.0f),bits(-4.0f),601,0x00030154,0x400,0x400000,856,-3000,2,-1,2,1,0,2,1,2,3,6,-1,5,-7};
  o[1].id=0;
  o[2]={0x0BADF00D,bits(640.0f),bits(0.0f),0,0,5,221,0,0,805,0,0,1,1,0,0,0,0,0,0,0,0,0,0};
  ExtBox b0[]={{11,12,13,14},{21,22,23,24},{31,32,33,34},{41,42,43,44}}; // hurt, attack 0, attack 1, rotation of attack 1
  ExtBox b2[]={{-100,-200,100,0}};
  ExtPlayerV14 v14[2]{};
  v14[0].deckRemaining=14;v14[0].handCardUsed=6;v14[0].hasSpotlight=1;v14[0].confusionTimer=180;
  v14[0].magicPotionTimer=bits(240.5f);v14[0].stopwatchTimer=95;
  for(int i=0;i<16;i++)v14[0].skillLevelsRaw[i]=u8(i%5);
  v14[0].chargedAttack=1;v14[0].redHp=8250;v14[0].flightSpeed=bits(11.5f);v14[0].flightAngle=bits(-45.0f);
  v14[0].meleeInvulTimer=12;v14[0].grabInvulTimer=8;v14[0].projectileInvulTimer=-1;
  v14[0].superarmorDamageTaken=1750;v14[0].skillCancelCount=3;
  v14[0].skillCancelsUsed[0]=1;v14[0].skillCancelsUsed[2]=1;v14[0].skillCancelsUsed[4]=1;
  v14[0].riverMistCounter=420;v14[0].riverMistSpeed=bits(-2.25f);v14[0].spellStopCounter=45;
  v14[1].deckRemaining=20;v14[1].handCardUsed=0;v14[1].hasSpotlight=0;v14[1].confusionTimer=-1;
  v14[1].magicPotionTimer=bits(0.0f);v14[1].stopwatchTimer=0;
  v14[1].skillLevelsRaw[0]=4;v14[1].skillLevelsRaw[15]=2;
  v14[1].chargedAttack=0;v14[1].redHp=10000;v14[1].flightSpeed=bits(0.0f);v14[1].flightAngle=bits(135.0f);
  v14[1].meleeInvulTimer=0;v14[1].grabInvulTimer=15;v14[1].projectileInvulTimer=30;
  v14[1].superarmorDamageTaken=0;v14[1].skillCancelCount=1;v14[1].skillCancelsUsed[1]=1;
  v14[1].riverMistCounter=-10;v14[1].riverMistSpeed=bits(3.5f);v14[1].spellStopCounter=0;
  ExtObjV3 o3[3]{};
  static_assert(sizeof(o[0])==sizeof(ExtObj));
  for(int k=0;k<3;k++)memcpy(&o3[k],&o[k],sizeof o[k]);
  o3[0].sequence=7;o3[0].pose=2;
  o3[1].sequence=0;o3[1].pose=0;
  o3[2].sequence=8;o3[2].pose=1;
  const size_t objRecSz=withObj3?sizeof(ExtObjV3):sizeof(ExtObj);
  const u32 bodyLen=u32(sizeof head+sizeof pl+3*objRecSz+sizeof b0+sizeof b2
    +(withNet?sizeof net:0)+(withConf?sizeof conf:0)+(withV14?sizeof v14:0));
  Header h{magic,version,6,bodyLen,0x12345678};
  auto writeObj=[&](int idx){
   return withObj3?(fwrite(&o3[idx],sizeof o3[idx],1,stdout)==1):(fwrite(&o[idx],sizeof o[idx],1,stdout)==1);
  };
  return !(fwrite(&h,sizeof h,1,stdout)==1 && fwrite(&head,sizeof head,1,stdout)==1 && fwrite(pl,sizeof pl,1,stdout)==1 &&
    writeObj(0) && fwrite(b0,sizeof b0,1,stdout)==1 && writeObj(1) &&
    writeObj(2) && fwrite(b2,sizeof b2,1,stdout)==1 &&
    (!withNet || fwrite(&net,sizeof net,1,stdout)==1) &&
    (!withConf || fwrite(&conf,sizeof conf,1,stdout)==1) &&
    (!withV14 || fwrite(v14,sizeof v14,1,stdout)==1));
 }
 if(!strcmp(argv[1],"confirmed")){
  const u32 sq=0x12345678;
  Frame f=sample(1);Obj o{1.5f,-2.0f,3.0f,0,30,20,1,1,1,0,2};
  Header h{magic,version,2,u32(sizeof f+sizeof o),sq};
  bool ok=fwrite(&h,sizeof h,1,stdout)==1 && fwrite(&f,sizeof f,1,stdout)==1 && fwrite(&o,sizeof o,1,stdout)==1;
  ExtHead head{1003,17,18,33,u8(extObjV2|extNet|extConfirmed),{0,0},{0,0}};
  ExtPlayer pl[2]{};pl[0].frame=77;pl[1].keyValid=1;
  ExtNet net{0,2,3,1,0,3,1};ExtConfirmed conf{1001,2};
  h={magic,version,6,u32(sizeof head+sizeof pl+sizeof net+sizeof conf),sq};
  ok=ok && fwrite(&h,sizeof h,1,stdout)==1 && fwrite(&head,sizeof head,1,stdout)==1 && fwrite(pl,sizeof pl,1,stdout)==1 &&
     fwrite(&net,sizeof net,1,stdout)==1 && fwrite(&conf,sizeof conf,1,stdout)==1;
  const u32 frs[2]={1000u,1001u};
  for(u32 fr:frs){
   Frame cf=sample(fr==1000?1:0);cf.p[0].hp=i16(fr-900);
   ExtHead ch{fr,17,18,33,u8(extObjV2|(fr==1001?extTruncated:0)),{fr==1001?u16(300):u16(0),0},{0,0}};
   ExtPlayer cp[2]{};cp[1].frame=fr;
   const u32 fl=sizeof cf+(fr==1000?sizeof o:0);
   h={magic,version,7,u32(8+fl+sizeof ch+sizeof cp),sq};
   ok=ok && fwrite(&h,sizeof h,1,stdout)==1 && fwrite(&fr,4,1,stdout)==1 && fwrite(&fl,4,1,stdout)==1 &&
      fwrite(&cf,sizeof cf,1,stdout)==1 && (fr!=1000 || fwrite(&o,sizeof o,1,stdout)==1) &&
      fwrite(&ch,sizeof ch,1,stdout)==1 && fwrite(cp,sizeof cp,1,stdout)==1;
  }
  return !ok;
 }
 int n=atoi(argv[1]);if(n<0||n>128)return 2;
 Header h{magic,version,2,u32(sizeof(Frame)+n*sizeof(Obj)),0xffffffff};
 Frame f=sample(n);
 fwrite(&h,sizeof h,1,stdout);fwrite(&f,sizeof f,1,stdout);
 for(int i=0;i<n;i++){Obj o{float(i),-1,2,-3,4,5,1,1,1,6,9};fwrite(&o,sizeof o,1,stdout);}
}

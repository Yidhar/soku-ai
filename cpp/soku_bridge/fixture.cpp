// Native ABI oracle. Test both directions without loading a game DLL into Python.
#include "wire.hpp"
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
int main(int argc,char** argv){
 if(argc!=2)return 2;
 _setmode(_fileno(stdout),_O_BINARY);_setmode(_fileno(stdin),_O_BINARY);
 if(!strcmp(argv[1],"dual")){
  Header h{magic,version,5,sizeof(DualInput),0x12345678};
  DualInput d{{{-1,1,63},{1,-1,17}}};
  return !(fwrite(&h,sizeof h,1,stdout)==1 && fwrite(&d,sizeof d,1,stdout)==1);
 }
 if(!strcmp(argv[1],"check-frame"))return !(check(2,sample(0)) && getchar()==EOF);
 if(!strcmp(argv[1],"check")){
  return !(check(1,Hello{2,1,128}) && check(3,Input{-1,1,63}) && check(4,Control{1}) && check(5,DualInput{{{-1,1,63},{1,-1,17}}}) && getchar()==EOF);
 }
 if(!strcmp(argv[1],"ext")){
  // One extension packet with every field set to a distinct value (tests/test_wire_ext.py decodes it).
  auto bits=[](float f){u32 v;memcpy(&v,&f,4);return v;};
  ExtHead head{0x01020304,17,18,33,0,{3,1},{2,1}};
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
  o[0]={0x12345678,bits(1.5f),bits(-2.5f),bits(3.0f),bits(-4.0f),601,0x00030154,0x400,0x400000,856,-3000,2,-1,2,1,0,2,1};
  o[1].id=0;
  o[2]={0x0BADF00D,bits(640.0f),bits(0.0f),0,0,5,221,0,0,805,0,0,1,1,0,0,0,0};
  ExtBox b0[]={{11,12,13,14},{21,22,23,24},{31,32,33,34},{41,42,43,44}}; // hurt, attack 0, attack 1, rotation of attack 1
  ExtBox b2[]={{-100,-200,100,0}};
  Header h{magic,version,6,u32(sizeof head+sizeof pl+sizeof o+sizeof b0+sizeof b2),0x12345678};
  return !(fwrite(&h,sizeof h,1,stdout)==1 && fwrite(&head,sizeof head,1,stdout)==1 && fwrite(pl,sizeof pl,1,stdout)==1 &&
    fwrite(&o[0],sizeof o[0],1,stdout)==1 && fwrite(b0,sizeof b0,1,stdout)==1 && fwrite(&o[1],sizeof o[1],1,stdout)==1 &&
    fwrite(&o[2],sizeof o[2],1,stdout)==1 && fwrite(b2,sizeof b2,1,stdout)==1);
 }
 int n=atoi(argv[1]);if(n<0||n>128)return 2;
 Header h{magic,version,2,u32(sizeof(Frame)+n*sizeof(Obj)),0xffffffff};
 Frame f=sample(n);
 fwrite(&h,sizeof h,1,stdout);fwrite(&f,sizeof f,1,stdout);
 for(int i=0;i<n;i++){Obj o{float(i),-1,2,-3,4,5,1,1,1,6,9};fwrite(&o,sizeof o,1,stdout);}
}

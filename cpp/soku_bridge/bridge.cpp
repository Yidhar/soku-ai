#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <windows.h>
#include <objbase.h>
#include <SokuLib.hpp>
#include <filesystem>
#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>
#include <intrin.h>
#include "wire.hpp"
#include "ext_budget.hpp"
HRESULT nullSound(REFIID iid,void** out); // null_sound.cpp
namespace {
namespace S=SokuLib;
SOCKET listener=INVALID_SOCKET, peer=INVALID_SOCKET;
bool control=false,lockstep=false,selfplay=false;
int characters[2]{},difficulty=1;
DWORD barrierMs=10000;
S::KeymapManager secondSelectKeyboard{};
[[noreturn]] void finish(UINT code){
 if(peer!=INVALID_SOCKET)closesocket(peer);
 if(listener!=INVALID_SOCKET)closesocket(listener);
 WSACleanup();ExitProcess(code);
}
bool readable(SOCKET fd,DWORD ms){
 fd_set rd;FD_ZERO(&rd);FD_SET(fd,&rd);
 timeval tv{long(ms/1000),long(ms%1000)*1000};
 return select(0,&rd,nullptr,nullptr,&tv)==1;
}
bool headless=false,fast=false,batch=false,helloSent=false,closing=false,vsComSmoke=false,allowNetplay=false;
bool ext=false; // SOKU_BRIDGE_EXT=1: an extension packet follows every frame packet (see sendExt)
DWORD battleThread=0;
unsigned side=0;
u32 seq=0;
std::array<char,256> rx{};
int used=0;
std::array<Input,2> pending{};
int lease=0;
std::array<S::KeyInput,2> held{};
int (S::BattleManager::*original)();
int (S::BattleServer::*svOriginal)();
int (S::BattleClient::*clOriginal)();
void drop(){if(peer!=INVALID_SOCKET)closesocket(peer);peer=INVALID_SOCKET;helloSent=false;used=lease=0;held={};}
bool sendAll(const void* p,int n){
 auto data=static_cast<const char*>(p);
 while(n){
  auto sent=send(peer,data,n,0);
  if(sent>0){data+=sent;n-=sent;continue;}
  if((batch||lockstep) && sent==SOCKET_ERROR && WSAGetLastError()==WSAEWOULDBLOCK){
   fd_set w;FD_ZERO(&w);FD_SET(peer,&w);timeval t{5,0};
   if(select(0,nullptr,&w,nullptr,&t)>0)continue;
  }
  drop();return false;
 }return true;
}
bool isNetplayScene(){return S::sceneId==S::SCENE_BATTLESV || S::sceneId==S::SCENE_BATTLECL;}
bool netplayControl(){
 return allowNetplay && control && !lockstep && !batch && isNetplayScene() && S::subMode!=S::BATTLE_SUBMODE_REPLAY;
}
unsigned activeSide(){
 if(S::sceneId==S::SCENE_BATTLESV)return 0;
 if(S::sceneId==S::SCENE_BATTLECL)return 1;
 return side;
}
bool allowed(){
 if(netplayControl())return true;
 return control && S::sceneId==S::SCENE_BATTLE && S::subMode!=S::BATTLE_SUBMODE_REPLAY &&
  (S::mainMode==S::BATTLE_MODE_PRACTICE||S::mainMode==S::BATTLE_MODE_VSPLAYER||S::mainMode==S::BATTLE_MODE_VSCOM);
}
bool acceptPeer(){
 if(peer!=INVALID_SOCKET)return true;
 if(lockstep || batch){
  peer=accept(listener,nullptr,nullptr);if(peer==INVALID_SOCKET)return false;
  BOOL nd=TRUE;setsockopt(peer,IPPROTO_TCP,TCP_NODELAY,reinterpret_cast<char*>(&nd),sizeof nd);
  u_long on=1;ioctlsocket(peer,FIONBIO,&on);return true;
 }
 SOCKET chosen=INVALID_SOCKET;
 for(;;){
  SOCKET s=accept(listener,nullptr,nullptr);
  if(s==INVALID_SOCKET)break;
  BOOL nd=TRUE;setsockopt(s,IPPROTO_TCP,TCP_NODELAY,reinterpret_cast<char*>(&nd),sizeof nd);
  u_long on=1;ioctlsocket(s,FIONBIO,&on);
  char peek;
  int r=recv(s,&peek,1,MSG_PEEK);
  if(r==0 || (r<0 && WSAGetLastError()!=WSAEWOULDBLOCK)){closesocket(s);continue;}
  if(chosen!=INVALID_SOCKET)closesocket(chosen);
  chosen=s;
 }
 if(chosen==INVALID_SOCKET)return false;
 peer=chosen;return true;
}
void poll(){
 for(int tries=0;tries<2;++tries){
  if(!acceptPeer())return;
  if(!helloSent){
   struct {Header h;Hello b;} hi{{magic,version,1,sizeof(Hello),seq},{u8((allowed()?(lockstep?(selfplay?4:3):1):0)|(ext?0x80:0)),u8(activeSide()),128}};
   if(!sendAll(&hi,sizeof hi)){if(lockstep||batch)return;continue;}
   helloSent=true;
  }
  if(lockstep)return;
  int n=recv(peer,rx.data()+used,int(rx.size())-used,0);
  if(n==0||(n<0&&WSAGetLastError()!=WSAEWOULDBLOCK)){drop();continue;}
  if(n>0)used+=n;
  while(used>=sizeof(Header)){
   Header h;memcpy(&h,rx.data(),sizeof h);
   if(h.tag!=magic||h.ver!=version||h.kind!=3||h.length!=sizeof(Input)||!allowed()){drop();return;}
   int size=int(sizeof h+h.length);if(used<size)break;
   Input k;memcpy(&k,rx.data()+sizeof h,sizeof k);
   if(abs(k.x)>1||abs(k.y)>1||k.buttons>63){drop();return;}
   const bool net=isNetplayScene();
   if(seq-h.seq<=(net?8u:6u)){pending[activeSide()]=k;lease=net?4:2;}
   used-=size;memmove(rx.data(),rx.data()+size,used);
  }
  return;
 }
}
// Strict one-command barrier. A prefix/partial TCP read never releases the tick.
void barrier(){
 ULONGLONG deadline=GetTickCount64()+barrierMs;
 auto exact=[&](void* dest,int bytes){
  char* p=static_cast<char*>(dest);
  while(bytes){
   auto now=GetTickCount64();
   if(now>=deadline || !readable(peer,DWORD(deadline-now)))finish(74);
   int n=recv(peer,p,bytes,0);if(n<=0)finish(75);
   p+=n;bytes-=n;
  }
 };
 Header h{};exact(&h,sizeof h);
 if(h.tag!=magic || h.ver!=version || h.seq!=seq)finish(76);
 if(h.kind==4 && h.length==sizeof(Control)){
  Control c;exact(&c,sizeof c);finish(c.opcode==2?0:76);
 }
 if(h.kind!=(selfplay?5:3) || h.length!=(selfplay?sizeof(DualInput):sizeof(Input)))finish(76);
 exact(pending.data(),h.length);
 for(auto k:pending)if(abs(k.x)>1||abs(k.y)>1||k.buttons>63)finish(76);
 lease=1;
}
int sign(int n){return (n>0)-(n<0);}
int age(int old,int s){return s==0?0:sign(old)==s?old+s:s;}
void inject(S::KeyInput& k,unsigned i){
 auto& h=held[i];auto cmd=pending[i];
 h.horizontalAxis=age(h.horizontalAxis,cmd.x);h.verticalAxis=age(h.verticalAxis,cmd.y);
 int bit=0;for(auto field:{&S::KeyInput::a,&S::KeyInput::b,&S::KeyInput::c,&S::KeyInput::d,&S::KeyInput::changeCard,&S::KeyInput::spellcard}){
 h.*field=age(h.*field,(cmd.buttons>>bit++)&1);}
 h.pause=k.pause;h.select=k.select;k=h;
}
// 1.10a: the virtual call in the player key-copy routine precedes keyMap
// assignment. Always run the original (including pause/select and outKeys).
// A thread-local scope authorizes one chosen receiver inside the battle tick.
using PollFn=uintptr_t (__thiscall *)(S::KeymapManager*);
PollFn nativePoll=nullptr;
struct Scope {S::KeymapManager* manager=nullptr; unsigned i=0; S::KeyInput physical{}; bool changed=false;};
thread_local std::array<Scope,2>* activeScopes=nullptr;
uintptr_t __fastcall afterPoll(S::KeymapManager* manager,void*){
 Scope* scope=nullptr;
 if(activeScopes)for(auto& s:*activeScopes)if(s.manager==manager)scope=&s;
 if(scope && scope->manager==manager && scope->changed){manager->input=scope->physical;scope->changed=false;}
 auto result=nativePoll(manager);
 if(scope && scope->manager==manager && !manager->input.pause && !manager->input.select
    && !S::menuManager.size()){
  scope->physical=manager->input;scope->changed=true;
  inject(manager->input,scope->i);
 }
 return result;
}
bool installPoll(S::KeymapManager& manager){
 auto slot=static_cast<void**>(manager.vtable)+1;
 if(nativePoll)return *slot==reinterpret_cast<void*>(&afterPoll);
 DWORD old;
 if(!VirtualProtect(slot,sizeof(*slot),PAGE_READWRITE,&old))return false;
 nativePoll=reinterpret_cast<PollFn>(*slot);
 *slot=reinterpret_cast<void*>(&afterPoll);
 VirtualProtect(slot,sizeof(*slot),old,&old);
 return true;
}
template<class T> T rd(const BYTE* base,size_t offset){T v;memcpy(&v,base+offset,sizeof v);return v;}
// Compile-time offset proofs against SokuLib::CharacterManager / ObjectManager / v2::Player (1.10a layout).
static_assert(offsetof(S::ObjectManager,superarmorDamageTaken)==0x188);
static_assert(offsetof(S::CharacterManager,groundDashCount)==0x49A);
static_assert(offsetof(S::CharacterManager,nextTimeStop)==0x4A6);
static_assert(offsetof(S::CharacterManager,timeStop)==0x4A8);
static_assert(offsetof(S::CharacterManager,meleeInvulTimer)==0x51C);
static_assert(offsetof(S::CharacterManager,grabInvulTimer)==0x51E);
static_assert(offsetof(S::CharacterManager,projectileInvulTimer)==0x520);
static_assert(offsetof(S::CharacterManager,deckInfo)+offsetof(S::DeckInfo,deck)+offsetof(S::Dequeue<unsigned short>,size)==0x5C0);
static_assert(offsetof(S::CharacterManager,hand)+offsetof(S::HandContainer,handCardUsed)==0x60C);
static_assert(offsetof(S::CharacterManager,skillLevels)==0x6A4);
static_assert(offsetof(S::CharacterManager,skillMap)==0x6C4);
static_assert(offsetof(S::CharacterManager,keyMap)==0x754);
static_assert(sizeof(S::KeyInput)==0x28); // Player.hpp:139 assumed 0x20 -> 2x KeyInput causes +0x10 shift after +0x754
static_assert(offsetof(S::CharacterManager,chargedAttack)==0x7F4);
static_assert(offsetof(S::CharacterManager,damageLimited)==0x7F7);
static_assert(offsetof(S::CharacterManager,tenguFans)==0x834);
static_assert(offsetof(S::CharacterManager,magicPotionTimeLeft)==0x848);
static_assert(offsetof(S::CharacterManager,dragonStarTimeLeft)==0x84E);
// Cross-check SokuLib::v2::Player offsets (pre-0x754 exact; post-0x754 shifted by +0x10 due to KeyInput bug).
static_assert(offsetof(S::v2::Player,redHP)==0x498);
static_assert(offsetof(S::v2::Player,groundDashCount)==0x49A);
static_assert(offsetof(S::v2::Player,spellStopCounter)==0x4A6);
static_assert(offsetof(S::v2::Player,skillCancelCount)==0x4C8);
static_assert(offsetof(S::v2::Player,hasSpotlight)==0x4CD);
static_assert(offsetof(S::v2::Player,riverMistCounter)==0x4D4);
static_assert(offsetof(S::v2::Player,grazeTimer)==0x522);
static_assert(offsetof(S::v2::Player,confusionDebuffTimer)==0x524);
static_assert(offsetof(S::v2::Player,riverMistAdditionalSpeed)==0x74C);
static_assert(offsetof(S::v2::Player,flightTimer)-0x10==0x7D6);
static_assert(offsetof(S::v2::Player,flightSpeed)-0x10==0x7DC);
static_assert(offsetof(S::v2::Player,flightAngle)-0x10==0x7E0);
static_assert(offsetof(S::v2::Player,chargedAttack)-0x10==0x7F4);
static_assert(offsetof(S::v2::Player,skillCancelsUsed)-0x10==0x800);
static_assert(offsetof(S::v2::Player,magicPotionTimeLeft)-0x10==0x848);
static_assert(offsetof(S::v2::Player,stopwatchTimeLeft)-0x10==0x84C);
static_assert(offsetof(S::v2::Player,dragonStarTimeLeft)-0x10==0x84E);

struct Packet {Header h;Frame f;Obj objects[128];};
void capture(Packet& p,S::CharacterManager& c,int s){
 auto& a=c.objectBase;auto& k=c.keyMap;
 auto* raw=reinterpret_cast<const BYTE*>(&c);
 // V14 fix: SokuLib::v2::Player (Player.hpp:139) erroneously assumed sizeof(KeyInput)==0x20 (actual 0x28),
 // shifting all fields after +0x754 by +0x10 and reading flightTimer at +0x7E6 (high 16 bits of a float).
 // Read true flightTimer directly at +0x7D6 (i16) and grazeTimer directly at +0x522 (i16).
 auto& f=p.f.p[s]; f={a.position.x,a.position.y,a.speed.x,a.speed.y,i8(a.direction),c.characterIndex,u16(a.action),a.actionBlockId,a.animationCounter,a.animationSubFrame,a.hp,c.currentSpirit,c.untech,c.realLimit,c.airDashCount,rd<i16>(raw,0x7D6)};
 for(unsigned i=0;i<5;i++)f.cards[i]=i<c.hand.size?c.hand[i].id:65535;
 f.maxSpirit=c.maxSpirit;f.spiritRegenDelay=c.spiritRegenDelay;
 f.timeWithBrokenOrb=c.timeWithBrokenOrb;f.groundDashCount=c.groundDashCount;
 f.grazeFrame=a.frameData && a.frameData->frameFlags.graze;
 f.grazeTimer=rd<i16>(raw,0x522);
 f.hits=c.combo.nbHits;f.damage=c.combo.damages;
 f.keys={i8(sign(k.horizontalAxis)),i8(sign(k.verticalAxis)),u8((k.a>0)|((k.b>0)<<1)|((k.c>0)<<2)|((k.d>0)<<3)|((k.changeCard>0)<<4)|((k.spellcard>0)<<5))};
 auto& list=c.objects.list;auto* node=list.head?list.head->next:nullptr;
 for(unsigned i=0;i<list.size&&node&&node!=list.head&&p.f.count<128;i++,node=node->next){
  auto* o=node->val;if(!o||!reinterpret_cast<S::ProjectileManager*>(o)->isActive)continue;
  auto& box=o->hitBoxes[0];
  p.objects[p.f.count++]={o->position.x,o->position.y,o->speed.x,o->speed.y,
   o->hitBoxCount?float(abs(box.right-box.left)):0,o->hitBoxCount?float(abs(box.bottom-box.top)):0,u8(s),1,
   u8(o->frameData&&o->frameData->attackFlags.grazable),u8(reinterpret_cast<S::v2::GameObjectBase*>(o)->collisionType),reinterpret_cast<S::v2::GameObject*>(o)->grazeCounter};
 }
}
// ---- Extension packet (kind 6), SOKU_BRIDGE_EXT=1 only -------------------------------------------------------
// What the th123_ai tool (ver0.93) reads from the game and the frame above does not carry, as raw memory. Offsets
// are those of its SWRSAddr.ini for 1.10a, relative to a player / object (both GameObjectBase):
//   +0x144 frame count, [+0x150] frame data (+0x0A image, +0x4C frame flags, +0x50 attack flags), +0x196 hitstop,
//   +0x1CB / +0x1CC attack / hurt box counts, +0x1D0 hurt boxes, +0x220 attack boxes, +0x320 / +0x334 per-box
//   pointers the tool tests (attack: reads its 16 bytes instead of the box; hurt: adds the position),
//   +0x4A8 time stop, +0x4AD correction, +0x4B0 combo rate, +0x4B8 combo limit, +0x4D0 / +0x530 / +0x534 speed /
//   attack / defence power, +0x5E4 card gauge, +0x5E6 card count, +0x6C4 skill levels, the system-card and
//   character timers (+0x526 ... and everything from +0x890 to the end of that character's object),
//   key manager -> keymap manager +0x38 (frames each key has been held), object list +0x6F8 -> +0x5C / +0x60.
// Nothing here writes to the game, and none of it runs unless the variable is set.
struct ExtBoxes {u8 nAttack=0,nHurt=0,hurtRot=0,attackRot=0;ExtBox hurt[5]{},attack[5]{},rot[5]{};};
void extBoxes(const BYTE* o,ExtBoxes& b){
 b.nAttack=rd<u8>(o,0x1CB);b.nHurt=rd<u8>(o,0x1CC);
 for(unsigned i=0;i<std::min<unsigned>(b.nHurt,5);i++){
  memcpy(&b.hurt[i],o+0x1D0+16*i,16);
  if(rd<u32>(o,0x334+4*i))b.hurtRot|=u8(1<<i);
 }
 for(unsigned i=0;i<std::min<unsigned>(b.nAttack,5);i++){
  memcpy(&b.attack[i],o+0x220+16*i,16);
  if(auto* r=rd<const BYTE*>(o,0x320+4*i)){b.attackRot|=u8(1<<i);memcpy(&b.rot[i],r,16);}
 }
}
void extPlayer(ExtPlayer& e,S::CharacterManager& c,const S::KeyInput* injected){
 auto* o=reinterpret_cast<const BYTE*>(&c);
 e.frame=rd<u32>(o,0x144);
 if(auto* fd=rd<const BYTE*>(o,0x150)){e.image=rd<u32>(fd,0x0A);e.fflags=rd<u32>(fd,0x4C);e.aflags=rd<u32>(fd,0x50);}
 e.hitstop=rd<i16>(o,0x196);
 ExtBoxes b;extBoxes(o,b);
 e.nAttack=b.nAttack;e.nHurt=b.nHurt;e.hurtRot=b.hurtRot;e.attackRot=b.attackRot;
 memcpy(e.hurt,b.hurt,sizeof e.hurt);memcpy(e.attack,b.attack,sizeof e.attack);memcpy(e.attackRotBox,b.rot,sizeof e.attackRotBox);
 e.timeStop=rd<i16>(o,0x4A8);e.correction=rd<u8>(o,0x4AD);e.cardCount=rd<u8>(o,0x5E6);
 e.comboRate=rd<u32>(o,0x4B0);e.comboLimit=rd<u16>(o,0x4B8);e.cardGauge=rd<u16>(o,0x5E4);
 e.speedPower=rd<u32>(o,0x4D0);e.attackPower=rd<u32>(o,0x530);e.defensePower=rd<u32>(o,0x534);
 for(unsigned i=0;i<5;i++)e.cardCost[i]=i<c.hand.size?c.hand[i].cost:65535;
 memcpy(e.skills,o+0x6C4,sizeof e.skills);
 e.sorTimer=rd<i16>(o,0x526);e.healTimer=rd<i16>(o,0x528);e.grimoires=rd<u16>(o,0x560);e.fans=rd<u16>(o,0x834);
 e.dolls=rd<u32>(o,0x840);e.rod=rd<u32>(o,0x844);e.dragonStar=rd<u16>(o,0x84E);e.drops=rd<u16>(o,0x850);e.dropTimer=rd<u16>(o,0x852);
 // Keys as the keymap manager holds them while the game reads them. In lockstep the bridge puts its own input
 // there for the duration of the tick only, so that is what counts.
 static_assert(offsetof(S::KeymapManager,input)==0x38 && sizeof(S::KeyInput)>=sizeof e.keys); // 8 counters, then pause/select
 auto* km=c.keyManager?c.keyManager->keymapManager:nullptr;
 if(injected){e.keyValid=2;memcpy(e.keys,injected,sizeof e.keys);}
 else if(km){e.keyValid=1;memcpy(e.keys,&km->input,sizeof e.keys);}
 // The character classes differ in size (operator new in the player factory, 46DA7D..); never read past one.
 static const u16 size[20]={0x8BC,0x8AC,0x8A0,0x8C4,0x8A8,0x8EC,0x894,0x8AC,0x8D4,0x898,
                            0x8B8,0x898,0x898,0x8A8,0x930,0x8B0,0x894,0x894,0x8A8,0x8A8};
 unsigned n=c.characterIndex<20?size[c.characterIndex]-0x890u:0;
 static_assert(sizeof e.tail==0x930-0x890);
 e.tailLen=u8(n);memcpy(e.tail,o+0x890,n);
}
// V14 per-player extension fields (all offsets read directly from player base to bypass Player.hpp +0x10 bug).
void extPlayerV14(ExtPlayerV14& v,S::CharacterManager& c){
 auto* o=reinterpret_cast<const BYTE*>(&c);
 // Actor-fair fields (HUD / visual / public)
 const i32 deckSz=rd<i32>(o,0x5C0); // deckInfo.deck.size: scalar count 0..20 ONLY, NEVER undrawn card IDs
 v.deckRemaining=u8(deckSz<0?0:(deckSz>255?255:deckSz));
 const i32 usedSz=rd<i32>(o,0x60C); // hand.handCardUsed
 v.handCardUsed=u8(usedSz<0?0:(usedSz>255?255:usedSz));
 v.hasSpotlight=rd<u8>(o,0x4CD)!=0?1:0;
 v.confusionTimer=rd<i16>(o,0x524);
 v.magicPotionTimer=rd<u32>(o,0x848); // float magicPotionTimeLeft raw bits (frames, starts 360.0f)
 v.stopwatchTimer=rd<i16>(o,0x84C);
 memcpy(v.skillLevelsRaw,o+0x6A4,sizeof v.skillLevelsRaw);
 v.chargedAttack=rd<u8>(o,0x7F4)!=0?1:0; // guard-crush 6A/3A telegraph
 v.redHp=rd<i16>(o,0x498);               // HUD recoverable red HP
 v.flightSpeed=rd<u32>(o,0x7DC);         // float flightSpeed raw bits (px/frame)
 v.flightAngle=rd<u32>(o,0x7E0);         // float flightAngle raw bits (degrees -180..+180)
 // CTDE Critic-only fields (ZERO Actor access; training/SMDP-only)
 v.meleeInvulTimer=rd<i16>(o,0x51C);
 v.grabInvulTimer=rd<i16>(o,0x51E);
 v.projectileInvulTimer=rd<i16>(o,0x520);
 v.superarmorDamageTaken=rd<i32>(o,0x188);
 const i32 scCnt=rd<i32>(o,0x4C8);
 v.skillCancelCount=u8(scCnt<0?0:(scCnt>255?255:scCnt));
 for(unsigned i=0;i<5;i++)v.skillCancelsUsed[i]=rd<u8>(o,0x800+i)!=0?1:0;
 v.riverMistCounter=rd<i16>(o,0x4D4);
 v.riverMistSpeed=rd<u32>(o,0x74C);   // float riverMistAdditionalSpeed raw bits
 v.spellStopCounter=rd<i16>(o,0x4A6); // per-player spellStopCounter
}
void writeExtV14(BYTE* dst,S::BattleManager& bm){
 ExtPlayerV14 v14[2]{};
 extPlayerV14(v14[0],bm.leftCharacterManager);
 extPlayerV14(v14[1],bm.rightCharacterManager);
 memcpy(dst,v14,sizeof v14);
}
// Count all objects, including inactive ones. Preserve list order on the wire.
// Only rank if the actual budget would be exceeded.
unsigned extObjects(BYTE*& w,const BYTE* player,u16& total,unsigned cap=extObjCap){
 total=0;
 auto* mgr=rd<const BYTE*>(player,0x6F8);if(!mgr)return 0;
 auto* head=rd<const BYTE*>(mgr,0x5C);auto size=rd<u32>(mgr,0x60);if(!head)return 0;
 auto walk=[&](auto visit){
  auto* node=rd<const BYTE*>(head,0);
  for(unsigned i=0;i<size&&i<65535&&node&&node!=head;i++,node=rd<const BYTE*>(node,0))
   visit(rd<const BYTE*>(node,8));
 };
 auto rank=[](const BYTE* o){
  if(!o)return ext_budget::inactive;
  auto* fd=rd<const BYTE*>(o,0x150);
  return ext_budget::priority(rd<u32>(o,0x34C)!=0,rd<u8>(o,0x1CB),rd<u8>(o,0x1CC),rd<i16>(o,0x184),
                              u8(rd<u32>(o,0x190)),rd<i8>(o,0x194),fd?rd<u32>(fd,0x50):0);
 };
 auto emit=[&](const BYTE* o){
  ExtObjV3 e{};ExtBoxes b;
  if(o){
   e.id=u32(reinterpret_cast<uintptr_t>(o));
   e.x=rd<u32>(o,0xEC);e.y=rd<u32>(o,0xF0);e.vx=rd<u32>(o,0xF4);e.vy=rd<u32>(o,0xF8);e.dir=rd<i8>(o,0x104);
   e.action=rd<u16>(o,0x13C);e.sequence=rd<u16>(o,0x13E);e.pose=rd<u16>(o,0x140);e.frame=rd<u32>(o,0x144);
   if(auto* fd=rd<const BYTE*>(o,0x150)){e.image=rd<u32>(fd,0x0A);e.fflags=rd<u32>(fd,0x4C);e.aflags=rd<u32>(fd,0x50);}
   e.hp=rd<i16>(o,0x184);e.hitstop=rd<i16>(o,0x196);e.active=rd<u32>(o,0x34C)!=0;
   extBoxes(o,b);e.nAttack=b.nAttack;e.nHurt=b.nHurt;e.hurtRot=b.hurtRot;e.attackRot=b.attackRot;
   // v2: collision state (GameObjectBase) and the graze / projectile-hit counters (GameObject, every list entry is one)
   e.collisionType=u8(rd<u32>(o,0x190));e.collisionLimit=rd<i8>(o,0x194);
   e.prevCollisionType=u8(rd<u32>(o,0x1B8));e.prevCollisionLimit=rd<i8>(o,0x1BC);
   e.grazeCounter=rd<i16>(o,0x394);e.projectileHits=rd<i16>(o,0x396);
  }
  memcpy(w,&e,sizeof e);w+=sizeof e;
  unsigned nh=std::min<unsigned>(b.nHurt,5),na=std::min<unsigned>(b.nAttack,5);
  memcpy(w,b.hurt,nh*sizeof(ExtBox));w+=nh*sizeof(ExtBox);
  memcpy(w,b.attack,na*sizeof(ExtBox));w+=na*sizeof(ExtBox);
  for(unsigned k=0;k<na;k++)if(b.attackRot>>k&1){memcpy(w,&b.rot[k],sizeof(ExtBox));w+=sizeof(ExtBox);}
 };
 return ext_budget::write(size,cap,total,walk,rank,emit);
}
// Worst-case size of an extension body (without the packet header, including optional ExtPlayerV14[2]).
constexpr size_t extBodyMax=sizeof(ExtHead)+2*sizeof(ExtPlayer)+2*extObjCap*(sizeof(ExtObjV3)+15*sizeof(ExtBox))+2*sizeof(ExtPlayerV14);
// The extension body prefix (ExtHead, ExtPlayer[2], object records) of the game as it is now, into `out`;
// at most `objCap` objects per player. Returns its length. Allocates nothing (also runs inside giuroll's callbacks).
size_t buildExt(BYTE* out,S::BattleManager& bm,const S::KeyInput* const injected[2],unsigned objCap,u8 flags){
 ExtHead head{};ExtPlayer players[2]{};
 head.flags=u8(extObjV2|extObjV3|flags);                // object records in the 60-byte v3 layout
 head.time=*reinterpret_cast<const u32*>(0x008985D8);  // SWRS_ADDR_TIMECOUNT
 head.stage=*reinterpret_cast<const u8*>(0x008971CE);  // SWRS_ADDR_STAGENUMBER, what the tool calls stage_number
 head.stage2=*reinterpret_cast<const u8*>(0x00899D0C); // SWRS_ADDR_STAGENUMBER2 (the tool never reads it)
 head.bgm=*reinterpret_cast<const u8*>(0x00899D0D);    // SWRS_ADDR_BGMNUMBER
 S::CharacterManager* c[2]={&bm.leftCharacterManager,&bm.rightCharacterManager};
 BYTE* w=out+sizeof head+sizeof players;
 for(unsigned i=0;i<2;i++){
  extPlayer(players[i],*c[i],injected?injected[i]:nullptr);
  head.sent[i]=u16(extObjects(w,reinterpret_cast<const BYTE*>(c[i]),head.total[i],objCap));
  if(objCap==extObjCap && head.total[i]>extLegacyCap)head.flags|=extWideObjects;
 }
 memcpy(out,&head,sizeof head);memcpy(out+sizeof head,players,sizeof players);
 return size_t(w-out);
}
// `net`: the netplay block (+ `conf`, the confirmed-frame fields) appended after the objects; ExtPlayerV14[2] follows.
bool sendExt(S::BattleManager& bm,const S::KeyInput* const injected[2],const ExtNet* net=nullptr,
             const ExtConfirmed* conf=nullptr){
 static BYTE buf[sizeof(Header)+extBodyMax+sizeof(ExtNet)+sizeof(ExtConfirmed)];
 const u8 flags=u8((net?extNet:0)|(net&&conf?extConfirmed:0)|extV14);
 size_t n=buildExt(buf+sizeof(Header),bm,injected,extObjCap,flags);
 if(net){memcpy(buf+sizeof(Header)+n,net,sizeof *net);n+=sizeof *net;}
 if(net&&conf){memcpy(buf+sizeof(Header)+n,conf,sizeof *conf);n+=sizeof *conf;}
 writeExtV14(buf+sizeof(Header)+n,bm);n+=2*sizeof(ExtPlayerV14);
 Header h{magic,version,6,u32(n),seq};
 memcpy(buf,&h,sizeof h);
 return sendAll(buf,int(sizeof h+n));
}
// Child-only batch interface. Never armed by an ordinary game launch.
std::string replay;
int (S::Title::*titleOriginal)();
struct TitleHook:S::Title {
 int tick(){
  if(vsComSmoke && !S::menuManager.size()){
   if(lockstep){
    if(!acceptPeer())return (this->*titleOriginal)();
    char ready[4];int n=recv(peer,ready,4,MSG_PEEK);
    if(n==0 || (n<0 && WSAGetLastError()!=WSAEWOULDBLOCK))drop();
    if(n!=4)return (this->*titleOriginal)();
    if(memcmp(ready,"RL3!",4)||recv(peer,ready,4,0)!=4){drop();return (this->*titleOriginal)();}
   }
   // Native title's VS COM branch (4279B8): keyboard side, normal
   // character select, NOT replay loading or a fabricated battle object.
   auto& source=*reinterpret_cast<signed char*>(S::ADDR_INPUT_MANAGER_CLUSTER+0x74);
   auto previous=source;source=-1;
   S::setBattleMode(selfplay?S::BATTLE_MODE_VSPLAYER:S::BATTLE_MODE_VSCOM,S::BATTLE_SUBMODE_PLAYING2);
   // Select ctor 422512..422535 maps these character IDs through the unlocked roster.
   S::leftChar=S::Character(characters[0]);S::rightChar=S::Character(characters[1]);
   // 43F13B re-reads configuration on entering battle (after character select).
   // Change the private child's source setting; never write config123.dat.
   *reinterpret_cast<int*>(0x8998A4)=difficulty;
   if(selfplay){
    // 43E040 / 422321: Select takes non-owning physical keymap pointers.
    // Give P2 a distinct keyboard receiver even on machines with no joystick.
    auto maps=reinterpret_cast<S::KeymapManager**>(0x898680);
    if(!maps[0])finish(77);
    secondSelectKeyboard=*maps[0];secondSelectKeyboard.input={};
    maps[1]=&secondSelectKeyboard;
    reinterpret_cast<signed char*>(0x898678)[1]=-1; // 43E070: keyboard binding index
   }
   source=previous;
   return S::SCENE_SELECT;
  }
  if(!replay.empty() && !S::menuManager.size()){
   // A pending TCP connection can be a timed-out connect attempt. Consume
   // an explicit client-ready marker before letting the native replay start.
   if(!acceptPeer())return (this->*titleOriginal)();
   char ready[4];int got=recv(peer,ready,sizeof ready,MSG_PEEK);
   if(got==0||(got<0&&WSAGetLastError()!=WSAEWOULDBLOCK))drop();
   if(got!=sizeof ready)return (this->*titleOriginal)();
   if(memcmp(ready,"REP2",4)||recv(peer,ready,4,0)!=4){drop();return (this->*titleOriginal)();}
   auto path=std::move(replay);replay.clear();
   bool ok=S::inputMgr.readReplay(path.c_str());
   fprintf(stderr,"soku_bridge: title readReplay(%s)=%d\n",path.c_str(),int(ok));fflush(stderr);
   if(ok){
    // 1.10a: 442B19 initializes the keyboard keymap, 442CC5 sizes
    // the separate joystick keymap array to the enumerated device count.
    // Without a physical confirmation the last input source may still be
    // zero, even when there is no pad 0. Select the native keyboard path.
    auto& source=*reinterpret_cast<signed char*>(S::ADDR_INPUT_MANAGER_CLUSTER+0x74);
    auto previous=source;
    source=-1;
    // Exactly the successful native replay menu handoff (44B408).
    // Title selects the recorded mode at 427786, not always VSPLAYER.
    S::menuMode=6;
    int scene=(this->*titleOriginal)();
    source=previous;
    return scene;
   }
  }
  return (this->*titleOriginal)();
 }
};
int (S::Select::*selectOriginal)();
struct SelectHook:S::Select{
 int tick(){
  if(!vsComSmoke || S::mainMode!=(selfplay?S::BATTLE_MODE_VSPLAYER:S::BATTLE_MODE_VSCOM) || (!leftKeys&&!rightKeys))return (this->*selectOriginal)();
  // In VS COM the left player's confirm also selects the CPU and stage.
  static unsigned tick=0;
  auto* keymap=leftKeys?leftKeys:rightKeys; // native confirm moves keyboard to CPU select
  auto old=keymap->input;keymap->input={};keymap->input.a=(++tick%12==0);
  auto* second=selfplay && rightKeys!=keymap?rightKeys:nullptr;
  S::KeyInput old2{};
  if(second){old2=second->input;second->input=keymap->input;}
  auto scene=(this->*selectOriginal)();keymap->input=old;if(second)second->input=old2;
  return scene;
 }
};
void fillPacket(Packet& p,S::BattleManager& bm){
 p.f.weather=u16(S::activeWeather);p.f.displayedWeather=u16(S::displayedWeather);p.f.weatherCounter=S::weatherCounter;
 p.f.sceneId=u16(S::sceneId);p.f.subMode=u16(S::subMode);p.f.matchState=bm.matchState;
 // Native ctor 4818F3 / round advance 481A3A. The SDK's embedded
 // ScenarioData layout is not ABI-stable under modern MSVC.
 p.f.round=reinterpret_cast<const BYTE*>(&bm)[0x904];
 p.f.p1Wins=bm.leftCharacterManager.score;p.f.p2Wins=bm.rightCharacterManager.score;
 capture(p,bm.leftCharacterManager,0);capture(p,bm.rightCharacterManager,1);
}
// ---- Netplay delay / rollback telemetry ------------------------------------------------------------------------
// giuroll (rollback netcode, Hagb fork 0.6.18) callbacks; zero heap allocations inside callbacks.
namespace netstat {
struct Callbacks {
 u32 (__cdecl* save)();
 void (__cdecl* loadPre)(size_t,u32);
 void (__cdecl* loadPost)(u32);
 void (__cdecl* freeState)(u32,bool);
};
constexpr unsigned slots=48;
constexpr unsigned frameMax=sizeof(Frame)+128*sizeof(Obj);
constexpr unsigned slotBytes=48*1024;
constexpr unsigned staleSaves=96;
struct Slot {u32 id,frame;bool used,held,confirmed;u8 flags;u16 frameLen;u32 extLen;BYTE data[slotBytes];};
Slot ring[slots]{};
u32 nextId=1;
unsigned rbCount=0,rbDepth=0;
u8 giuroll=0;
bool haveSent=false;u32 lastSent=0;
u32 prevNewest=0;
unsigned hDelay[16]{},hSpec[32]{},hDepth[32]{},hRb[8]{},hStall[64]{},hGap[32]{},discarded=0,confirmed=0,rollbacks=0;
unsigned cmpFrames=0,cmpState=0,cmpFull=0,truncated=0,overflow=0,dropped=0;
bool counting(){return S::sceneId==S::SCENE_BATTLESV || S::sceneId==S::SCENE_BATTLECL;}
bool stale(const Slot& s){return s.held && u32(nextId-s.id)>staleSaves;}
Slot* freeSlot(){
 Slot* best=nullptr;
 for(auto& s:ring)if(!s.used)return &s;
 for(auto& s:ring)if(s.held && stale(s) && (!best || s.id<best->id))best=&s;
 if(!best)for(auto& s:ring)if(!s.held && (!best || s.frame<best->frame))best=&s;
 if(best){++overflow;if(!best->held)++dropped;}
 return best;
}
void snapshot(Slot& s){
 auto* bm=*reinterpret_cast<S::BattleManager**>(S::ADDR_BATTLE_MANAGER);
 s.frameLen=0;s.extLen=0;s.flags=0;
 if(!bm)return;
 static Packet p;p={};fillPacket(p,*bm);
 const unsigned fl=sizeof(Frame)+sizeof(Obj)*p.f.count;
 memcpy(s.data,&p.f,fl);s.frameLen=u16(fl);
 static BYTE ext[extBodyMax];
 size_t n=buildExt(ext,*bm,nullptr,extObjCap,extV14);
 writeExtV14(ext+n,*bm);n+=2*sizeof(ExtPlayerV14);
 // A wider live snapshot must not jump directly from 512 to 64 when
 // the previous 256-object budget would still fit in the 48 KiB slot.
 for(unsigned cap:{384u,extLegacyCap,128u,64u,16u,0u}){
  if(fl+n<=slotBytes)break;
  ExtHead prior{};memcpy(&prior,ext,sizeof prior);
  if(prior.sent[0]<=cap && prior.sent[1]<=cap)continue;
  n=buildExt(ext,*bm,nullptr,cap,u8(extTruncated|extV14));
  writeExtV14(ext+n,*bm);n+=2*sizeof(ExtPlayerV14);
  s.flags=1;
 }
 if(fl+n>slotBytes){s.frameLen=0;n=0;s.flags=1;}
 if(s.flags)++truncated;
 memcpy(s.data+fl,ext,n);s.extLen=u32(n);
}
u32 __cdecl save(){
 if(!counting())return 0;
 Slot* s=freeSlot();if(!s)return 0;
 u32 id=nextId++;if(!nextId)nextId=1;
 s->id=id;s->frame=*reinterpret_cast<const u32*>(0x008985D8);s->used=s->held=true;s->confirmed=false;
 snapshot(*s);
 return id;
}
void __cdecl loadPre(size_t frame,u32 id){
 if(!id || !counting())return;
 const size_t now=*reinterpret_cast<const u32*>(0x008985D8);
 const unsigned d=unsigned(now>frame?std::min<size_t>(now-frame,255):0);
 ++rbCount;rbDepth=std::max(rbDepth,d);++rollbacks;++hDepth[std::min(d,31u)];
}
void __cdecl loadPost(u32){}
void __cdecl freeState(u32 id,bool wasDiscarded){
 if(!id)return;
 for(auto& s:ring)if(s.used && s.held && s.id==id){
  s.held=false;++(wasDiscarded?discarded:confirmed);
  if(wasDiscarded || (haveSent && s.frame<=lastSent))s.used=false;else s.confirmed=true;
  return;
 }
}
unsigned liveStates(){unsigned n=0;for(auto& s:ring)n+=s.used && s.held && !stale(s);return n;}
bool oldestHeld(u32& c){
 bool any=false;
 for(auto& s:ring)if(s.used && s.held && !stale(s) && (!any || s.frame<c)){c=s.frame;any=true;}
 return any;
}
void resetMatch(){
 for(auto& s:ring)s.used=s.held=s.confirmed=false;
 rbCount=rbDepth=0;haveSent=false;lastSent=0;prevNewest=0;
 memset(hDelay,0,sizeof hDelay);memset(hSpec,0,sizeof hSpec);memset(hDepth,0,sizeof hDepth);
 memset(hRb,0,sizeof hRb);memset(hStall,0,sizeof hStall);memset(hGap,0,sizeof hGap);
 discarded=confirmed=rollbacks=0;cmpFrames=cmpState=cmpFull=truncated=overflow=dropped=0;
}
constexpr unsigned pubRing=64;
struct Pub {u32 frame;bool used;u16 len;BYTE data[frameMax];};
Pub pub[pubRing]{};
void published(u32 frame,const BYTE* body,unsigned len){
 auto& e=pub[frame%pubRing];e.frame=frame;e.used=true;e.len=u16(len);memcpy(e.data,body,len);
}
bool sameState(const BYTE* a,const BYTE* b,unsigned len){
 static BYTE x[frameMax],y[frameMax];
 memcpy(x,a,len);memcpy(y,b,len);
 for(unsigned i=0;i<2;i++){
  memset(x+offsetof(Frame,p)+i*sizeof(Player)+offsetof(Player,keys),0,sizeof(Input));
  memset(y+offsetof(Frame,p)+i*sizeof(Player)+offsetof(Player,keys),0,sizeof(Input));
 }
 return !memcmp(x,y,len);
}
void compare(const Slot& s){
 auto& e=pub[s.frame%pubRing];
 if(!e.used || e.frame!=s.frame || !s.frameLen)return;
 ++cmpFrames;
 if(e.len!=s.frameLen){++cmpState;++cmpFull;return;}
 cmpFull+=memcmp(e.data,s.data,e.len)!=0;
 cmpState+=!sameState(e.data,s.data,e.len);
}
constexpr unsigned maxSend=16;
unsigned collect(u32 newest,ExtConfirmed& out,const Slot* (&send)[maxSend]){
 out={};
 u32 c;if(!oldestHeld(c))return 0;
 out.confirmedFrame=c;
 if(newest>=c)++hGap[std::min<u32>(newest-c,31)];
 const Slot* cand[slots];unsigned n=0;
 for(auto& s:ring)if(s.used && !stale(s) && s.frame<=c && (s.confirmed || (s.held && s.frame==c)) &&
                    (!haveSent || s.frame>lastSent))cand[n++]=&s;
 std::sort(cand,cand+n,[](const Slot* a,const Slot* b){return a->frame<b->frame;});
 unsigned first=n>maxSend?n-maxSend:0;
 for(unsigned i=0;i<first;i++)++dropped;
 unsigned k=0;
 for(unsigned i=first;i<n;i++){send[k++]=cand[i];compare(*cand[i]);}
 if(n){haveSent=true;lastSent=cand[n-1]->frame;}
 out.confirmedCount=u8(k);
 return k;
}
void release(){
 for(auto& s:ring)if(s.used && !s.held && (s.confirmed && haveSent && s.frame<=lastSent))s.used=false;
 for(auto& s:ring)if(s.used && stale(s)){s.used=false;}
}
void registerOnce(){
 static bool tried=false;if(tried)return;tried=true;
 HMODULE m=GetModuleHandleA("giuroll.dll");if(!m)return;
 giuroll|=1;
 auto add=reinterpret_cast<void (__cdecl*)(const Callbacks*)>(GetProcAddress(m,"addRollbackCb"));
 if(!add)return;
 if(auto cmp=reinterpret_cast<int (__cdecl*)(unsigned long long)>(GetProcAddress(m,"compareVersion"))){
  if(cmp(6ull<<32)<0 || cmp(7ull<<32)>=0)return;
 }
 static const Callbacks cbs{&save,&loadPre,&loadPost,&freeState};
 add(&cbs);giuroll|=2;
}
const BYTE* netObject(){return *reinterpret_cast<const BYTE* const*>(0x008986A0);}
void fill(ExtNet& n,const BYTE* obj,unsigned stalls){
 const u8 delay=rd<u8>(obj,0x80);
 const unsigned spec=std::min(liveStates(),256u);
 n.localDelay=delay;n.specFrames=u8(spec?spec-1:0);n.rollbackDepth=u8(std::min(rbDepth,255u));
 n.rollbacks=u8(std::min(rbCount,255u));n.stallTicks=u16(std::min(stalls,65535u));n.giuroll=giuroll;
 n.isHost=rd<u32>(obj,0)==0x858CAC;
 ++hDelay[std::min<unsigned>(delay,15)];++hSpec[std::min<unsigned>(n.specFrames,31)];++hRb[std::min(rbCount,7u)];
 if(stalls)++hStall[std::min(stalls,63u)];
 rbCount=rbDepth=0;
}
void writeHist(FILE* f,const char* name,const unsigned* h,unsigned n){
 fprintf(f," %s={",name);bool first=true;
 for(unsigned i=0;i<n;i++)if(h[i]){fprintf(f,"%s%u:%u",first?"":",",i,h[i]);first=false;}
 fprintf(f,"}");
}
}
// Rollback-safe local input override for SCENE_BATTLESV (P1) & SCENE_BATTLECL (P2).
struct NetKeyGuard {
 BYTE* diKeys=nullptr;
 int savedCount=0;
 std::array<std::pair<int,BYTE>,10> savedKeys{};
 BYTE* joyState=nullptr;
 LONG savedLX=0,savedLY=0;
 int savedJoyCount=0;
 std::array<std::pair<int,BYTE>,6> savedJoyBtns{};

 void apply(const S::KeyBindings& b,const Input& cmd){
  static_assert(sizeof(S::KeyBindings)==0x34);
  const unsigned char dev=static_cast<unsigned char>(b.index & 0xFF);
  if(dev==0xFF){
   auto* keys=reinterpret_cast<BYTE*>(0x008A01B8);
   auto isHeld=[&](int sc){int k=sc&0xFF;return k>0 && (keys[k]&0x80)!=0;};
   if(isHeld(b.pause)||isHeld(b.select))return;
   const int codes[10]={b.left,b.right,b.up,b.down,b.a,b.b,b.c,b.d,b.changeCard,b.spellcard};
   const BYTE want[10]={
    BYTE(cmd.x<0?0x80:0), BYTE(cmd.x>0?0x80:0),
    BYTE(cmd.y<0?0x80:0), BYTE(cmd.y>0?0x80:0),
    BYTE((cmd.buttons&1)?0x80:0), BYTE((cmd.buttons&2)?0x80:0),
    BYTE((cmd.buttons&4)?0x80:0), BYTE((cmd.buttons&8)?0x80:0),
    BYTE((cmd.buttons&16)?0x80:0), BYTE((cmd.buttons&32)?0x80:0),
   };
   diKeys=keys;
   for(int i=0;i<10;++i){
    int sc=codes[i]&0xFF;
    if(sc>0)savedKeys[savedCount++]={sc,keys[sc]};
   }
   for(int i=0;i<10;++i){
    int sc=codes[i]&0xFF;
    if(sc>0)keys[sc]=want[i];
   }
  }else{
   using GetPadFn=BYTE* (__thiscall *)(void*,int);
   auto getPad=reinterpret_cast<GetPadFn>(0x0040DC60);
   BYTE* st=getPad(reinterpret_cast<void*>(0x008A0198),int(dev));
   if(!st)return;
   auto btnHeld=[&](int idx){return idx>=0 && idx<32 && st[0x30+idx]!=0;};
   if(btnHeld(b.pause)||btnHeld(b.select))return;
   joyState=st;
   savedLX=*reinterpret_cast<LONG*>(st+0);
   savedLY=*reinterpret_cast<LONG*>(st+4);
   const int btns[6]={b.a,b.b,b.c,b.d,b.changeCard,b.spellcard};
   for(int i=0;i<6;++i){
    if(btns[i]>=0 && btns[i]<32)savedJoyBtns[savedJoyCount++]={btns[i],st[0x30+btns[i]]};
   }
   *reinterpret_cast<LONG*>(st+0)=cmd.x<0?-1000:(cmd.x>0?1000:0);
   *reinterpret_cast<LONG*>(st+4)=cmd.y<0?-1000:(cmd.y>0?1000:0);
   for(int i=0;i<6;++i){
    if(btns[i]>=0 && btns[i]<32)st[0x30+btns[i]]=BYTE((cmd.buttons&(1<<i))?0x80:0);
   }
  }
 }
 void restore(){
  if(diKeys){
   for(int i=savedCount-1;i>=0;--i)diKeys[savedKeys[i].first]=savedKeys[i].second;
   diKeys=nullptr;savedCount=0;
  }
  if(joyState){
   *reinterpret_cast<LONG*>(joyState+0)=savedLX;
   *reinterpret_cast<LONG*>(joyState+4)=savedLY;
   for(int i=savedJoyCount-1;i>=0;--i)joyState[0x30+savedJoyBtns[i].first]=savedJoyBtns[i].second;
   joyState=nullptr;savedJoyCount=0;
  }
 }
 ~NetKeyGuard(){restore();}
};

bool stallLatch=false;Input latched{};
template<typename Fn>
int runNetScene(unsigned rSide,Fn callOrig){
 poll();
 netstat::registerOnce();
 auto* bm=*reinterpret_cast<S::BattleManager**>(S::ADDR_BATTLE_MANAGER);
 const bool menuOpen=reinterpret_cast<bool (__cdecl *)()>(0x0043E740)();
 NetKeyGuard guard;
 bool applied=false;
 const Input cmd=stallLatch?latched:pending[rSide];
 if(lease>0 && netplayControl() && !menuOpen && bm &&
    bm->matchState<=4 && bm->leftCharacterManager.score<2 && bm->rightCharacterManager.score<2){
  const auto& bindings=*reinterpret_cast<const S::KeyBindings*>(0x0089893C);
  guard.apply(bindings,cmd);
  applied=true;
 }else if(lease>0 && (!bm || bm->matchState>=5 || bm->leftCharacterManager.score>=2 || bm->rightCharacterManager.score>=2 || menuOpen)){
  lease=0;
 }
 int ret=callOrig();
 guard.restore();
 bm=*reinterpret_cast<S::BattleManager**>(S::ADDR_BATTLE_MANAGER);
 static unsigned netFrames=0,netStalls=0,stallTicks=0,latchedStalls=0;static ULONGLONG netStart=0;
 if(ret!=S::SCENE_BATTLESV && ret!=S::SCENE_BATTLECL){
  if(netFrames+netStalls>600){
   if(FILE* diag=fopen("rl_netplay.log","a")){
    SYSTEMTIME t;GetLocalTime(&t);
    const double sec=double(GetTickCount64()-netStart)/1000.0;
    fprintf(diag,"%04u-%02u-%02u %02u:%02u:%02u side=P%u frames=%u stall_ticks=%u seconds=%.1f ticks_per_s=%.1f\n",
      t.wYear,t.wMonth,t.wDay,t.wHour,t.wMinute,t.wSecond,rSide+1,netFrames,netStalls,sec,
      sec>0?double(netFrames+netStalls)/sec:0.0);
    fprintf(diag,"%04u-%02u-%02u %02u:%02u:%02u net_hist side=P%u giuroll=%u rollbacks=%u confirmed=%u discarded=%u latched_stalls=%u",
      t.wYear,t.wMonth,t.wDay,t.wHour,t.wMinute,t.wSecond,rSide+1,netstat::giuroll,netstat::rollbacks,
      netstat::confirmed,netstat::discarded,latchedStalls);
    netstat::writeHist(diag,"delay",netstat::hDelay,16);netstat::writeHist(diag,"spec",netstat::hSpec,32);
    netstat::writeHist(diag,"rb_depth",netstat::hDepth,32);netstat::writeHist(diag,"rb_per_frame",netstat::hRb,8);
    netstat::writeHist(diag,"stall_run",netstat::hStall,64);
    netstat::writeHist(diag,"confirm_gap",netstat::hGap,32);
    fprintf(diag," confirmed_compared=%u state_mismatch=%u full_mismatch=%u truncated=%u ring_overflow=%u dropped=%u",
      netstat::cmpFrames,netstat::cmpState,netstat::cmpFull,netstat::truncated,netstat::overflow,netstat::dropped);
    fprintf(diag,"\n");
    fclose(diag);
   }
  }
  netFrames=netStalls=0;stallTicks=latchedStalls=0;stallLatch=false;netstat::resetMatch();
  seq+=2;lease=0;pending={};
  return ret;
 }
 if(!(netFrames+netStalls))netStart=GetTickCount64();
 if(bm && bm->matchState==4){
  ++netStalls;++stallTicks;
  if(applied && !stallLatch){stallLatch=true;latched=cmd;++latchedStalls;}
  return ret;
 }
 stallLatch=false;
 ++netFrames;
 if(applied)--lease;
 ++seq;
 const BYTE* obj=netstat::netObject();
 ExtNet net{};
 if(obj)netstat::fill(net,obj,stallTicks);
 ExtConfirmed conf{};
 const netstat::Slot* confirmedSlots[netstat::maxSend];unsigned nConfirmed=0;
 const bool withConfirmed=obj && (netstat::giuroll&2);
 const u32 newest=*reinterpret_cast<const u32*>(0x008985D8);
 if(withConfirmed){
  if(newest<netstat::prevNewest)netstat::resetMatch();
  netstat::prevNewest=newest;
  nConfirmed=netstat::collect(newest,conf,confirmedSlots);
 }
 if(bm){
  static Packet p;p={};fillPacket(p,*bm);
  const unsigned len=sizeof(Frame)+sizeof(Obj)*p.f.count;
  if(withConfirmed)netstat::published(newest,reinterpret_cast<const BYTE*>(&p.f),len);
  if(peer!=INVALID_SOCKET){
   p.h={magic,version,2,u32(len),seq};
   if(sendAll(&p,sizeof(Header)+p.h.length)&&ext&&sendExt(*bm,nullptr,obj?&net:nullptr,withConfirmed?&conf:nullptr)){
    static BYTE cbuf[sizeof(Header)+8+netstat::slotBytes];
    for(unsigned i=0;i<nConfirmed;i++){
     const auto& s=*confirmedSlots[i];
     const u32 body=8+s.frameLen+s.extLen;
     Header h{magic,version,7,body,seq};
     memcpy(cbuf,&h,sizeof h);memcpy(cbuf+sizeof h,&s.frame,4);
     const u32 fl=s.frameLen;memcpy(cbuf+sizeof h+4,&fl,4);
     memcpy(cbuf+sizeof h+8,s.data,s.frameLen+s.extLen);
     if(!sendAll(cbuf,int(sizeof h+body)))break;
    }
   }
  }
 }
 if(withConfirmed)netstat::release();
 stallTicks=0;
 return ret;
}

struct BattleServerHook:S::BattleServer{
 int tick(){return runNetScene(0,[this]{return (this->*svOriginal)();});}
};
struct BattleClientHook:S::BattleClient{
 int tick(){return runNetScene(1,[this]{return (this->*clOriginal)();});}
};

struct Hook:S::BattleManager{
 int tick(){
  if(netplayControl())return (this->*original)();
  if(fast||lockstep)battleThread=GetCurrentThreadId();
  if(lockstep && !seq){
   int actual=*reinterpret_cast<volatile int*>(0x8971D4); // 481879 -> 46D7F6
   fprintf(stderr,"local battle mode=%d characters=%d:%d native difficulty=%d\n",
     int(S::mainMode),leftCharacterManager.characterIndex,rightCharacterManager.characterIndex,actual);
   fflush(stderr);
   if(FILE* diag=fopen("rl_last_match.log","w")){
    fprintf(diag,"scene=%d sub=%d mode=%d chars=%u:%u params=%d actual=%d\n",
      int(S::sceneId),int(S::subMode),int(S::mainMode),leftCharacterManager.characterIndex,
      rightCharacterManager.characterIndex,*reinterpret_cast<const int*>(&S::gameParams),actual);fclose(diag);
   }
   if(!allowed() || S::mainMode!=(selfplay?S::BATTLE_MODE_VSPLAYER:S::BATTLE_MODE_VSCOM) ||
      actual!=difficulty || leftCharacterManager.characterIndex!=characters[0] ||
      rightCharacterManager.characterIndex!=characters[1])finish(77);
  }
  if(!lockstep || !seq)poll();
  if(lockstep && peer==INVALID_SOCKET)finish(75);
  std::array<Scope,2> scopes{};
  auto map=[](S::CharacterManager& c){return c.keyManager?c.keyManager->keymapManager:nullptr;};
  S::KeymapManager* km[]={map(leftCharacterManager),map(rightCharacterManager)};
  const bool keyBuffer=!lockstep && !batch;
  NetKeyGuard guard;
  for(unsigned i=0;i<2;i++){
   if(!selfplay && i!=side)continue;
   const bool ok=lease>0 && allowed() && km[i] && km[i]!=km[1-i] && !km[i]->readInKeys &&
      !S::menuManager.size() && !km[i]->input.pause;
   if(ok && keyBuffer){
    guard.apply(km[i]->bindings,pending[i]);
   }else if(ok && installPoll(*km[i])){
    scopes[i]={km[i],i};
   }else{
    held[i]={};
    if(lockstep && lease && (!km[i]||km[i]==km[1-i]||km[i]->readInKeys))finish(78);
   }
  }
  if(lease)--lease;
  activeScopes=&scopes;
  int r=(this->*original)();
  guard.restore();
  activeScopes=nullptr;
  for(auto& scope:scopes)if(scope.changed)scope.manager->input=scope.physical;
  ++seq;
  if(peer!=INVALID_SOCKET){
   Packet p{};fillPacket(p,*this);
   static unsigned sampled[2]{},matches[2]{},joint=0;
   if(lockstep){
    bool differ=selfplay && memcmp(&pending[0],&pending[1],sizeof(Input));
    for(unsigned i=0;i<2;i++)if(scopes[i].changed){
     sampled[i]++;matches[i]+=!memcmp(&p.f.p[i].keys,&pending[i],sizeof(Input));
    }
    joint+=differ && scopes[0].changed && scopes[1].changed &&
      !memcmp(&p.f.p[0].keys,&pending[0],sizeof(Input)) && !memcmp(&p.f.p[1].keys,&pending[1],sizeof(Input));
   }
   p.h={magic,version,2,u32(sizeof(Frame)+sizeof(Obj)*p.f.count),seq};
   bool sent=sendAll(&p,sizeof(Header)+p.h.length);
   if(sent&&ext){
    const S::KeyInput* injected[2]={scopes[0].changed?&held[0]:nullptr,scopes[1].changed?&held[1]:nullptr};
    sent=sendExt(*this,injected);
   }
   if(lockstep && !sent)finish(75);
   if(sent && (batch||lockstep) && !closing &&
      (p.f.p1Wins>=2 || p.f.p2Wins>=2)){
    if(lockstep)if(FILE* diag=fopen("rl_last_match.log","a")){
     fprintf(diag,"native_poll_exact=%u/%u,%u/%u joint_distinct_exact=%u\n",
       matches[0],sampled[0],matches[1],sampled[1],joint);fclose(diag);
    }
    closing=true;if(batch)shutdown(peer,SD_SEND);
    fd_set rd;FD_ZERO(&rd);FD_SET(peer,&rd);timeval timeout{5,0};char ignored;
    bool drained=select(0,&rd,nullptr,nullptr,&timeout)>0 && recv(peer,&ignored,1,0)==0;
    drop();closesocket(listener);WSACleanup();ExitProcess(drained?0:73);
   }
   if(lockstep)barrier();
  }return r;
 }
};
// Only th123.exe's own imports are changed, after the local mod loader
// calls Initialize. No DLL is installed in Windows or in another process.
void** importSlot(const char* dll,const char* name){
 auto base=reinterpret_cast<BYTE*>(GetModuleHandleW(nullptr));
 auto nt=reinterpret_cast<IMAGE_NT_HEADERS*>(base+reinterpret_cast<IMAGE_DOS_HEADER*>(base)->e_lfanew);
 auto desc=reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base+nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT].VirtualAddress);
 for(;desc->Name;++desc){
  if(_stricmp(reinterpret_cast<char*>(base+desc->Name),dll)||!desc->OriginalFirstThunk)continue;
  auto look=reinterpret_cast<IMAGE_THUNK_DATA*>(base+desc->OriginalFirstThunk);
  auto addr=reinterpret_cast<void**>(base+desc->FirstThunk);
  for(;look->u1.AddressOfData;++look,++addr)
   if(!IMAGE_SNAP_BY_ORDINAL(look->u1.Ordinal)&&
      !strcmp(reinterpret_cast<IMAGE_IMPORT_BY_NAME*>(base+look->u1.AddressOfData)->Name,name))return addr;
 }return nullptr;
}
BOOL WINAPI hide(HWND h,int){return ShowWindow(h,SW_HIDE);}
int WINAPI batchError(HWND,LPCSTR msg,LPCSTR title,UINT){
 fprintf(stderr,"soku_bridge: fatal game dialog: %s: %s\n",title?title:"",msg?msg:"");
 fflush(stderr);ExitProcess(72);
}
DWORD WINAPI frameWait(HANDLE h,DWORD ms){
 if(ms==INFINITE && _ReturnAddress()==reinterpret_cast<void*>(0x41968D) &&
    GetCurrentThreadId()==battleThread && S::sceneId==S::SCENE_BATTLE &&
    (S::subMode==S::BATTLE_SUBMODE_REPLAY || (lockstep && allowed())))return WAIT_OBJECT_0;
 return WaitForSingleObject(h,ms);
}
HRESULT WINAPI noSound(REFCLSID cls,LPUNKNOWN outer,DWORD ctx,REFIID iid,LPVOID* out){
 static const GUID ds8={0x3901cc3f,0x84b5,0x4fa4,{0xba,0x35,0xaa,0x81,0x72,0xb8,0xa0,0x9b}};
 if(!IsEqualGUID(cls,ds8))return CoCreateInstance(cls,outer,ctx,iid,out);
 if(!out)return E_POINTER;
 if(outer){*out=nullptr;return CLASS_E_NOAGGREGATION;}
 return nullSound(iid,out);
}
bool nullRenderer(const std::filesystem::path& ini){
 auto root=ini.parent_path().parent_path().parent_path();
 if(!std::filesystem::is_regular_file(root/L".soku-headless"))return false;
 auto mod=LoadLibraryW((root/L"soku_null.dll").c_str());
 auto create=mod?GetProcAddress(mod,"SokuNullCreate9"):nullptr;
 if(!create || *reinterpret_cast<void**>(0x8A0E30))return false;
 struct Patch {const char* dll;const char* name;void* impl;};
 Patch patches[]={{"d3dx9_33.dll","D3DXCreateEffect",(void*)GetProcAddress(mod,"SokuNullEffect")},
                  {"d3d9.dll","Direct3DCreate9",(void*)create},{"user32.dll","ShowWindow",(void*)hide},
                  {"user32.dll","MessageBoxA",(void*)batchError},{"kernel32.dll","WaitForSingleObject",(void*)frameWait},
                  {"ole32.dll","CoCreateInstance",(void*)noSound}};
 wchar_t keep[8];bool sound=GetEnvironmentVariableW(L"SOKU_BRIDGE_SOUND",keep,8)==1&&keep[0]==L'1';
 for(unsigned i=0;i<6;++i){
  if((i==4&&!(fast||lockstep))||(i==5&&sound))continue;
  auto &p=patches[i];auto slot=importSlot(p.dll,p.name);DWORD old;
  if(!p.impl||!slot||!VirtualProtect(slot,sizeof(*slot),PAGE_READWRITE,&old))return false;
  *slot=p.impl;VirtualProtect(slot,sizeof(*slot),old,&old);
 }
 return true;
}
}
extern "C" __declspec(dllexport) bool CheckVersion(const BYTE h[16]){return !memcmp(h,SokuLib::targetHash,16);}
extern "C" __declspec(dllexport) int getPriority(){return 0;}
extern "C" __declspec(dllexport) bool Initialize(HMODULE self,HMODULE){
 wchar_t path[32768];if(!GetModuleFileNameW(self,path,32768))return false;
 auto ini=std::filesystem::path(path).replace_extension(L".ini");
 auto read=[&](auto k,int v){return GetPrivateProfileIntW(L"bridge",k,v,ini.c_str());};
 if(!read(L"enabled",1))return true;
 auto setting=[&](auto env,auto key,auto fallback)->std::wstring{
  wchar_t buf[64]{};SetLastError(0);auto len=GetEnvironmentVariableW(env,buf,64);
  if(!len && GetLastError()==ERROR_ENVVAR_NOT_FOUND)len=GetPrivateProfileStringW(L"bridge",key,fallback,buf,64,ini.c_str());
  return len && len<63?buf:L"";
 };
 auto mode=setting(L"SOKU_BRIDGE_MODE",L"mode",L"telemetry_only");
 auto s=setting(L"SOKU_BRIDGE_SIDE",L"side",L"0"),h=setting(L"SOKU_BRIDGE_HEADLESS",L"headless",L"0"),
      f=setting(L"SOKU_BRIDGE_FAST_REPLAY",L"fast_replay",L"0"),p=setting(L"SOKU_BRIDGE_PORT",L"port",L"17023"),
      np=setting(L"SOKU_BRIDGE_ALLOW_NETPLAY",L"allow_netplay",L"0");
 auto flag=[](auto& v){return v==L"0"||v==L"1";};
 if((mode!=L"telemetry_only"&&mode!=L"agent_control")||!flag(s)||!flag(h)||!flag(f)||!flag(np)||
    p.empty()||p.size()>5||p.find_first_not_of(L"0123456789")!=p.npos)return false;
 control=mode==L"agent_control";side=s==L"1";headless=h==L"1";fast=f==L"1";allowNetplay=np==L"1";
 auto port=wcstoul(p.c_str(),nullptr,10);
 if(!port||port>65535||(fast&&!headless)||read(L"skip_render",0)||read(L"auto_exit_replay",0))return false;
 char filename[128]{};
 DWORD len=GetEnvironmentVariableA("SOKU_BATCH_REP",filename,sizeof filename);
 if(len){
  if(control || len>=sizeof filename)return false;
  std::string name(filename);
  if(name.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyz_.-")!=std::string::npos ||
     !name.ends_with(".rep"))return false;
  replay="replay/dataset_v1/"+name;
  batch=true;
  fprintf(stderr,"soku_bridge: armed %s\n",replay.c_str());fflush(stderr);
 }
 char smoke[2]{};
 vsComSmoke=GetEnvironmentVariableA("SOKU_BRIDGE_VSCOM_SMOKE",smoke,2)==1 && smoke[0]=='1';
 ext=setting(L"SOKU_BRIDGE_EXT",L"ext",L"0")==L"1";
 auto match=setting(L"SOKU_BRIDGE_MATCH_MODE",L"match_mode",L"");
 auto lock=setting(L"SOKU_BRIDGE_RL_LOCKSTEP",L"rl_lockstep",L"0");
 if(!flag(lock) || (!match.empty() && match!=L"vscom" && match!=L"selfplay"))return false;
 selfplay=match==L"selfplay";lockstep=lock==L"1";vsComSmoke|=!match.empty();
 if(headless && lockstep && setting(L"SOKU_BRIDGE_LEARNER_WAIT",L"learner_wait",L"0")==L"1")
  barrierMs=300000;
 if((lockstep&&!vsComSmoke)||(selfplay&&!lockstep))return false;
 auto number=[&](auto env,auto key,auto fallback,int max,int& dest){
  auto value=setting(env,key,fallback);
  if(value.empty() || value.size()>2 || value.find_first_not_of(L"0123456789")!=value.npos)return false;
  dest=_wtoi(value.c_str());return dest<=max;
 };
 if(!number(L"SOKU_BRIDGE_P1_CHAR",L"p1_char",L"0",19,characters[0]) ||
    !number(L"SOKU_BRIDGE_P2_CHAR",L"p2_char",L"0",19,characters[1]) ||
    !number(L"SOKU_BRIDGE_COM_DIFFICULTY",L"com_difficulty",L"1",3,difficulty))return false;
 if(vsComSmoke && (!headless||batch||!control||side!=0||fast))return false;
 if(headless && ((!batch&&!vsComSmoke)||!nullRenderer(ini)))return false;
 WSADATA w;if(WSAStartup(MAKEWORD(2,2),&w))return false;
 listener=socket(AF_INET,SOCK_STREAM,IPPROTO_TCP);sockaddr_in ad{};ad.sin_family=AF_INET;ad.sin_addr.s_addr=htonl(INADDR_LOOPBACK);ad.sin_port=htons(u16(port));u_long on=1;
 if(bind(listener,(sockaddr*)&ad,sizeof ad)||listen(listener,(lockstep||batch)?1:16)||ioctlsocket(listener,FIONBIO,&on)){closesocket(listener);WSACleanup();return false;}
 auto& slot=SokuLib::VTable_BattleManager.onProcess;DWORD old;
 if(!VirtualProtect(&slot,sizeof slot,PAGE_READWRITE,&old)){closesocket(listener);WSACleanup();return false;}
 if(!replay.empty() || vsComSmoke){
  auto& title=S::VTable_Title.onProcess; DWORD prev;
  if(!VirtualProtect(&title,sizeof title,PAGE_READWRITE,&prev)){
   VirtualProtect(&slot,sizeof slot,old,&old);closesocket(listener);WSACleanup();return false;
  }
  titleOriginal=title;title=static_cast<decltype(titleOriginal)>(&TitleHook::tick);
  VirtualProtect(&title,sizeof title,prev,&prev);
 }
 if(vsComSmoke){
  auto& sel=S::VTable_Select.onProcess;DWORD prev;
  if(!VirtualProtect(&sel,sizeof sel,PAGE_READWRITE,&prev))return false;
  selectOriginal=sel;sel=static_cast<decltype(selectOriginal)>(&SelectHook::tick);
  VirtualProtect(&sel,sizeof sel,prev,&prev);
 }
 if(allowNetplay && control && !lockstep && !batch){
  auto& sv=S::VTable_BattleServer.onProcess;DWORD prevSv;
  if(!VirtualProtect(&sv,sizeof sv,PAGE_READWRITE,&prevSv))return false;
  svOriginal=sv;sv=static_cast<decltype(svOriginal)>(&BattleServerHook::tick);
  VirtualProtect(&sv,sizeof sv,prevSv,&prevSv);
  auto& cl=S::VTable_BattleClient.onProcess;DWORD prevCl;
  if(!VirtualProtect(&cl,sizeof cl,PAGE_READWRITE,&prevCl))return false;
  clOriginal=cl;cl=static_cast<decltype(clOriginal)>(&BattleClientHook::tick);
  VirtualProtect(&cl,sizeof cl,prevCl,&prevCl);
 }
 original=slot;slot=static_cast<decltype(original)>(&Hook::tick);VirtualProtect(&slot,sizeof slot,old,&old);return true;
}

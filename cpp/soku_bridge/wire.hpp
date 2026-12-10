#pragma once
#include <cstdint>
#include <bit>
using u8=uint8_t; using i8=int8_t; using u16=uint16_t; using i16=int16_t; using u32=uint32_t;
constexpr u32 magic=0x554b4f53; constexpr u16 version=3;
#pragma pack(push,1)
struct Header {u32 tag; u16 ver,kind; u32 length,seq;};
struct Hello {u8 control,side;u16 cap;};
struct Input {i8 x,y;u8 buttons;};
struct DualInput {Input p[2];};
struct Control {u8 opcode;};
struct Player {float x,y,vx,vy; i8 face; u8 character; u16 action,sequence,pose,sub; i16 hp; u16 spirit,untech,limit,air; i16 flight; u16 cards[5],hits,damage; Input keys; i16 grazeTimer; u8 grazeFrame; u16 maxSpirit,spiritRegenDelay,timeWithBrokenOrb; u8 groundDashCount;};
struct Obj {float x,y,vx,vy,w,h;u8 owner,alive,graze,collision; i16 grazeCount;};
struct Frame {u16 weather,count,displayedWeather,weatherCounter,sceneId,subMode; int32_t matchState; u8 round,p1Wins,p2Wins; Player p[2];};
// Extension packet (kind 6), sent after every frame packet only when SOKU_BRIDGE_EXT=1: what the th123_ai tool
// reads from game memory and the v3 frame does not carry. Raw memory, no interpretation (floats travel as their
// 4 bytes). Payload: ExtHead, ExtPlayer[2], then sent[0]+sent[1] object records (P1's first), each an ExtObj
// followed by min(nHurt,5) hurt boxes, min(nAttack,5) attack boxes and one more box per set bit of attackRot.
struct ExtBox {int32_t left,top,right,bottom;};
struct ExtHead {u32 time; u8 stage,stage2,bgm,flags; u16 total[2],sent[2];};
struct ExtPlayer {
 u32 frame,image,fflags,aflags; i16 hitstop; u8 nAttack,nHurt,hurtRot,attackRot;
 ExtBox hurt[5],attack[5],attackRotBox[5];
 i16 timeStop; u8 correction,cardCount; u32 comboRate; u16 comboLimit,cardGauge;
 u32 speedPower,attackPower,defensePower; u16 cardCost[5]; u8 skills[16];
 i16 sorTimer,healTimer; u16 grimoires,fans; u32 dolls,rod; u16 dragonStar,drops,dropTimer;
 u8 keyValid,tailLen; int32_t keys[8]; u8 tail[160];
};
struct ExtObj {u32 id,x,y,vx,vy,frame,image,fflags,aflags; u16 action; i16 hp,hitstop; i8 dir; u8 nAttack,nHurt,hurtRot,attackRot,active;};
constexpr unsigned extObjCap=256; // per player (the frame packet above stops at 128 for both players together)
#pragma pack(pop)
static_assert(sizeof(ExtBox)==16 && sizeof(ExtHead)==16 && sizeof(ExtPlayer)==528 && sizeof(ExtObj)==48);
static_assert(std::endian::native==std::endian::little);
static_assert(sizeof(Header)==16 && sizeof(Hello)==4 && sizeof(Input)==3 && sizeof(Control)==1);
static_assert(sizeof(DualInput)==6 && sizeof(Player)==65 && sizeof(Obj)==30 && sizeof(Frame)==149);

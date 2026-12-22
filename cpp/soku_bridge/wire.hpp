#pragma once
#include <cstdint>
#include <bit>
using u8=uint8_t; using i8=int8_t; using u16=uint16_t; using i16=int16_t; using u32=uint32_t; using i32=int32_t;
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
// 4 bytes). Payload order:
//   1. ExtHead (16B)
//   2. ExtPlayer[2] (2 * 528B)
//   3. sent[0]+sent[1] object records (P1's first), each an ExtObj (48B v1, or 56B with extObjV2)
//      followed by min(nHurt,5) hurt boxes, min(nAttack,5) attack boxes and one more box per set bit of attackRot
//   4. Optional ExtNet (8B) when flags & extNet
//   5. Optional ExtConfirmed (5B) when flags & extConfirmed (only together with extNet)
//   6. Optional ExtPlayerV14[2] (2 * 62B) when flags & extV14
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
// ExtObj v2 (ExtHead.flags & extObjV2): + collision state (GameObjectBase +0x190 collisionType, +0x194 collisionLimit,
// +0x1B8 / +0x1BC the previous frame's values) and GameObject +0x394 grazeCounter, +0x396 projectile-hit counter.
struct ExtObj {u32 id,x,y,vx,vy,frame,image,fflags,aflags; u16 action; i16 hp,hitstop; i8 dir; u8 nAttack,nHurt,hurtRot,attackRot,active;
 u8 collisionType; i8 collisionLimit; u8 prevCollisionType; i8 prevCollisionLimit; i16 grazeCounter,projectileHits;};
constexpr u8 extObjV2=0x01;
// ExtObj v3 (ExtHead.flags & extObjV3): appends AnimationObject::frameState.sequenceId (+0x13E) and poseId (+0x140).
struct ExtObjV3 : ExtObj {u16 sequence,pose;};
constexpr u8 extObjV3=0x20;
// ExtNet (ExtHead.flags & extNet): appended after the last object record, only in netplay scenes (BATTLESV / BATTLECL)
// with a net object. localDelay: giuroll's input delay (net object +0x80); specFrames: rollback states giuroll holds
// minus one (frames simulated on guessed remote input); rollbackDepth / rollbacks: deepest rollback and number of
// rollbacks since the previous frame packet (0: none); stallTicks: scene ticks without a simulated frame since the
// previous frame packet; giuroll: bit 0 giuroll.dll loaded, bit 1 rollback callbacks registered; isHost: P1 / server.
struct ExtNet {u8 localDelay,specFrames,rollbackDepth,rollbacks; u16 stallTicks; u8 giuroll,isHost;};
constexpr u8 extNet=0x02;
// ExtConfirmed (ExtHead.flags & extConfirmed, only together with extNet): right after ExtNet. confirmedFrame: C, the
// frame (game frame counter, ExtHead.time) of the oldest save giuroll still holds after the tick: every input before
// it is confirmed, so the state at the start of C is final. confirmedCount: kind-7 packets that follow this one.
// Kind 7 (same seq as the frame packet): u32 frame, u32 frame body length, the frame body of that frame (as kind 2)
// and its extension body (as kind 6, ExtHead.time = frame; extTruncated when objects had to be cut). Sent for every
// frame that became confirmed since the previous frame packet, oldest first; the last one is C.
struct ExtConfirmed {u32 confirmedFrame; u8 confirmedCount;};
constexpr u8 extConfirmed=0x04, extTruncated=0x08;
// ExtPlayerV14 (ExtHead.flags & extV14): appended at the end of the kind-6 payload (after objects, and after
// ExtNet / ExtConfirmed when present), two fixed-size records [P1, P2].
// FAIRNESS BOUNDARY: Actor pipelines may read ONLY the Actor-fair fields; CTDE-only fields are strictly
// training/critic/SMDP-only and must NEVER enter Actor observations or live policy inference.
struct ExtPlayerV14 {
 // --- Actor-fair fields (HUD / visual / public) ---
 u8  deckRemaining;          // +0x5C0: deckInfo.deck.size (clamped 0..255; scalar count 0..20 ONLY, NEVER card IDs)
 u8  handCardUsed;           // +0x60C: hand.handCardUsed (used/discarded card count, clamped 0..255)
 u8  hasSpotlight;           // +0x4CD: Calm weather spotlight visual indicator (0/1)
 i16 confusionTimer;         // +0x524: confusionDebuffTimer (visual confusion state)
 u32 magicPotionTimer;       // +0x848: float magicPotionTimeLeft (raw IEEE-754 bits, f32; frames, starts 360.0f, -1.0f/frame)
 i16 stopwatchTimer;         // +0x84C: short stopwatchTimeLeft (frames, starts 50)
 u8  skillLevelsRaw[16];     // +0x6A4: effectiveSkillLevel[16] (distinct from +0x6C4 skilledSkillLevel)
 u8  chargedAttack;          // +0x7F4: bool chargedAttack (guard-crush 6A/3A telegraph; 0/1)
 i16 redHp;                  // +0x498: short redHP (HUD recoverable red HP, 0..10000)
 u32 flightSpeed;            // +0x7DC: float flightSpeed (raw IEEE-754 bits, f32, px/frame; true +0x7DC)
 u32 flightAngle;            // +0x7E0: float flightAngle (raw IEEE-754 bits, f32, degrees -180..+180; true +0x7E0)
 // --- CTDE Critic-only fields (ZERO Actor access; training/SMDP-only) ---
 i16 meleeInvulTimer;        // +0x51C: CTDE-only
 i16 grabInvulTimer;         // +0x51E: CTDE-only
 i16 projectileInvulTimer;   // +0x520: CTDE-only
 i32 superarmorDamageTaken;  // +0x188: CTDE-only (unsigned int / int in SokuLib CharacterManager.hpp:149)
 u8  skillCancelCount;       // +0x4C8: CTDE-only (int in Player.hpp:52, clamped 0..255)
 u8  skillCancelsUsed[5];    // +0x800: CTDE-only (bool[5] at true +0x800, bypassing Player.hpp +0x10 KeyInput bug)
 i16 riverMistCounter;       // +0x4D4: CTDE-only
 u32 riverMistSpeed;         // +0x74C: CTDE-only (float riverMistAdditionalSpeed, raw IEEE-754 bits, f32)
 i16 spellStopCounter;       // +0x4A6: CTDE-only / SMDP freeze dt=0 (per-player spellStopCounter)
};
constexpr u8 extV14=0x10;
constexpr unsigned extLegacyCap=256,extObjCap=512; // per player; ordinary frame still 128 combined
// Advertise the wide writer only on frames crossing the old cap. No change
// to the header layout, object layout, or bytes of ordinary <=256 frames.
constexpr u8 extWideObjects=0x40;
#pragma pack(pop)
static_assert(sizeof(ExtBox)==16 && sizeof(ExtHead)==16 && sizeof(ExtPlayer)==528 && sizeof(ExtObj)==56 && sizeof(ExtObjV3)==60 && sizeof(ExtNet)==8 && sizeof(ExtConfirmed)==5 && sizeof(ExtPlayerV14)==62);
static_assert(std::endian::native==std::endian::little);
static_assert(sizeof(Header)==16 && sizeof(Hello)==4 && sizeof(Input)==3 && sizeof(Control)==1);
static_assert(sizeof(DualInput)==6 && sizeof(Player)==65 && sizeof(Obj)==30 && sizeof(Frame)==149);

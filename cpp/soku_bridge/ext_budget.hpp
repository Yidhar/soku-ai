#pragma once
#include "wire.hpp"
#include <algorithm>
#include <array>

// Ranking is a last resort, NOT the wire order. No opponent position, future
// frames or private character state may influence which objects are emitted.
namespace ext_budget {
enum Tier : unsigned { live, boxed, potential, active, inactive, tiers };
constexpr Tier priority(bool enabled, unsigned attack, unsigned hurt, int hp,
                        unsigned collision, int limit, u32 af) {
 if(attack){
  const bool repeat=(af&0x20000u) && (collision==1 || collision==2 || collision==7 ||
                                      (collision==6 && !(af&0x10000u)));
  if(enabled && af && (!collision || limit>0 || repeat))return live;
  return boxed;
 }
 if(!enabled)return inactive;
 return (limit>0 || hurt || hp>0 || af) ? potential : active;
}

// Walk is synchronous and visits at most UINT16_MAX nodes. No allocation,
// even in rollback callbacks. The common path does not inspect any tiers.
template<class Walk,class Rank,class Emit>
unsigned write(unsigned size,unsigned cap,u16& total,Walk walk,Rank rank,Emit emit){
 total=0;
 if(size<=cap){
  walk([&](auto o){++total;emit(o);});
  return total;
 }
 if(!cap){
  walk([&](auto){++total;});
  return 0;
 }
 std::array<unsigned,tiers> quota{};
 walk([&](auto o){++total;++quota[rank(o)];});
 unsigned left=cap;
 for(auto& n:quota){n=std::min(n,left);left-=n;}
 unsigned sent=0;
 walk([&](auto o){
  if(sent==cap)return;
  auto& n=quota[rank(o)];
  if(n){--n;emit(o);++sent;}
 });
 return sent;
}
} // namespace ext_budget

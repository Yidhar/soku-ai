// RAM-only DirectSound for headless games. The game gets a device and buffers that accept every call,
// and nothing reaches an audio endpoint: dsound.dll is never loaded, no mixer or device threads exist.
// A buffer keeps its bytes in process memory so Lock/Unlock work. Its play cursor never moves, so a
// one-shot Play is over at once, a looping Play reports PLAYING until Stop, and the game's BGM thread
// stops decoding after the two chunks it queues ahead of the cursor.
// th123 itself only calls Initialize, SetCooperativeLevel, GetCaps and CreateSoundBuffer on the device and
// QueryInterface, Lock, Unlock, Play, Stop, GetStatus, SetVolume, SetCurrentPosition and GetCurrentPosition
// on buffers (plus IDirectSound3DBuffer::SetMinDistance); the rest is there so that nothing can fail.
#define NOMINMAX
#include <windows.h>
#include <mmsystem.h>
#include <dsound.h>
#include <algorithm>
#include <atomic>
#include <memory>
#include <new>

namespace {
// dsound.h only declares its IIDs (they live in dxguid.lib); the few needed are spelled out here.
constexpr GUID kSound   {0x279AFA83,0x4981,0x11CE,{0xA5,0x21,0x00,0x20,0xAF,0x0B,0xE5,0x60}};
constexpr GUID kSound8  {0xC50A7E93,0xF395,0x4834,{0x9E,0xF6,0x7F,0xA9,0x9D,0xE5,0x09,0x66}};
constexpr GUID kBuffer  {0x279AFA85,0x4981,0x11CE,{0xA5,0x21,0x00,0x20,0xAF,0x0B,0xE5,0x60}};
constexpr GUID kBuffer8 {0x6825A449,0x7524,0x4D82,{0x92,0x0F,0x50,0xE3,0x6A,0xB3,0xAB,0x1E}};
constexpr GUID kListener{0x279AFA84,0x4981,0x11CE,{0xA5,0x21,0x00,0x20,0xAF,0x0B,0xE5,0x60}};
constexpr GUID kSpatial {0x279AFA86,0x4981,0x11CE,{0xA5,0x21,0x00,0x20,0xAF,0x0B,0xE5,0x60}};
constexpr GUID kNotify  {0xB0210783,0x89CD,0x11D0,{0xAF,0x08,0x00,0xA0,0xC9,0x25,0xCD,0x16}};
// Private: answered only by the buffers below, so DuplicateSoundBuffer can tell them from foreign ones.
constexpr GUID kOwn     {0x5D0C2A61,0x93B7,0x4E0A,{0x8F,0x4C,0x1B,0x77,0xE2,0x6A,0x30,0xD9}};

template<class T> HRESULT put(T* out,const T& v){if(!out)return DSERR_INVALIDPARAM;*out=v;return DS_OK;}

// An interface that is one part of a buffer object: same identity, same reference count.
template<class I> struct Part : I {
    IUnknown* whole=nullptr;
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id,void** out) override{return whole->QueryInterface(id,out);}
    ULONG STDMETHODCALLTYPE AddRef() override{return whole->AddRef();}
    ULONG STDMETHODCALLTYPE Release() override{return whole->Release();}
};
struct Spatial final : Part<IDirectSound3DBuffer> {
    DS3DBUFFER v{sizeof(DS3DBUFFER),{},{},DS3D_DEFAULTCONEANGLE,DS3D_DEFAULTCONEANGLE,{0,0,1},
                 DS3D_DEFAULTCONEOUTSIDEVOLUME,DS3D_DEFAULTMINDISTANCE,DS3D_DEFAULTMAXDISTANCE,DS3DMODE_NORMAL};
    HRESULT STDMETHODCALLTYPE GetAllParameters(LPDS3DBUFFER o) override{return put(o,v);}
    HRESULT STDMETHODCALLTYPE GetConeAngles(LPDWORD in,LPDWORD outer) override{
        if(!in||!outer)return DSERR_INVALIDPARAM;
        *in=v.dwInsideConeAngle;*outer=v.dwOutsideConeAngle;return DS_OK;}
    HRESULT STDMETHODCALLTYPE GetConeOrientation(D3DVECTOR* o) override{return put(o,v.vConeOrientation);}
    HRESULT STDMETHODCALLTYPE GetConeOutsideVolume(LPLONG o) override{return put(o,v.lConeOutsideVolume);}
    HRESULT STDMETHODCALLTYPE GetMaxDistance(D3DVALUE* o) override{return put(o,v.flMaxDistance);}
    HRESULT STDMETHODCALLTYPE GetMinDistance(D3DVALUE* o) override{return put(o,v.flMinDistance);}
    HRESULT STDMETHODCALLTYPE GetMode(LPDWORD o) override{return put(o,v.dwMode);}
    HRESULT STDMETHODCALLTYPE GetPosition(D3DVECTOR* o) override{return put(o,v.vPosition);}
    HRESULT STDMETHODCALLTYPE GetVelocity(D3DVECTOR* o) override{return put(o,v.vVelocity);}
    HRESULT STDMETHODCALLTYPE SetAllParameters(LPCDS3DBUFFER p,DWORD) override{
        if(!p||p->dwSize<sizeof v)return DSERR_INVALIDPARAM;
        v=*p;v.dwSize=sizeof v;return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetConeAngles(DWORD in,DWORD outer,DWORD) override{
        v.dwInsideConeAngle=in;v.dwOutsideConeAngle=outer;return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetConeOrientation(D3DVALUE x,D3DVALUE y,D3DVALUE z,DWORD) override{
        v.vConeOrientation={x,y,z};return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetConeOutsideVolume(LONG n,DWORD) override{v.lConeOutsideVolume=n;return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetMaxDistance(D3DVALUE d,DWORD) override{v.flMaxDistance=d;return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetMinDistance(D3DVALUE d,DWORD) override{v.flMinDistance=d;return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetMode(DWORD m,DWORD) override{v.dwMode=m;return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetPosition(D3DVALUE x,D3DVALUE y,D3DVALUE z,DWORD) override{
        v.vPosition={x,y,z};return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetVelocity(D3DVALUE x,D3DVALUE y,D3DVALUE z,DWORD) override{
        v.vVelocity={x,y,z};return DS_OK;}
};
struct Listener final : Part<IDirectSound3DListener> {
    DS3DLISTENER v{sizeof(DS3DLISTENER),{},{},{0,0,1},{0,1,0},DS3D_DEFAULTDISTANCEFACTOR,
                   DS3D_DEFAULTROLLOFFFACTOR,DS3D_DEFAULTDOPPLERFACTOR};
    HRESULT STDMETHODCALLTYPE GetAllParameters(LPDS3DLISTENER o) override{return put(o,v);}
    HRESULT STDMETHODCALLTYPE GetDistanceFactor(D3DVALUE* o) override{return put(o,v.flDistanceFactor);}
    HRESULT STDMETHODCALLTYPE GetDopplerFactor(D3DVALUE* o) override{return put(o,v.flDopplerFactor);}
    HRESULT STDMETHODCALLTYPE GetOrientation(D3DVECTOR* front,D3DVECTOR* top) override{
        if(!front||!top)return DSERR_INVALIDPARAM;
        *front=v.vOrientFront;*top=v.vOrientTop;return DS_OK;}
    HRESULT STDMETHODCALLTYPE GetPosition(D3DVECTOR* o) override{return put(o,v.vPosition);}
    HRESULT STDMETHODCALLTYPE GetRolloffFactor(D3DVALUE* o) override{return put(o,v.flRolloffFactor);}
    HRESULT STDMETHODCALLTYPE GetVelocity(D3DVECTOR* o) override{return put(o,v.vVelocity);}
    HRESULT STDMETHODCALLTYPE SetAllParameters(LPCDS3DLISTENER p,DWORD) override{
        if(!p||p->dwSize<sizeof v)return DSERR_INVALIDPARAM;
        v=*p;v.dwSize=sizeof v;return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetDistanceFactor(D3DVALUE f,DWORD) override{v.flDistanceFactor=f;return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetDopplerFactor(D3DVALUE f,DWORD) override{v.flDopplerFactor=f;return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetOrientation(D3DVALUE fx,D3DVALUE fy,D3DVALUE fz,
                                             D3DVALUE tx,D3DVALUE ty,D3DVALUE tz,DWORD) override{
        v.vOrientFront={fx,fy,fz};v.vOrientTop={tx,ty,tz};return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetPosition(D3DVALUE x,D3DVALUE y,D3DVALUE z,DWORD) override{
        v.vPosition={x,y,z};return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetRolloffFactor(D3DVALUE f,DWORD) override{v.flRolloffFactor=f;return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetVelocity(D3DVALUE x,D3DVALUE y,D3DVALUE z,DWORD) override{
        v.vVelocity={x,y,z};return DS_OK;}
    HRESULT STDMETHODCALLTYPE CommitDeferredSettings() override{return DS_OK;}
};
struct Notify final : Part<IDirectSoundNotify> {
    // Accepted and never signalled: the play cursor does not move.
    HRESULT STDMETHODCALLTYPE SetNotificationPositions(DWORD n,LPCDSBPOSITIONNOTIFY p) override{
        return n&&!p?DSERR_INVALIDPARAM:DS_OK;}
};

struct Buffer final : IDirectSoundBuffer8 {
    std::atomic<ULONG> refs{1};
    const DWORD flags,size;
    const bool primary;
    const std::shared_ptr<BYTE[]> data;           // shared with duplicates, as in DirectSound
    WAVEFORMATEX format{WAVE_FORMAT_PCM,2,44100,176400,4,16,0};
    std::atomic<DWORD> status{0},cursor{0};       // read by the game's BGM thread
    DWORD frequency;
    LONG volume=DSBVOLUME_MAX,pan=DSBPAN_CENTER;
    Spatial spatial;Listener listener;Notify notify;
    Buffer(DWORD flags,DWORD size,const WAVEFORMATEX* f,std::shared_ptr<BYTE[]> bytes):
        flags(flags),size(size),primary(flags&DSBCAPS_PRIMARYBUFFER),data(std::move(bytes)){
        if(f)format=*f;
        frequency=format.nSamplesPerSec;
        spatial.whole=listener.whole=notify.whole=this;
    }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id,void** out) override{
        if(!out)return E_POINTER;
        if(id==__uuidof(IUnknown)||id==kBuffer||id==kOwn||(id==kBuffer8&&!primary))
            *out=static_cast<IDirectSoundBuffer8*>(this);
        else if(id==kListener&&primary)*out=&listener;
        else if(id==kSpatial&&!primary)*out=&spatial;
        else if(id==kNotify&&!primary)*out=&notify;
        else{*out=nullptr;return E_NOINTERFACE;}
        AddRef();return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override{return ++refs;}
    ULONG STDMETHODCALLTYPE Release() override{
        if(primary){                               // part of its device, which frees it: see Device
            ULONG n=refs.load();
            while(n&&!refs.compare_exchange_weak(n,n-1)){}
            return n?n-1:0;
        }
        ULONG n=--refs;if(!n)delete this;return n;
    }
    HRESULT STDMETHODCALLTYPE GetCaps(LPDSBCAPS c) override{
        if(!c||c->dwSize<sizeof(DSBCAPS))return DSERR_INVALIDPARAM;
        *c={sizeof(DSBCAPS),(flags&~DWORD(DSBCAPS_LOCHARDWARE))|DSBCAPS_LOCSOFTWARE,size,0,0};return DS_OK;
    }
    HRESULT STDMETHODCALLTYPE GetCurrentPosition(LPDWORD play,LPDWORD write) override{
        DWORD at=cursor;
        if(play)*play=at;
        if(write)*write=at;
        return DS_OK;
    }
    HRESULT STDMETHODCALLTYPE GetFormat(LPWAVEFORMATEX f,DWORD room,LPDWORD written) override{
        DWORD n=sizeof format;
        if(f){n=std::min(n,room);memcpy(f,&format,n);}
        else if(!written)return DSERR_INVALIDPARAM;
        if(written)*written=n;
        return DS_OK;
    }
    HRESULT STDMETHODCALLTYPE GetVolume(LPLONG o) override{return put(o,volume);}
    HRESULT STDMETHODCALLTYPE GetPan(LPLONG o) override{return put(o,pan);}
    HRESULT STDMETHODCALLTYPE GetFrequency(LPDWORD o) override{return put(o,frequency);}
    HRESULT STDMETHODCALLTYPE GetStatus(LPDWORD o) override{return put(o,status.load());}
    HRESULT STDMETHODCALLTYPE Initialize(LPDIRECTSOUND,LPCDSBUFFERDESC) override{return DSERR_ALREADYINITIALIZED;}
    HRESULT STDMETHODCALLTYPE Lock(DWORD at,DWORD n,LPVOID* p1,LPDWORD n1,LPVOID* p2,LPDWORD n2,DWORD how) override{
        if(!p1||!n1)return DSERR_INVALIDPARAM;
        if(!size)return DSERR_INVALIDCALL;         // the primary buffer holds no bytes
        if(how&DSBLOCK_FROMWRITECURSOR)at=cursor;
        if(how&DSBLOCK_ENTIREBUFFER)n=size;
        if(at>=size||!n||n>size)return DSERR_INVALIDPARAM;
        DWORD first=std::min(n,size-at);           // what is left wraps to the start of the buffer
        *p1=data.get()+at;*n1=first;
        if(p2)*p2=n>first?data.get():nullptr;
        if(n2)*n2=n-first;
        return DS_OK;
    }
    HRESULT STDMETHODCALLTYPE Play(DWORD,DWORD,DWORD how) override{
        status=how&DSBPLAY_LOOPING?DSBSTATUS_PLAYING|DSBSTATUS_LOOPING:0;return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetCurrentPosition(DWORD at) override{
        if(at>=size)return DSERR_INVALIDPARAM;
        cursor=at;return DS_OK;
    }
    HRESULT STDMETHODCALLTYPE SetFormat(LPCWAVEFORMATEX f) override{
        if(!f)return DSERR_INVALIDPARAM;
        if(!primary)return DSERR_INVALIDCALL;
        format=*f;frequency=format.nSamplesPerSec;return DS_OK;
    }
    HRESULT STDMETHODCALLTYPE SetVolume(LONG v) override{volume=v;return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetPan(LONG p) override{pan=p;return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetFrequency(DWORD hz) override{
        frequency=hz==DSBFREQUENCY_ORIGINAL?format.nSamplesPerSec:hz;return DS_OK;}
    HRESULT STDMETHODCALLTYPE Stop() override{status=0;return DS_OK;}
    HRESULT STDMETHODCALLTYPE Unlock(LPVOID,DWORD,LPVOID,DWORD) override{return DS_OK;}
    HRESULT STDMETHODCALLTYPE Restore() override{return DS_OK;}
    HRESULT STDMETHODCALLTYPE SetFX(DWORD n,LPDSEFFECTDESC,LPDWORD) override{return n?DSERR_CONTROLUNAVAIL:DS_OK;}
    HRESULT STDMETHODCALLTYPE AcquireResources(DWORD,DWORD,LPDWORD) override{return DS_OK;}
    HRESULT STDMETHODCALLTYPE GetObjectInPath(REFGUID,DWORD,REFGUID,LPVOID* out) override{
        if(out)*out=nullptr;
        return DSERR_OBJECTNOTFOUND;
    }
};

struct Device final : IDirectSound8 {
    std::atomic<ULONG> refs{1};
    bool ready=false;
    DWORD speakers=DSSPEAKER_STEREO;
    // The primary buffer is part of the device and only counts its references: with 3D sound on, the game
    // releases it once more than it acquired it, which DirectSound tolerates.
    Buffer primary{DSBCAPS_PRIMARYBUFFER|DSBCAPS_CTRL3D|DSBCAPS_CTRLVOLUME|DSBCAPS_CTRLPAN,0,nullptr,nullptr};
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id,void** out) override{
        if(!out)return E_POINTER;
        if(id!=__uuidof(IUnknown)&&id!=kSound&&id!=kSound8){*out=nullptr;return E_NOINTERFACE;}
        *out=static_cast<IDirectSound8*>(this);AddRef();return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override{return ++refs;}
    ULONG STDMETHODCALLTYPE Release() override{ULONG n=--refs;if(!n)delete this;return n;}
    HRESULT STDMETHODCALLTYPE CreateSoundBuffer(LPCDSBUFFERDESC d,LPDIRECTSOUNDBUFFER* out,LPUNKNOWN outer) override{
        if(!out)return DSERR_INVALIDPARAM;
        *out=nullptr;
        if(!d||outer||(d->dwSize!=sizeof(DSBUFFERDESC)&&d->dwSize!=sizeof(DSBUFFERDESC1)))return DSERR_INVALIDPARAM;
        if(d->dwFlags&DSBCAPS_PRIMARYBUFFER){primary.AddRef();*out=&primary;return DS_OK;}
        if(!d->lpwfxFormat||d->dwBufferBytes<DSBSIZE_MIN||d->dwBufferBytes>DSBSIZE_MAX)return DSERR_INVALIDPARAM;
        try{
            *out=new Buffer(d->dwFlags,d->dwBufferBytes,d->lpwfxFormat,std::make_shared<BYTE[]>(d->dwBufferBytes));
            return DS_OK;
        }catch(const std::bad_alloc&){return DSERR_OUTOFMEMORY;}
    }
    HRESULT STDMETHODCALLTYPE GetCaps(LPDSCAPS c) override{
        if(!c||c->dwSize<sizeof(DSCAPS))return DSERR_INVALIDPARAM;
        *c={sizeof(DSCAPS)};
        c->dwFlags=DSCAPS_PRIMARYMONO|DSCAPS_PRIMARYSTEREO|DSCAPS_PRIMARY8BIT|DSCAPS_PRIMARY16BIT|DSCAPS_CONTINUOUSRATE|
                   DSCAPS_SECONDARYMONO|DSCAPS_SECONDARYSTEREO|DSCAPS_SECONDARY8BIT|DSCAPS_SECONDARY16BIT;
        c->dwMinSecondarySampleRate=DSBFREQUENCY_MIN;c->dwMaxSecondarySampleRate=DSBFREQUENCY_MAX;
        c->dwPrimaryBuffers=1;
        return DS_OK;
    }
    HRESULT STDMETHODCALLTYPE DuplicateSoundBuffer(LPDIRECTSOUNDBUFFER from,LPDIRECTSOUNDBUFFER* out) override{
        if(!out)return DSERR_INVALIDPARAM;
        *out=nullptr;
        Buffer* src=nullptr;
        if(!from||FAILED(from->QueryInterface(kOwn,reinterpret_cast<void**>(&src))))return DSERR_INVALIDPARAM;
        HRESULT hr=DSERR_INVALIDCALL;              // the primary buffer cannot be duplicated
        if(!src->primary)try{
            *out=new Buffer(src->flags,src->size,&src->format,src->data);hr=DS_OK;
        }catch(const std::bad_alloc&){hr=DSERR_OUTOFMEMORY;}
        src->Release();return hr;
    }
    HRESULT STDMETHODCALLTYPE SetCooperativeLevel(HWND,DWORD) override{return DS_OK;}
    HRESULT STDMETHODCALLTYPE Compact() override{return DS_OK;}
    HRESULT STDMETHODCALLTYPE GetSpeakerConfig(LPDWORD o) override{return put(o,speakers);}
    HRESULT STDMETHODCALLTYPE SetSpeakerConfig(DWORD s) override{speakers=s;return DS_OK;}
    HRESULT STDMETHODCALLTYPE Initialize(LPCGUID) override{
        if(ready)return DSERR_ALREADYINITIALIZED;
        ready=true;return DS_OK;
    }
    HRESULT STDMETHODCALLTYPE VerifyCertification(LPDWORD o) override{return put(o,DWORD(DS_UNCERTIFIED));}
};
}

// What a headless game receives for CoCreateInstance(CLSID_DirectSound8): see noSound in bridge.cpp.
HRESULT nullSound(REFIID id,void** out){
    if(!out)return E_POINTER;
    *out=nullptr;
    auto device=new(std::nothrow) Device;
    if(!device)return E_OUTOFMEMORY;
    HRESULT hr=device->QueryInterface(id,out);
    device->Release();return hr;
}

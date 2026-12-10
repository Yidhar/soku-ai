// RAM-only D3D9 for the isolated replay worker. No display enumeration,
// Present wait, texture upload, or calls to a system graphics device.
#define NOMINMAX
#include <windows.h>
#include <d3d9.h>
#include "../../vendor/SokuLib/directx/d3dx9.h"
struct __declspec(uuid("f6ceb4b3-4e4c-40dd-b883-8d8de5ea0cd5")) ID3DXEffect;
#include <atomic>
#include <algorithm>
#include <vector>
#include <memory>
#include <stdexcept>
#include <type_traits>

template<class I> struct Com : I {
    std::atomic<ULONG> refs{1};
    virtual ~Com() = default;
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id,void** out) override {
        if(!out)return E_POINTER;
        *out=nullptr;
        bool ok=id==__uuidof(IUnknown)||id==__uuidof(I);
        if constexpr(std::is_base_of_v<IDirect3DResource9,I>) ok|=id==__uuidof(IDirect3DResource9);
        if constexpr(std::is_base_of_v<IDirect3DBaseTexture9,I>) ok|=id==__uuidof(IDirect3DBaseTexture9);
        if(!ok)return E_NOINTERFACE;
        *out=static_cast<I*>(this);AddRef();return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override {return ++refs;}
    ULONG STDMETHODCALLTYPE Release() override {auto n=--refs;if(!n)delete this;return n;}
};
#include "null_base.hpp"

namespace {
template<class I> struct Ref {
    I* p;
    explicit Ref(I* p):p(p){if(p)p->AddRef();}
    Ref(const Ref&)=delete;
    ~Ref(){if(p)p->Release();}
    HRESULT get(I** out){if(!out)return E_POINTER;*out=p;if(!p)return D3DERR_NOTFOUND;p->AddRef();return S_OK;}
};
template<class Base> struct Child : Base {
    Ref<IDirect3DDevice9> dev;
    explicit Child(IDirect3DDevice9* d):dev(d){}
    HRESULT STDMETHODCALLTYPE GetDevice(IDirect3DDevice9** out) override{return dev.get(out);}
};
template<class T,class I,class... A> HRESULT make(I** out,A&&... args){
    if(!out)return E_POINTER;
    *out=nullptr;
    try{*out=new T(std::forward<A>(args)...);return S_OK;}
    catch(const std::bad_alloc&){return E_OUTOFMEMORY;}
    catch(const std::invalid_argument&){return D3DERR_INVALIDCALL;}
}
unsigned bytes(D3DFORMAT f){
    switch(f){
    case D3DFMT_A8:case D3DFMT_L8:case D3DFMT_P8:return 1;
    case D3DFMT_A1R5G5B5:case D3DFMT_X1R5G5B5:case D3DFMT_R5G6B5:
    case D3DFMT_A4R4G4B4:case D3DFMT_A8L8:case D3DFMT_D16:return 2;
    case D3DFMT_R8G8B8:return 3;
    case D3DFMT_A8R8G8B8:case D3DFMT_X8R8G8B8:case D3DFMT_A8B8G8R8:
    case D3DFMT_D24S8:case D3DFMT_D24X8:return 4;
    default:return 0;}
}
struct Pixels {
    D3DSURFACE_DESC desc; UINT stride; bool locked=false;
    std::vector<BYTE> data;
    Pixels(UINT w,UINT h,D3DFORMAT f,DWORD use,D3DPOOL pool):
        desc{f,D3DRTYPE_SURFACE,use,pool,D3DMULTISAMPLE_NONE,0,w,h},stride(w*bytes(f)){
        if(!w||!h||w>4096||h>4096||!bytes(f))throw std::invalid_argument("surface");
        data.resize(size_t(stride)*h);
    }
    HRESULT lock(D3DLOCKED_RECT* out,const RECT* rect){
        if(!out||locked)return D3DERR_INVALIDCALL;
        RECT r=rect?*rect:RECT{0,0,LONG(desc.Width),LONG(desc.Height)};
        if(r.left<0||r.top<0||r.left>=r.right||r.top>=r.bottom||
           r.right>LONG(desc.Width)||r.bottom>LONG(desc.Height))return D3DERR_INVALIDCALL;
        *out={INT(stride),data.data()+r.top*stride+r.left*bytes(desc.Format)};
        locked=true;return S_OK;
    }
    HRESULT unlock(){if(!locked)return D3DERR_INVALIDCALL;locked=false;return S_OK;}
};
struct Surface : Child<BaseSurface9> {
    std::shared_ptr<Pixels> img;
    Surface(IDirect3DDevice9* d,std::shared_ptr<Pixels> p):Child(d),img(std::move(p)){}
    Surface(IDirect3DDevice9* d,UINT w,UINT h,D3DFORMAT f,DWORD use,D3DPOOL pool):
        Surface(d,std::make_shared<Pixels>(w,h,f,use,pool)){}
    D3DRESOURCETYPE STDMETHODCALLTYPE GetType() override{return D3DRTYPE_SURFACE;}
    HRESULT STDMETHODCALLTYPE GetDesc(D3DSURFACE_DESC* out) override{if(!out)return E_POINTER;*out=img->desc;return S_OK;}
    HRESULT STDMETHODCALLTYPE LockRect(D3DLOCKED_RECT* out,const RECT* r,DWORD) override{return img->lock(out,r);}
    HRESULT STDMETHODCALLTYPE UnlockRect() override{return img->unlock();}
};
struct Texture : Child<BaseTexture9> {
    std::vector<std::shared_ptr<Pixels>> levels;
    Texture(IDirect3DDevice9* d,UINT w,UINT h,UINT count,DWORD use,D3DFORMAT f,D3DPOOL pool):Child(d){
        for(;;){levels.push_back(std::make_shared<Pixels>(w,h,f,use,pool));
            if(levels.size()==count||(w==1&&h==1))break;
            w=std::max(1u,w/2);h=std::max(1u,h/2);}
    }
    D3DRESOURCETYPE STDMETHODCALLTYPE GetType() override{return D3DRTYPE_TEXTURE;}
    DWORD STDMETHODCALLTYPE GetLevelCount() override{return DWORD(levels.size());}
    HRESULT STDMETHODCALLTYPE GetLevelDesc(UINT i,D3DSURFACE_DESC* o) override{
        if(i>=levels.size()||!o)return D3DERR_INVALIDCALL;*o=levels[i]->desc;return S_OK;}
    HRESULT STDMETHODCALLTYPE GetSurfaceLevel(UINT i,IDirect3DSurface9** o) override{
        return i<levels.size()?make<Surface>(o,dev.p,levels[i]):D3DERR_INVALIDCALL;}
    HRESULT STDMETHODCALLTYPE LockRect(UINT i,D3DLOCKED_RECT* o,const RECT* r,DWORD) override{
        return i<levels.size()?levels[i]->lock(o,r):D3DERR_INVALIDCALL;}
    HRESULT STDMETHODCALLTYPE UnlockRect(UINT i) override{return i<levels.size()?levels[i]->unlock():D3DERR_INVALIDCALL;}
};
template<class B,class Desc> struct Buffer : Child<B>{
    Desc desc;std::vector<BYTE> data;bool locked=false;
    Buffer(IDirect3DDevice9* d,Desc s):Child<B>(d),desc(s),data(s.Size){}
    D3DRESOURCETYPE STDMETHODCALLTYPE GetType() override{return desc.Type;}
    HRESULT STDMETHODCALLTYPE GetDesc(Desc* o) override{if(!o)return E_POINTER;*o=desc;return S_OK;}
    HRESULT STDMETHODCALLTYPE Lock(UINT pos,UINT n,void** o,DWORD) override{
        if(!o||locked||pos>=data.size()||n>data.size()-pos)return D3DERR_INVALIDCALL;
        *o=data.data()+pos;locked=true;return S_OK;}
    HRESULT STDMETHODCALLTYPE Unlock() override{if(!locked)return D3DERR_INVALIDCALL;locked=false;return S_OK;}
};
constexpr D3DDISPLAYMODE mode{640,480,60,D3DFMT_X8R8G8B8};
HRESULT caps(D3DCAPS9* c){
    if(!c)return E_POINTER;
    *c={};c->DeviceType=D3DDEVTYPE_HAL;c->MaxTextureWidth=c->MaxTextureHeight=4096;
    c->MaxSimultaneousTextures=c->MaxTextureBlendStages=8;c->MaxStreams=16;c->MaxStreamStride=255;
    c->MaxPrimitiveCount=c->MaxVertexIndex=0xfffff;c->MaxVertexShaderConst=256;
    c->VertexShaderVersion=D3DVS_VERSION(2,0);c->PixelShaderVersion=D3DPS_VERSION(2,0);
    c->DevCaps=D3DDEVCAPS_HWTRANSFORMANDLIGHT|D3DDEVCAPS_HWRASTERIZATION;
    c->TextureCaps=D3DPTEXTURECAPS_ALPHA|D3DPTEXTURECAPS_MIPMAP;
    c->PresentationIntervals=D3DPRESENT_INTERVAL_IMMEDIATE;return S_OK;
}
struct SwapChain : Child<BaseSwapChain9>{
    D3DPRESENT_PARAMETERS params;
    SwapChain(IDirect3DDevice9* d,D3DPRESENT_PARAMETERS p):Child(d),params(p){}
    HRESULT STDMETHODCALLTYPE GetBackBuffer(UINT n,D3DBACKBUFFER_TYPE t,IDirect3DSurface9** o) override{return dev.p->GetBackBuffer(0,n,t,o);}
    HRESULT STDMETHODCALLTYPE GetDisplayMode(D3DDISPLAYMODE* o) override{return dev.p->GetDisplayMode(0,o);}
    HRESULT STDMETHODCALLTYPE GetPresentParameters(D3DPRESENT_PARAMETERS* o) override{if(!o)return E_POINTER;*o=params;return S_OK;}
};
struct Effect : Child<BaseEffect>{
    using Child::Child;
    HRESULT STDMETHODCALLTYPE Begin(UINT* count,DWORD) override{if(count)*count=1;return S_OK;}
    D3DXHANDLE STDMETHODCALLTYPE GetTechnique(UINT i) override{return i?nullptr:"Null";}
    D3DXHANDLE STDMETHODCALLTYPE GetTechniqueByName(LPCSTR) override{return "Null";}
    D3DXHANDLE STDMETHODCALLTYPE GetCurrentTechnique() override{return "Null";}
    HRESULT STDMETHODCALLTYPE FindNextValidTechnique(D3DXHANDLE prev,D3DXHANDLE* o) override{
        if(!o)return E_POINTER;*o=prev?nullptr:"Null";return prev?S_FALSE:S_OK;}
};
struct Device : BaseDevice9{
    Ref<IDirect3D9> parent;D3DDEVICE_CREATION_PARAMETERS cp;
    std::shared_ptr<Pixels> back;
    D3DVIEWPORT9 viewport{0,0,640,480,0,1};
    D3DPRESENT_PARAMETERS pp;
    Device(IDirect3D9* d,D3DDEVICE_CREATION_PARAMETERS p,D3DPRESENT_PARAMETERS params):parent(d),cp(p),pp(params),
        back(std::make_shared<Pixels>(640,480,mode.Format,D3DUSAGE_RENDERTARGET,D3DPOOL_DEFAULT)){}
    HRESULT STDMETHODCALLTYPE GetDeviceCaps(D3DCAPS9* c) override{return caps(c);}
    HRESULT STDMETHODCALLTYPE GetCreationParameters(D3DDEVICE_CREATION_PARAMETERS* o) override{if(!o)return E_POINTER;*o=cp;return S_OK;}
    HRESULT STDMETHODCALLTYPE GetDirect3D(IDirect3D9** o) override{return parent.get(o);}
    UINT STDMETHODCALLTYPE GetAvailableTextureMem() override{return 512u<<20;}
    UINT STDMETHODCALLTYPE GetNumberOfSwapChains() override{return 1;}
    HRESULT STDMETHODCALLTYPE GetSwapChain(UINT i,IDirect3DSwapChain9** o) override{return i?D3DERR_INVALIDCALL:make<SwapChain>(o,this,pp);}
    HRESULT STDMETHODCALLTYPE CreateAdditionalSwapChain(D3DPRESENT_PARAMETERS* p,IDirect3DSwapChain9** o) override{return p?make<SwapChain>(o,this,*p):E_POINTER;}
    HRESULT STDMETHODCALLTYPE GetDisplayMode(UINT,D3DDISPLAYMODE* o) override{if(!o)return E_POINTER;*o=mode;return S_OK;}
    HRESULT STDMETHODCALLTYPE GetBackBuffer(UINT,UINT,D3DBACKBUFFER_TYPE,IDirect3DSurface9** o) override{return make<Surface>(o,this,back);}
    HRESULT STDMETHODCALLTYPE GetRenderTarget(DWORD i,IDirect3DSurface9** o) override{return i?D3DERR_NOTFOUND:make<Surface>(o,this,back);}
    HRESULT STDMETHODCALLTYPE GetViewport(D3DVIEWPORT9* o) override{if(!o)return E_POINTER;*o=viewport;return S_OK;}
    HRESULT STDMETHODCALLTYPE SetViewport(const D3DVIEWPORT9* p) override{if(!p)return E_POINTER;viewport=*p;return S_OK;}
    HRESULT STDMETHODCALLTYPE Reset(D3DPRESENT_PARAMETERS* p) override{return p?S_OK:E_POINTER;}
    HRESULT STDMETHODCALLTYPE CreateTexture(UINT w,UINT h,UINT l,DWORD u,D3DFORMAT f,D3DPOOL p,IDirect3DTexture9** o,HANDLE*) override{return make<Texture>(o,this,w,h,l,u,f,p);}
    HRESULT STDMETHODCALLTYPE CreateRenderTarget(UINT w,UINT h,D3DFORMAT f,D3DMULTISAMPLE_TYPE,DWORD,BOOL,IDirect3DSurface9** o,HANDLE*) override{return make<Surface>(o,this,w,h,f,D3DUSAGE_RENDERTARGET,D3DPOOL_DEFAULT);}
    HRESULT STDMETHODCALLTYPE CreateOffscreenPlainSurface(UINT w,UINT h,D3DFORMAT f,D3DPOOL p,IDirect3DSurface9** o,HANDLE*) override{return make<Surface>(o,this,w,h,f,0,p);}
    HRESULT STDMETHODCALLTYPE CreateDepthStencilSurface(UINT w,UINT h,D3DFORMAT f,D3DMULTISAMPLE_TYPE,DWORD,BOOL,IDirect3DSurface9** o,HANDLE*) override{return make<Surface>(o,this,w,h,f,D3DUSAGE_DEPTHSTENCIL,D3DPOOL_DEFAULT);}
    HRESULT STDMETHODCALLTYPE CreateVertexBuffer(UINT n,DWORD u,DWORD f,D3DPOOL p,IDirect3DVertexBuffer9** o,HANDLE*) override{
        return make<Buffer<BaseVertexBuffer9,D3DVERTEXBUFFER_DESC>>(o,this,D3DVERTEXBUFFER_DESC{D3DFMT_VERTEXDATA,D3DRTYPE_VERTEXBUFFER,u,p,n,f});}
    HRESULT STDMETHODCALLTYPE CreateIndexBuffer(UINT n,DWORD u,D3DFORMAT f,D3DPOOL p,IDirect3DIndexBuffer9** o,HANDLE*) override{
        return make<Buffer<BaseIndexBuffer9,D3DINDEXBUFFER_DESC>>(o,this,D3DINDEXBUFFER_DESC{f,D3DRTYPE_INDEXBUFFER,u,p,n});}
    HRESULT STDMETHODCALLTYPE CreateStateBlock(D3DSTATEBLOCKTYPE,IDirect3DStateBlock9** o) override{return make<Child<BaseStateBlock9>>(o,this);}
    HRESULT STDMETHODCALLTYPE EndStateBlock(IDirect3DStateBlock9** o) override{return make<Child<BaseStateBlock9>>(o,this);}
    HRESULT STDMETHODCALLTYPE CreatePixelShader(const DWORD*,IDirect3DPixelShader9** o) override{return make<Child<BasePixelShader9>>(o,this);}
    HRESULT STDMETHODCALLTYPE CreateVertexShader(const DWORD*,IDirect3DVertexShader9** o) override{return make<Child<BaseVertexShader9>>(o,this);}
    HRESULT STDMETHODCALLTYPE CreateVertexDeclaration(const D3DVERTEXELEMENT9*,IDirect3DVertexDeclaration9** o) override{return make<Child<BaseVertexDeclaration9>>(o,this);}
};
struct Factory : Base9{
    UINT STDMETHODCALLTYPE GetAdapterCount() override{return 1;}
    UINT STDMETHODCALLTYPE GetAdapterModeCount(UINT a,D3DFORMAT f) override{return a==0&&f==mode.Format;}
    HRESULT STDMETHODCALLTYPE GetAdapterDisplayMode(UINT a,D3DDISPLAYMODE* o) override{if(a||!o)return D3DERR_INVALIDCALL;*o=mode;return S_OK;}
    HRESULT STDMETHODCALLTYPE EnumAdapterModes(UINT a,D3DFORMAT f,UINT n,D3DDISPLAYMODE* o) override{return n||f!=mode.Format?D3DERR_INVALIDCALL:GetAdapterDisplayMode(a,o);}
    HRESULT STDMETHODCALLTYPE GetAdapterIdentifier(UINT a,DWORD,D3DADAPTER_IDENTIFIER9* o) override{if(a||!o)return D3DERR_INVALIDCALL;*o={};strcpy_s(o->Description,"Soku RAM device");return S_OK;}
    HRESULT STDMETHODCALLTYPE CheckDeviceType(UINT a,D3DDEVTYPE,D3DFORMAT,D3DFORMAT,BOOL) override{return a?D3DERR_INVALIDCALL:S_OK;}
    HRESULT STDMETHODCALLTYPE CheckDeviceFormat(UINT a,D3DDEVTYPE,D3DFORMAT,DWORD,D3DRESOURCETYPE,D3DFORMAT f) override{return !a&&bytes(f)?S_OK:D3DERR_NOTAVAILABLE;}
    HRESULT STDMETHODCALLTYPE CheckDepthStencilMatch(UINT a,D3DDEVTYPE,D3DFORMAT,D3DFORMAT,D3DFORMAT f) override{return !a&&bytes(f)?S_OK:D3DERR_NOTAVAILABLE;}
    HRESULT STDMETHODCALLTYPE CheckDeviceMultiSampleType(UINT a,D3DDEVTYPE,D3DFORMAT,BOOL,D3DMULTISAMPLE_TYPE t,DWORD* q) override{if(q)*q=1;return !a&&!t?S_OK:D3DERR_NOTAVAILABLE;}
    HRESULT STDMETHODCALLTYPE GetDeviceCaps(UINT a,D3DDEVTYPE,D3DCAPS9* c) override{return a?D3DERR_INVALIDCALL:caps(c);}
    HRESULT STDMETHODCALLTYPE CreateDevice(UINT a,D3DDEVTYPE t,HWND h,DWORD flags,D3DPRESENT_PARAMETERS* p,IDirect3DDevice9** o) override{
        if(a||!p)return D3DERR_INVALIDCALL;
        return make<Device>(o,this,D3DDEVICE_CREATION_PARAMETERS{a,t,h,flags},*p);}
};
}
extern "C" IDirect3D9* WINAPI SokuNullCreate9(UINT version){
    return version==D3D_SDK_VERSION?new(std::nothrow) Factory:nullptr;
}
#pragma comment(linker,"/export:SokuNullCreate9=_SokuNullCreate9@4")
extern "C" HRESULT WINAPI SokuNullEffect(IDirect3DDevice9* d,LPCVOID,UINT,const D3DXMACRO*,
    ID3DXInclude*,DWORD,ID3DXEffectPool*,ID3DXEffect** e,ID3DXBuffer** err){
    if(err)*err=nullptr;
    return make<Effect>(e,d);
}
#pragma comment(linker,"/export:SokuNullEffect=_SokuNullEffect@36")

// Direct Win32 COM ABI exercise. Does not create a window or call a hardware driver.
#include <windows.h>
#include <d3d9.h>
#include <cstdio>
#define CHECK(expr) do{if(!(expr)){std::fprintf(stderr,"line %d: %s\n",__LINE__,#expr);return 1;}}while(false)
int main(){
    auto m=LoadLibraryW(L"soku_null.dll");CHECK(m);
    auto create=reinterpret_cast<IDirect3D9*(WINAPI*)(UINT)>(GetProcAddress(m,"SokuNullCreate9"));
    CHECK(create);auto f=create(D3D_SDK_VERSION);CHECK(f);
    D3DDISPLAYMODE mode{};CHECK(SUCCEEDED(f->GetAdapterDisplayMode(0,&mode)) && mode.Width==640 && mode.Height==480);
    IDirect3DDevice9* dev=nullptr;D3DPRESENT_PARAMETERS pp{};pp.Windowed=TRUE;
    CHECK(SUCCEEDED(f->CreateDevice(0,D3DDEVTYPE_HAL,nullptr,0,&pp,&dev)) && dev);
    IDirect3DTexture9* tex=nullptr;
    CHECK(SUCCEEDED(dev->CreateTexture(8,8,0,0,D3DFMT_A8R8G8B8,D3DPOOL_MANAGED,&tex,nullptr)));
    CHECK(tex->GetLevelCount()==4);D3DLOCKED_RECT lr{};RECT rect{2,3,4,5};
    CHECK(SUCCEEDED(tex->LockRect(0,&lr,&rect,0)) && lr.Pitch==32);
    *static_cast<BYTE*>(lr.pBits)=77;CHECK(SUCCEEDED(tex->UnlockRect(0)));
    IDirect3DSurface9* s=nullptr;CHECK(SUCCEEDED(tex->GetSurfaceLevel(0,&s)));
    tex->Release();CHECK(SUCCEEDED(s->LockRect(&lr,nullptr,0)) && static_cast<BYTE*>(lr.pBits)[3*32+8]==77);
    CHECK(SUCCEEDED(s->UnlockRect()));s->Release();
    IDirect3DVertexBuffer9* vb=nullptr;void* ram=nullptr;
    CHECK(SUCCEEDED(dev->CreateVertexBuffer(64,0,0,D3DPOOL_MANAGED,&vb,nullptr)));
    CHECK(FAILED(vb->Lock(63,2,&ram,0)));CHECK(SUCCEEDED(vb->Lock(4,8,&ram,0)) && ram);
    CHECK(SUCCEEDED(vb->Unlock()));vb->Release();
    IDirect3DIndexBuffer9* ib=nullptr;
    CHECK(SUCCEEDED(dev->CreateIndexBuffer(32,0,D3DFMT_INDEX16,D3DPOOL_MANAGED,&ib,nullptr)));
    CHECK(SUCCEEDED(ib->Lock(0,0,&ram,0)) && ram);CHECK(SUCCEEDED(ib->Unlock()));ib->Release();
    IDirect3DSwapChain9* sc=nullptr;CHECK(SUCCEEDED(dev->GetSwapChain(0,&sc)));
    CHECK(SUCCEEDED(sc->Present(nullptr,nullptr,nullptr,nullptr,0)));sc->Release();
    IDirect3DStateBlock9* sb=nullptr;CHECK(SUCCEEDED(dev->CreateStateBlock(D3DSBT_ALL,&sb)));
    CHECK(SUCCEEDED(sb->Capture()) && SUCCEEDED(sb->Apply()));sb->Release();
    CHECK(dev->Release()==0);CHECK(f->Release()==0);FreeLibrary(m);
    std::puts("x86 RAM texture/surface/buffer/swapchain/stateblock OK");
}

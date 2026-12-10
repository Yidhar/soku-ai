"""Produce typed C++ SDK interface defaults; unsupported getters NEVER report success."""
from pathlib import Path
import re
import sys

sdk = Path(sys.argv[1]).read_text(encoding="latin-1")
out = []
noop = set(("Clear Present BeginScene EndScene TestCooperativeLevel EvictManagedResources "
            "BeginStateBlock Capture Apply AddDirtyRect SetAutoGenFilterType "
            "SetTransform MultiplyTransform SetViewport SetMaterial SetLight LightEnable "
            "SetClipPlane SetRenderState SetClipStatus SetTexture SetTextureStageState "
            "SetSamplerState SetPaletteEntries SetCurrentTexturePalette SetScissorRect "
            "SetSoftwareVertexProcessing SetNPatchMode SetVertexDeclaration SetFVF "
            "SetVertexShader SetPixelShader SetStreamSource SetStreamSourceFreq SetIndices "
            "SetVertexShaderConstantF SetVertexShaderConstantI SetVertexShaderConstantB "
            "SetPixelShaderConstantF SetPixelShaderConstantI SetPixelShaderConstantB "
            "SetRenderTarget SetDepthStencilSurface ColorFill StretchRect "
            "DrawPrimitive DrawIndexedPrimitive DrawPrimitiveUP DrawIndexedPrimitiveUP").split())
for suffix in ("9", "Device9", "Surface9", "Texture9", "VertexBuffer9", "IndexBuffer9",
               "StateBlock9", "SwapChain9", "VertexDeclaration9", "VertexShader9", "PixelShader9", "Effect"):
    typ = "IDirect3D" + suffix
    if suffix == "Effect":
        typ="ID3DXEffect"
        sdk=Path(sys.argv[3]).read_text(encoding="latin-1")
    body = re.search(r"DECLARE_INTERFACE_\(" + typ + r",\s*\w+\)\s*\{(.*?)\n\};", sdk, re.S)[1]
    out.append(f"struct Base{suffix} : Com<{typ}> {{")
    for ret, name, normal, args in re.findall(
        r"STDMETHOD(?:_\(\s*(\w+),\s*(\w+)\)|\(\s*(\w+)\))\s*\(THIS(_?[^)]*)\)\s*PURE;", body):
        name = name or normal
        if name in {"QueryInterface", "AddRef", "Release"}:
            continue
        ret = ret or "HRESULT"
        discard = suffix=="Effect" and (name.startswith("Set") or name in ("BeginPass","CommitChanges","EndPass","End","OnLostDevice","OnResetDevice","ValidateTechnique"))
        result = ("return;" if ret == "void" else "return D3D_OK;" if name in noop or discard
                  else "return E_NOTIMPL;" if ret == "HRESULT" else f"return {ret}{{}};")
        out.append(f"  {ret} STDMETHODCALLTYPE {name}({args.lstrip('_ ')}) override {{ {result} }}")
    out.append("};")
Path(sys.argv[2]).write_text("\n".join(out) + "\n", encoding="ascii")

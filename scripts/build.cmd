@echo off
setlocal
cd /d "%~dp0.."
call F:\vss\VC\Auxiliary\Build\vcvarsall.bat x64_x86 -vcvars_ver=14.44
if errorlevel 1 exit /b 1
set "CMAKE=F:\vss\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
set "NINJA=F:/vss/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe"
"%CMAKE%" -S cpp/soku_bridge -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_MAKE_PROGRAM="%NINJA%" -DCMAKE_CXX_COMPILER="F:/vss/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x86/cl.exe"
if errorlevel 1 exit /b 1
set "CLEAN="
if /I "%~1"=="--clean" set "CLEAN=--clean-first"
"%CMAKE%" --build build/native %CLEAN% --target soku_bridge wire_fixture null_fixture --parallel 4
if errorlevel 1 exit /b 1
dumpbin /headers build\native\wire_fixture.exe | findstr /i "machine magic"
dumpbin /headers build\native\soku_bridge.dll | findstr /i "machine magic"
dumpbin /exports build\native\soku_bridge.dll
dumpbin /headers build\native\soku_null.dll | findstr /i "machine magic"
dumpbin /exports build\native\soku_null.dll

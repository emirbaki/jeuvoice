@echo off
rem The full local gate: formatting, clippy, the plain tests, then the GPU checks
rem when the CUDA tools are on this machine. Each stage prints its name and the
rem script stops at the first failure with exit code 1.
setlocal enabledelayedexpansion

cd /d "%~dp0.."

echo [1/6] rustfmt check
call scripts\cargo.cmd fmt --all -- --check
if errorlevel 1 goto :fail

echo [2/6] clippy, default members, warnings are errors
call scripts\cargo.cmd clippy --all-targets -- -D warnings
if errorlevel 1 goto :fail

echo [3/6] plain tests, default members
call scripts\cargo.cmd test
if errorlevel 1 goto :fail

rem The GPU stages need cargo-oxide, CUDA 13, libclang and vcpkg libffi, the same
rem tools scripts\cargo.cmd oxide looks for. Without them the stage prints SKIP.
set "HAVE_CUDA=1"
where cargo-oxide.exe >nul 2>nul
if errorlevel 1 set "HAVE_CUDA="
if defined HAVE_CUDA if not defined CUDA_PATH (
    set "CUDA_FOUND="
    for /d %%d in ("%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13.*") do set "CUDA_FOUND=1"
    if not defined CUDA_FOUND set "HAVE_CUDA="
)
if defined HAVE_CUDA (
    set "CLANG_DIR=!LIBCLANG_PATH!"
    if not defined CLANG_DIR set "CLANG_DIR=%ProgramFiles%\LLVM\bin"
    if not exist "!CLANG_DIR!\libclang.dll" set "HAVE_CUDA="
)
if defined HAVE_CUDA (
    set "FFI_FOUND="
    for %%r in ("%JEUVOICE_VCPKG%" "%VCPKG_ROOT%" "C:\vcpkg" "D:\vcpkg" "%USERPROFILE%\vcpkg") do (
        if not defined FFI_FOUND if not "%%~r"=="" if exist "%%~r\installed\x64-windows\lib\ffi.lib" set "FFI_FOUND=1"
    )
    if not defined FFI_FOUND set "HAVE_CUDA="
)

echo [4/6] oxide build, jeuvoice-app with cuda-kernels
if not defined HAVE_CUDA (
    echo SKIP: the CUDA tools are not installed
) else (
    call scripts\cargo.cmd oxide build -- -p jeuvoice-app --features cuda-kernels
    if errorlevel 1 goto :fail
)

echo [5/6] oxide test, jeuvoice-gpu
if not defined HAVE_CUDA (
    echo SKIP: the CUDA tools are not installed
) else (
    call scripts\cargo.cmd oxide test -- -p jeuvoice-gpu
    if errorlevel 1 goto :fail
)

echo [6/6] oxide test, jeuvoice-whisper with cuda-kernels
if not defined HAVE_CUDA (
    echo SKIP: the CUDA tools are not installed
) else (
    call scripts\cargo.cmd oxide test -- -p jeuvoice-whisper --features cuda-kernels
    if errorlevel 1 goto :fail
)

echo All stages passed.
exit /b 0

:fail
echo FAILED: the stage above returned a non-zero exit code.
exit /b 1

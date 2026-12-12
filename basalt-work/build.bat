@echo off
REM ============================================================
REM  build.bat  --  build the merge workspace (our build dir)
REM  NOTE: keep this file pure ASCII. cmd reads it as GBK.
REM ============================================================
setlocal

set SRC=C:\merge\whitesea-work
set BUILD=C:\merge\build
set NINJA=C:\Users\15810\AppData\Local\Microsoft\WinGet\Links\ninja.exe
set VSVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat
set CUDA=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5

echo [1/3] loading MSVC environment
call "%VSVARS%" >nul 2>&1
if errorlevel 1 (
  echo   FAIL: vcvars64.bat did not run
  exit /b 1
)

echo [2/3] configuring cmake
if not exist "%BUILD%\build.ninja" (
  cmake -S "%SRC%" -B "%BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="%CUDA%\bin\nvcc.exe" -DCMAKE_MAKE_PROGRAM="%NINJA%" -DCMAKE_CUDA_ARCHITECTURES=120 -DWHITESEA_MODELS=deepseek41
  if errorlevel 1 (
    echo   FAIL: cmake configure failed
    exit /b 1
  )
) else (
  echo   already configured, skipping
)

echo [3/3] building
cmake --build "%BUILD%" --parallel
if errorlevel 1 (
  echo.
  echo   FAIL: build failed - read the errors above
  exit /b 1
)

echo.
echo   OK: output in %BUILD%
endlocal

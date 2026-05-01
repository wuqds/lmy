@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
title X光肺炎检测系统

echo ============================================
echo     基于深度学习的X光片肺炎检测系统
echo ============================================
echo.
echo 正在启动Web界面，请稍候...
echo.
echo 启动后浏览器会自动打开
echo 如果没有自动打开，请访问: http://localhost:8501
echo.
echo 按 Ctrl+C 可以停止服务
echo ============================================
echo.

cd /d "%~dp0"

set "VENV_DIR=.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "PIP_MIRROR_URL=https://pypi.tuna.tsinghua.edu.cn/simple"
set "PIP_MIRROR_HOST=pypi.tuna.tsinghua.edu.cn"

REM 检测 Python
set "BOOTSTRAP_PY="
where py >nul 2>nul
if !errorlevel! == 0 (
    py -3 -c "import sys" >nul 2>nul
    if !errorlevel! == 0 set "BOOTSTRAP_PY=py -3"
)
if not defined BOOTSTRAP_PY (
    where python >nul 2>nul
    if !errorlevel! == 0 (
        python -c "import sys" >nul 2>nul
        if !errorlevel! == 0 set "BOOTSTRAP_PY=python"
    )
)

if not defined BOOTSTRAP_PY (
    echo [错误] 未检测到 Python。
    echo 请先安装 Python 3.8+，并勾选"Add Python to PATH"。
    echo 下载地址: https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

REM 检查虚拟环境是否存在
if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import sys" >nul 2>nul
    if !errorlevel! == 0 (
        echo [信息] 检测到虚拟环境，使用: %VENV_PY%
        set "PY_EXE=%VENV_PY%"
        goto :check_deps
    ) else (
        echo [警告] 虚拟环境已损坏，将重新创建: %VENV_DIR%
        rmdir /s /q "%VENV_DIR%" >nul 2>nul
    )
)

REM 创建虚拟环境
echo.
echo [1/3] 创建本地虚拟环境: %VENV_DIR%
!BOOTSTRAP_PY! -m venv "%VENV_DIR%"
if !errorlevel! neq 0 (
    echo [错误] 创建虚拟环境失败，尝试使用系统 Python...
    set "PY_EXE=!BOOTSTRAP_PY!"
    goto :check_deps
)
set "PY_EXE=%VENV_PY%"

:check_deps
echo.
echo [2/3] 检查并安装依赖（首次启动可能较慢）

REM 检查 pip
"%PY_EXE%" -m pip --version >nul 2>nul
if !errorlevel! neq 0 (
    echo [提示] 正在初始化 pip...
    "%PY_EXE%" -m ensurepip --upgrade >nul 2>nul
)

"%PY_EXE%" -m pip --version >nul 2>nul
if !errorlevel! neq 0 (
    echo [提示] ensurepip 失败，尝试下载 get-pip.py...
    set "GETPIP_PATH=%TEMP%\get-pip.py"
    powershell -NoProfile -ExecutionPolicy Bypass -Command "try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri 'https://bootstrap.pypa.io/get-pip.py' -OutFile '%TEMP%\get-pip.py' } catch { exit 1 }" >nul 2>nul
    if !errorlevel! neq 0 (
        powershell -NoProfile -ExecutionPolicy Bypass -Command "try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri 'https://mirrors.aliyun.com/pypi/get-pip.py' -OutFile '%TEMP%\get-pip.py' } catch { exit 1 }" >nul 2>nul
    )
    if exist "%TEMP%\get-pip.py" (
        "%PY_EXE%" "%TEMP%\get-pip.py" --no-warn-script-location
    )
)

"%PY_EXE%" -m pip --version >nul 2>nul
if !errorlevel! neq 0 (
    echo [错误] pip 初始化失败。
    echo 请尝试重新安装 Python 或手动安装 pip。
    echo.
    pause
    exit /b 1
)

REM 升级 pip（静默，失败不影响）
"%PY_EXE%" -m pip install -q --upgrade pip -i "%PIP_MIRROR_URL%" --trusted-host "%PIP_MIRROR_HOST%" >nul 2>nul

REM 检查 PyTorch 是否已安装
"%PY_EXE%" -c "import torch" >nul 2>nul
if !errorlevel! neq 0 (
    echo [提示] 正在安装 PyTorch...
    
    REM 检测是否有 NVIDIA GPU
    set "CUDA_INSTALL_SUCCESS=0"
    where nvidia-smi >nul 2>nul
    if !errorlevel! == 0 (
        echo [提示] 检测到 NVIDIA GPU，尝试安装 CUDA 版 PyTorch...
        "%PY_EXE%" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 --trusted-host download.pytorch.org
        if !errorlevel! == 0 (
            set "CUDA_INSTALL_SUCCESS=1"
        ) else (
            echo [提示] CUDA 版安装失败，尝试国内镜像...
            "%PY_EXE%" -m pip install torch torchvision torchaudio -i "%PIP_MIRROR_URL%" --trusted-host "%PIP_MIRROR_HOST%"
            if !errorlevel! == 0 set "CUDA_INSTALL_SUCCESS=1"
        )
    )
    
    if "!CUDA_INSTALL_SUCCESS!" == "0" (
        echo [提示] 安装 CPU 版 PyTorch...
        "%PY_EXE%" -m pip install torch torchvision torchaudio -i "%PIP_MIRROR_URL%" --trusted-host "%PIP_MIRROR_HOST%"
    )
)

REM 安装其他依赖
if exist "requirements.txt" (
    echo [提示] 安装项目依赖...
    "%PY_EXE%" -m pip install -r requirements.txt -i "%PIP_MIRROR_URL%" --trusted-host "%PIP_MIRROR_HOST%"
    if !errorlevel! neq 0 (
        echo [警告] 部分依赖安装失败，尝试继续启动...
    )
) else (
    echo [警告] 未找到 requirements.txt，跳过依赖安装
)

REM 启动服务
echo.
echo [3/3] 启动 Web 服务（Streamlit）
echo.
"%PY_EXE%" -m streamlit run web/app.py --server.headless false
if !errorlevel! neq 0 (
    echo.
    echo [错误] 启动失败。
    echo 请尝试手动执行: "%PY_EXE%" -m streamlit run web/app.py
    echo.
)

pause

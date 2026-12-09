@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

title KTV 逐字扫色字幕流水线

rem ---------- 上传器：优先用项目自带的 bin\biliup.exe（biliup-rs） ----------
if exist "%~dp0bin\biliup.exe" set "BILIUP_BIN=%~dp0bin\biliup.exe"

rem ---------- 找 Python：虚拟环境 > 常见安装目录 > PATH ----------
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
if defined PY goto :check_py
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do if not defined PY if exist "%%~fD\python.exe" set "PY=%%~fD\python.exe"
for /d %%D in ("%ProgramFiles%\Python3*") do if not defined PY if exist "%%~fD\python.exe" set "PY=%%~fD\python.exe"
for /d %%D in ("C:\Python3*") do if not defined PY if exist "%%~fD\python.exe" set "PY=%%~fD\python.exe"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
    echo [错误] 没找到 python.exe。
    echo        请安装 Python 3.10+（python.org 安装包，勾选 Add python.exe to PATH），
    echo        装好后执行：python -m pip install -r requirements.txt
    goto :end
)

:check_py
"%PY%" --version >nul 2>nul
if errorlevel 1 (
    echo [错误] "%PY%" 跑不起来。
    echo        Windows 自带的 python.exe 常是应用商店占位符，请在
    echo        “设置 - 应用 - 高级应用设置 - 应用执行别名” 里关掉 python.exe / python3.exe，
    echo        或改用 python.org 的安装包装一遍。
    goto :end
)

rem ---------- 无参数：交互输入（歌名或视频路径） ----------
if "%~1"=="" (
    echo 直接回车 = 只跑自检（不联网、不调用模型）。
    echo.
    set "SONG="
    set /p SONG=请输入歌名，或粘贴视频文件路径: 
    if not defined SONG (
        echo [提示] 未输入内容，改为运行自检。
        "%PY%" ktv_pipeline.py --self-test
        goto :end
    )
    echo.
    echo [执行] %SONG%
    "%PY%" ktv_pipeline.py "%SONG%" --upload
    goto :end
)

rem ---------- 有参数：原样转发（第一个参数可歌名、视频路径或选项） ----------
set "ARG1=%~1"
if "%ARG1:~0,1%"=="-" goto :pass
if exist "%ARG1%" (
    echo [执行] 本地视频：%ARG1%
) else (
    echo [执行] 歌名：%ARG1%
)
echo [参数] %*
echo.
:pass
"%PY%" ktv_pipeline.py %*

:end
echo.
echo ============================================================
echo 产物位置：output\   成品 mp4 / 封面 jpg / work\ktv.ass / work\meta.json
echo 上传前请确认已执行过：biliup login
echo ============================================================
pause

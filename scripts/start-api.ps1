# kotaemon FastAPI 服务启动脚本
# 与 scripts/start.ps1 相同的环境变量设置；API 端口 8000，仅供本机访问。

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot

if (-not (Test-Path (Join-Path $Root '.venv\Scripts\python.exe'))) {
    Write-Error '.venv 不存在：请先按 README.md 安装依赖'
}

$env:PYTHONUTF8 = '1'
$env:HF_ENDPOINT = 'https://hf-mirror.com'
$env:FASTEMBED_CACHE_PATH = Join-Path $Root 'ktem_app_data\fastembed_cache'
$env:UV_CACHE_DIR = Join-Path $Root '.uv-cache'

Set-Location $Root
& (Join-Path $Root '.venv\Scripts\python.exe') -m uvicorn api.main:app --host 127.0.0.1 --port 8000

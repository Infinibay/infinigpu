#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Installs and registers the InfiniGPU Khronos Vulkan ICD driver on Windows guests.

.DESCRIPTION
    Copies infinigpu_vk_icd.dll and infinigpu_icd.json into %ProgramFiles%\InfiniGPU,
    registers the ICD manifest under HKLM:\SOFTWARE\Khronos\Vulkan\Drivers, configures
    the system-wide INFINIGPU_HOST environment variable, and optionally stages DXVK
    (DirectX 9/10/11 over Vulkan) and Mesa Zink (OpenGL over Vulkan).

.EXAMPLE
    .\install-infinigpu-windows.ps1 -HostAddress "10.0.0.1:9443" -InstallDxvk -InstallZink
#>

[CmdletBinding()]
param(
    [string]$HostAddress = "127.0.0.1:9443",
    [string]$Ticket = "",
    [string]$VmId = $env:COMPUTERNAME,
    [string]$InstallDir = (Join-Path $env:ProgramFiles "InfiniGPU"),
    [string]$DllSource = "",
    [string]$DxvkArchiveUrl = "https://github.com/doitsujin/dxvk/releases/latest/download/dxvk-2.4.tar.gz",
    [string]$Vkd3dArchiveUrl = "https://github.com/HansKristian-Work/vkd3d-proton/releases/latest/download/vkd3d-proton-2.13.tar.zst",
    [string]$ZinkArchiveUrl = "https://github.com/pal1000/mesa-dist-win/releases/latest/download/mesa3d-24.2.0-release-mingw.7z",
    [switch]$InstallDxvk,
    [switch]$InstallVkd3d,
    [switch]$InstallZink,
    [switch]$Uninstall
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VulkanDriversKey = "HKLM:\SOFTWARE\Khronos\Vulkan\Drivers"
$ManifestDest = Join-Path $InstallDir "infinigpu_icd.json"
$DllDest = Join-Path $InstallDir "infinigpu_vk_icd.dll"

if ($Uninstall) {
    Write-Host "[InfiniGPU] Uninstalling Windows Vulkan ICD..." -ForegroundColor Cyan
    if (Test-Path $VulkanDriversKey) {
        Remove-ItemProperty -Path $VulkanDriversKey -Name $ManifestDest -ErrorAction SilentlyContinue
    }
    [Environment]::SetEnvironmentVariable("INFINIGPU_HOST", $null, "Machine")
    [Environment]::SetEnvironmentVariable("INFINIGPU_TICKET", $null, "Machine")
    [Environment]::SetEnvironmentVariable("INFINIGPU_VM_ID", $null, "Machine")
    [Environment]::SetEnvironmentVariable("MESA_LOADER_DRIVER_OVERRIDE", $null, "Machine")
    [Environment]::SetEnvironmentVariable("GALLIUM_DRIVER", $null, "Machine")
    if (Test-Path $InstallDir) {
        Remove-Item -Path $InstallDir -Recurse -Force
    }
    Write-Host "[InfiniGPU] Uninstall complete." -ForegroundColor Green
    exit 0
}

# Locate infinigpu_vk_icd.dll if not explicitly specified
if ([string]::IsNullOrWhiteSpace($DllSource)) {
    $Candidates = @(
        (Join-Path $ScriptDir "infinigpu_vk_icd.dll"),
        (Join-Path $ScriptDir "..\..\target\x86_64-pc-windows-gnu\release\infinigpu_vk_icd.dll"),
        (Join-Path $ScriptDir "..\..\target\release\infinigpu_vk_icd.dll")
    )
    foreach ($Candidate in $Candidates) {
        if (Test-Path $Candidate) {
            $DllSource = (Resolve-Path $Candidate).Path
            break
        }
    }
}

if ([string]::IsNullOrWhiteSpace($DllSource) -or -not (Test-Path $DllSource)) {
    throw "infinigpu_vk_icd.dll not found. Cross-compile with 'cargo build --release --target x86_64-pc-windows-gnu -p infinigpu-vk-icd' or pass -DllSource."
}

$ManifestSource = Join-Path $ScriptDir "infinigpu_icd.json"
if (-not (Test-Path $ManifestSource)) {
    throw "infinigpu_icd.json not found at $ManifestSource"
}

Write-Host "[InfiniGPU] Creating install directory: $InstallDir" -ForegroundColor Cyan
New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null

Write-Host "[InfiniGPU] Copying infinigpu_vk_icd.dll and infinigpu_icd.json..." -ForegroundColor Cyan
Copy-Item -Path $DllSource -Destination $DllDest -Force
Copy-Item -Path $ManifestSource -Destination $ManifestDest -Force

Write-Host "[InfiniGPU] Registering Khronos Vulkan ICD in registry..." -ForegroundColor Cyan
if (-not (Test-Path $VulkanDriversKey)) {
    New-Item -Path $VulkanDriversKey -Force | Out-Null
}
# Khronos Vulkan Loader expects REG_DWORD = 0 to enable the ICD manifest.
New-ItemProperty -Path $VulkanDriversKey -Name $ManifestDest -Value 0 -PropertyType DWord -Force | Out-Null

Write-Host "[InfiniGPU] Setting Machine environment variables..." -ForegroundColor Cyan
[Environment]::SetEnvironmentVariable("INFINIGPU_HOST", $HostAddress, "Machine")
[Environment]::SetEnvironmentVariable("INFINIGPU_VM_ID", $VmId, "Machine")
if (-not [string]::IsNullOrWhiteSpace($Ticket)) {
    [Environment]::SetEnvironmentVariable("INFINIGPU_TICKET", $Ticket, "Machine")
}

# Install infinigpu-smi CLI and add InstallDir to Machine PATH
foreach ($SmiFile in @("infinigpu-smi.ps1", "infinigpu-smi.cmd")) {
    $Src = Join-Path $ScriptDir $SmiFile
    if (Test-Path $Src) {
        Copy-Item -Path $Src -Destination (Join-Path $InstallDir $SmiFile) -Force
    }
}
$MachinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
if ($MachinePath -and -not ($MachinePath.Split(';') -contains $InstallDir)) {
    [Environment]::SetEnvironmentVariable("Path", "$MachinePath;$InstallDir", "Machine")
}

# Brand VirtIO-GPU PCI adapter (VEN_1AF4&DEV_1050) as "Infinibay InfiniGPU" in Device Manager
Write-Host "[InfiniGPU] Applying Infinibay InfiniGPU branding to display adapter..." -ForegroundColor Cyan
try {
    Get-ChildItem -Path "HKLM:\SYSTEM\CurrentControlSet\Enum\PCI\VEN_1AF4&DEV_1050*" -ErrorAction SilentlyContinue | ForEach-Object {
        Get-ChildItem -Path $_.PSPath -ErrorAction SilentlyContinue | ForEach-Object {
            Set-ItemProperty -Path $_.PSPath -Name "FriendlyName" -Value "Infinibay InfiniGPU" -ErrorAction SilentlyContinue
        }
    }
} catch {
    Write-Warning "Could not update PCI FriendlyName (non-fatal): $_"
}

# Optional: DXVK for DirectX 9/10/11 over Vulkan
if ($InstallDxvk) {
    $DxvkDir = Join-Path $InstallDir "dxvk"
    New-Item -ItemType Directory -Path $DxvkDir -Force | Out-Null
    $LocalDxvk = Join-Path $ScriptDir "dxvk"
    if (Test-Path $LocalDxvk) {
        Write-Host "[InfiniGPU] Copying local DXVK binaries into $DxvkDir..." -ForegroundColor Cyan
        Copy-Item -Path (Join-Path $LocalDxvk "*") -Destination $DxvkDir -Recurse -Force
    } else {
        Write-Host "[InfiniGPU] Downloading DXVK archive ($DxvkArchiveUrl)..." -ForegroundColor Cyan
        $DxvkArchive = Join-Path $env:TEMP "infinigpu-dxvk.tar.gz"
        try {
            Invoke-WebRequest -Uri $DxvkArchiveUrl -OutFile $DxvkArchive -UseBasicParsing
            if (Get-Command tar.exe -ErrorAction SilentlyContinue) {
                & tar.exe -xzf $DxvkArchive -C $DxvkDir
            }
            Remove-Item -Path $DxvkArchive -Force -ErrorAction SilentlyContinue
        } catch {
            Write-Warning "Could not download DXVK automatically: $_. Place d3d9.dll, d3d10core.dll, d3d11.dll, and dxgi.dll into $DxvkDir or alongside your DirectX application."
        }
    }
    Write-Host "[InfiniGPU] DXVK staged at $DxvkDir (copy x64\d3d9.dll, d3d10core.dll, d3d11.dll, dxgi.dll next to DirectX 9/10/11 apps)." -ForegroundColor Green
}

# Optional: VKD3D-Proton for DirectX 12 over Vulkan
if ($InstallVkd3d) {
    $Vkd3dDir = Join-Path $InstallDir "vkd3d"
    New-Item -ItemType Directory -Path $Vkd3dDir -Force | Out-Null
    $LocalVkd3d = Join-Path $ScriptDir "vkd3d"
    if (Test-Path $LocalVkd3d) {
        Write-Host "[InfiniGPU] Copying local VKD3D-Proton binaries into $Vkd3dDir..." -ForegroundColor Cyan
        Copy-Item -Path (Join-Path $LocalVkd3d "*") -Destination $Vkd3dDir -Recurse -Force
    } else {
        Write-Host "[InfiniGPU] Staging VKD3D-Proton (DirectX 12 -> Vulkan) instructions at $Vkd3dDir..." -ForegroundColor Cyan
        @"
VKD3D-Proton (DirectX 12 over Vulkan) for InfiniGPU
===================================================
1. Download vkd3d-proton-*.tar.zst from:
   $Vkd3dArchiveUrl
2. Extract x64\d3d12.dll and x64\d3d12core.dll into:
   $Vkd3dDir
   (or directly alongside your DirectX 12 application executable).
"@ | Set-Content -Path (Join-Path $Vkd3dDir "README.txt") -Encoding UTF8
    }
    Write-Host "[InfiniGPU] VKD3D-Proton (DirectX 12) staged at $Vkd3dDir." -ForegroundColor Green
}

# Optional: Mesa Zink for OpenGL over Vulkan
if ($InstallZink) {
    $ZinkDir = Join-Path $InstallDir "zink"
    New-Item -ItemType Directory -Path $ZinkDir -Force | Out-Null
    $LocalZink = Join-Path $ScriptDir "zink"
    if (Test-Path $LocalZink) {
        Write-Host "[InfiniGPU] Copying local Mesa Zink binaries into $ZinkDir..." -ForegroundColor Cyan
        Copy-Item -Path (Join-Path $LocalZink "*") -Destination $ZinkDir -Recurse -Force
    } else {
        Write-Host "[InfiniGPU] Staging Mesa Zink instructions at $ZinkDir..." -ForegroundColor Cyan
        @"
Mesa Zink (OpenGL over Vulkan) for InfiniGPU
============================================
1. Download mesa3d-*-release-mingw.7z from:
   $ZinkArchiveUrl
2. Extract opengl32.dll and libgallium_wgl.dll (x64) into:
   $ZinkDir
   (or directly next to your OpenGL application executable).
3. Ensure MESA_LOADER_DRIVER_OVERRIDE=zink and GALLIUM_DRIVER=zink are set.
"@ | Set-Content -Path (Join-Path $ZinkDir "README.txt") -Encoding UTF8
    }
    [Environment]::SetEnvironmentVariable("MESA_LOADER_DRIVER_OVERRIDE", "zink", "Machine")
    [Environment]::SetEnvironmentVariable("GALLIUM_DRIVER", "zink", "Machine")
    Write-Host "[InfiniGPU] Mesa Zink environment configured (GALLIUM_DRIVER=zink, MESA_LOADER_DRIVER_OVERRIDE=zink)." -ForegroundColor Green
}

Write-Host ""
Write-Host "[InfiniGPU] Windows Vulkan ICD installed successfully!" -ForegroundColor Green
Write-Host "  ICD DLL      : $DllDest"
Write-Host "  ICD Manifest : $ManifestDest"
Write-Host "  Registry Key : $VulkanDriversKey -> $ManifestDest = 0 (DWORD)"
Write-Host "  INFINIGPU_HOST: $HostAddress"
Write-Host "  INFINIGPU_VM_ID: $VmId"
Write-Host ""
Write-Host "Restart open shells/apps so the new Machine environment variables take effect,"
Write-Host "then verify with: vulkaninfo --summary"

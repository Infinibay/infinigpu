#Requires -Version 5.1
#Requires -RunAsAdministrator
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string]$DllPath = "",

    [string]$InstallDir = "C:\Program Files\Infinibay\InfiniGPU",

    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DllName = "infinigpu_vk_icd.dll"
$ManifestName = "infinigpu_icd_windows.json"
$RegKey = "HKLM:\SOFTWARE\Khronos\Vulkan\Drivers"
$DestDll = Join-Path $InstallDir $DllName
$DestManifest = Join-Path $InstallDir $ManifestName

if ($Uninstall) {
    if (Test-Path $RegKey) {
        Remove-ItemProperty -Path $RegKey -Name $DestManifest -ErrorAction SilentlyContinue
    }
    Remove-Item -Path $DestManifest -Force -ErrorAction SilentlyContinue
    Remove-Item -Path $DestDll -Force -ErrorAction SilentlyContinue
    if ((Test-Path $InstallDir) -and -not (Get-ChildItem -Path $InstallDir -Force)) {
        Remove-Item -Path $InstallDir -Force -ErrorAction SilentlyContinue
    }
    Write-Host "Uninstalled InfiniGPU Vulkan ICD from $InstallDir."
    exit 0
}

if ([string]::IsNullOrWhiteSpace($DllPath)) {
    $DllPath = Join-Path $ScriptDir $DllName
}

$ManifestSrc = Join-Path $ScriptDir $ManifestName

if (-not (Test-Path -Path $DllPath -PathType Leaf)) {
    throw "ICD library not found at '$DllPath'. Pass -DllPath <path-to-$DllName>."
}

if (-not (Test-Path -Path $ManifestSrc -PathType Leaf)) {
    throw "ICD manifest not found at '$ManifestSrc'."
}

New-Item -Path $InstallDir -ItemType Directory -Force | Out-Null
Copy-Item -Path $DllPath -Destination $DestDll -Force

if ($DestDll -eq "C:\Program Files\Infinibay\InfiniGPU\infinigpu_vk_icd.dll") {
    Copy-Item -Path $ManifestSrc -Destination $DestManifest -Force
} else {
    $manifest = Get-Content -Path $ManifestSrc -Raw | ConvertFrom-Json
    $manifest.ICD.library_path = $DestDll
    $json = $manifest | ConvertTo-Json -Depth 4
    [System.IO.File]::WriteAllText($DestManifest, $json, [System.Text.UTF8Encoding]::new($false))
}

if (-not (Test-Path $RegKey)) {
    New-Item -Path $RegKey -Force | Out-Null
}
New-ItemProperty -Path $RegKey -Name $DestManifest -Value 0 -PropertyType DWord -Force | Out-Null

Write-Host "Installed $DestDll"
Write-Host "Installed $DestManifest"
Write-Host "Registered $DestManifest in $RegKey (DWORD = 0)"

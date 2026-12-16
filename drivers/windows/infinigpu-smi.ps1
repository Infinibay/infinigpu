<#
.SYNOPSIS
    infinigpu-smi — Live GPU & elastic VRAM telemetry CLI for InfiniGPU Windows guests.
#>
[CmdletBinding()]
param(
    [string]$Url = "",
    [switch]$Json,
    [double]$Watch = 0
)

function Get-DefaultGateway {
    try {
        $route = Get-NetRoute -DestinationPrefix "0.0.0.0/0" -ErrorAction SilentlyContinue |
            Sort-Object RouteMetric | Select-Object -First 1
        if ($route -and $route.NextHop) { return $route.NextHop }
    } catch {}
    return "127.0.0.1"
}

function Resolve-TelemetryUrl([string]$Explicit) {
    if (-not [string]::IsNullOrWhiteSpace($Explicit)) {
        $b = $Explicit.TrimEnd('/')
        if ($b.EndsWith('/telemetry')) { return $b } else { return "$b/telemetry" }
    }
    if (-not [string]::IsNullOrWhiteSpace($env:INFINIGPU_HOST_HTTP_URL)) {
        $b = $env:INFINIGPU_HOST_HTTP_URL.TrimEnd('/')
        if ($b.EndsWith('/telemetry')) { return $b } else { return "$b/telemetry" }
    }
    if (-not [string]::IsNullOrWhiteSpace($env:INFINIGPU_HOST)) {
        $h = ($env:INFINIGPU_HOST -split ':')[0]
        if ($h) { return "http://${h}:9444/telemetry" }
    }
    $gw = Get-DefaultGateway
    return "http://${gw}:9444/telemetry"
}

function Format-GiB([double]$mb) {
    return ("{0:N1} GiB" -f ($mb / 1024.0))
}

$endpoint = Resolve-TelemetryUrl $Url

while ($true) {
    try {
        $data = Invoke-RestMethod -Uri $endpoint -TimeoutSec 3 -UseBasicParsing
        if ($Json) {
            $data | ConvertTo-Json -Depth 6
        } else {
            if ($Watch -gt 0) { Clear-Host }
            Write-Host "+------------------------------------------------------------------------------+" -ForegroundColor Cyan
            Write-Host ("| InfiniGPU-SMI (Infinibay Shared GPU Telemetry)  {0,-28} |" -f $endpoint) -ForegroundColor Cyan
            Write-Host "+----+--------------------------+----------------------+-------+------+--------+" -ForegroundColor DarkGray
            Write-Host "| ID | GPU Model                | VRAM Used / Usable   | Util  | Temp | VMs    |"
            Write-Host "+----+--------------------------+----------------------+-------+------+--------+" -ForegroundColor DarkGray
            foreach ($g in $data.gpus) {
                $usable = if ($g.vram_usable_mb) { $g.vram_usable_mb } else { $g.vram_total_mb }
                $vram = "{0} / {1}" -f (Format-GiB $g.vram_used_mb), (Format-GiB $usable)
                $name = ([string]$g.name)
                if ($name.Length -gt 24) { $name = $name.Substring(0, 24) }
                Write-Host ("| {0,-2} | {1,-24} | {2,-20} | {3,4}% | {4,3}C | {5}/{6,-4} |" -f $g.gpu_index, $name, $vram, $g.utilization_pct, $g.temperature_c, $g.active_vms, $g.max_vms)
            }
            Write-Host "+----+--------------------------+----------------------+-------+------+--------+" -ForegroundColor DarkGray
            if ($data.active_sessions -and $data.active_sessions.Count -gt 0) {
                Write-Host "| Active Elastic VRAM Sessions:" -ForegroundColor Magenta
                foreach ($s in $data.active_sessions) {
                    Write-Host ("|   GPU {0} | vm={1} ({2}) VRAM cur={3} [min={4} .. max={5}]" -f $s.gpu_index, $s.vm_id, $s.client_kind, (Format-GiB $s.vram_current_mb), (Format-GiB $s.vram_min_mb), (Format-GiB $s.vram_max_mb))
                }
                Write-Host "+------------------------------------------------------------------------------+" -ForegroundColor DarkGray
            }
        }
    } catch {
        Write-Error "infinigpu-smi: failed to reach ${endpoint}: $_"
        if ($Watch -le 0) { exit 1 }
    }
    if ($Watch -le 0) { break }
    Start-Sleep -Seconds ([Math]::Max(0.5, $Watch))
}

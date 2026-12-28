param(
  [Parameter(Mandatory=$true)][long]$Hwnd,
  [Parameter(Mandatory=$true)][string]$OutDir,
  [Parameter(Mandatory=$true)][string]$Prefix,
  [switch]$Once,
  [int]$InitialDelay = 0,
  [int]$IntervalSeconds = 180,
  [int]$MaxShots = 24,
  [string]$StopFile = ''
)
# Genuine screen capture of the visible console/terminal window that launched a task.
# No drawing, text overlay, compositing, AI generation or post-processing is performed.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
if (-not ('PcbNativeCapture' -as [type])) {
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class PcbNativeCapture {
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int Left; public int Top; public int Right; public int Bottom; }
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT r);
  [DllImport("dwmapi.dll")] public static extern int DwmGetWindowAttribute(IntPtr hwnd, int attr, out RECT r, int size);
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
  [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr hWnd);
  [DllImport("user32.dll")] public static extern bool SetProcessDpiAwarenessContext(IntPtr value);
}
"@
}
try { [void][PcbNativeCapture]::SetProcessDpiAwarenessContext([IntPtr](-4)) } catch {}
[void][IO.Directory]::CreateDirectory($OutDir)
$log = Join-Path $OutDir '_capture.log'
$hwndPtr = [IntPtr]$Hwnd
function Write-CapLog([string]$msg) {
  $line = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + ' ' + $msg
  Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}
function Save-VisibleWindow([string]$phase) {
  try {
    $h = $hwndPtr
    if (-not [PcbNativeCapture]::IsWindowVisible($h)) { Write-CapLog "SKIP not-visible $phase hwnd=$Hwnd"; return $null }
    if ([PcbNativeCapture]::IsIconic($h)) { Write-CapLog "SKIP minimized $phase hwnd=$Hwnd"; return $null }
    $fg = [PcbNativeCapture]::GetForegroundWindow()
    if ($fg -ne $h) { Write-CapLog "SKIP not-foreground $phase hwnd=$Hwnd fg=$($fg.ToInt64())"; return $null }
    $rect = New-Object PcbNativeCapture+RECT
    if (-not [PcbNativeCapture]::GetWindowRect($h, [ref]$rect)) { Write-CapLog "SKIP GetWindowRect-failed $phase"; return $null }
    $dwmRect = New-Object PcbNativeCapture+RECT
    try {
      $hr = [PcbNativeCapture]::DwmGetWindowAttribute($h, 9, [ref]$dwmRect, 16)
      if ($hr -eq 0 -and ($dwmRect.Right - $dwmRect.Left) -gt 0 -and ($dwmRect.Bottom - $dwmRect.Top) -gt 0) { $rect = $dwmRect }
    } catch {}
    $w = $rect.Right - $rect.Left
    $ht = $rect.Bottom - $rect.Top
    if ($w -lt 320 -or $ht -lt 200) { Write-CapLog ("SKIP tiny-window " + $w + "x" + $ht + " " + $phase); return $null }
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
    $path = Join-Path $OutDir ("{0}_{1}_{2}.png" -f $Prefix, $phase, $stamp)
    $bmp = New-Object System.Drawing.Bitmap($w, $ht, [System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    try {
      $g.CopyFromScreen($rect.Left, $rect.Top, 0, 0, $bmp.Size, [System.Drawing.CopyPixelOperation]::SourceCopy)
    } finally { $g.Dispose() }
    $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    Write-CapLog "OK $phase hwnd=$Hwnd rect=$($rect.Left),$($rect.Top),$w,$ht file=$([IO.Path]::GetFileName($path))"
    return $path
  } catch {
    Write-CapLog ("ERROR $phase " + $_.Exception.Message)
    return $null
  }
}
if ($Once) {
  if ($InitialDelay -gt 0) { Start-Sleep -Seconds $InitialDelay }
  $p = Save-VisibleWindow 'capture'
  if ($p) { Write-Output $p }
  exit 0
}
if ($InitialDelay -gt 0) { Start-Sleep -Seconds $InitialDelay }
$n = 0
while ($n -lt $MaxShots) {
  if ($StopFile -and (Test-Path -LiteralPath $StopFile)) { break }
  $phase = ('progress-{0:D2}' -f ($n + 1))
  $p = Save-VisibleWindow $phase
  if ($p) { $n++ }
  $left = $IntervalSeconds
  while ($left -gt 0) {
    if ($StopFile -and (Test-Path -LiteralPath $StopFile)) { exit 0 }
    Start-Sleep -Seconds 1
    $left--
  }
}

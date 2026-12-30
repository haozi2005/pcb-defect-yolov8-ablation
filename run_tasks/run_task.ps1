param(
  [Parameter(Mandatory=$true)][string]$Task,
  [switch]$SelfTest
)
# PCB formal rerun launcher. One double-click = one task. Uses existing isolated pcb_venv.
# Original outputs are archived by task 00; no legacy metric is ever read into new results.
$ErrorActionPreference = 'Stop'
$TaskDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $TaskDir
$CourseRoot = Split-Path -Parent $ProjectRoot
$Tag = 'formal_20261228'
$Python = Join-Path $CourseRoot '06_环境搭建\pcb_venv\Scripts\python.exe'
$LogRoot = Join-Path $ProjectRoot ("logs\" + $Tag)
$LogDir = Join-Path $LogRoot 'logs'
$StatusDir = Join-Path $LogRoot 'status'
$ShotDir = Join-Path $LogRoot 'screenshots'
$CapScript = Join-Path $TaskDir 'capture_screen.ps1'
$script:Python = $Python
$script:Hwnd = [long]0
$script:StopFile = ''

function Ensure-Dir([string]$p) { if (-not (Test-Path -LiteralPath $p)) { New-Item -ItemType Directory -Path $p -Force | Out-Null } }
foreach ($d in @($LogRoot,$LogDir,$StatusDir,$ShotDir)) { Ensure-Dir $d }

$Runs = @('E0_base_group','E1_p2_group','E2_shapeiou_group','E3_p2_shapeiou_group','E4_base_random','E5_p2_shapeiou_s1')
$Meta = [ordered]@{
  '00_preflight'          = @{ Title='空闲检查、归档上次诊断产物、校验 pcb_venv'; Eta='约 10–30 秒'; Next='01_prepare_dataset' }
  '01_prepare_dataset'    = @{ Title='从原始 VOC_PCB 重新生成 YOLO 数据和统计（新数据）'; Eta='约 1–3 分钟'; Next='02_make_splits' }
  '02_make_splits'        = @{ Title='重新生成 group / random 两套划分'; Eta='约 2 分钟'; Next='03_train_E0' }
  '03_train_E0'           = @{ Title='正式训练 E0：YOLOv8n 基线 · group · seed=0'; Eta='约 1.9–2.5 小时'; Next='04_train_E1'; Run='E0_base_group'; Extra=@(); Seed='0' }
  '04_train_E1'           = @{ Title='正式训练 E1：+P2 检测层 · group · seed=0'; Eta='约 2–3 小时'; Next='05_train_E2'; Run='E1_p2_group'; Extra=@('--p2'); Seed='0' }
  '05_train_E2'           = @{ Title='正式训练 E2：+Shape-IoU · group · seed=0'; Eta='约 2–3 小时'; Next='06_train_E3'; Run='E2_shapeiou_group'; Extra=@('--shape-iou'); Seed='0' }
  '06_train_E3'           = @{ Title='正式训练 E3：+P2+Shape-IoU · group · seed=0'; Eta='约 2.5–3.5 小时'; Next='07_train_E4'; Run='E3_p2_shapeiou_group'; Extra=@('--p2','--shape-iou'); Seed='0' }
  '07_train_E4'           = @{ Title='正式训练 E4：YOLOv8n 基线 · random 对照 · seed=0'; Eta='约 1.6–2.5 小时'; Next='08_train_E5'; Run='E4_base_random'; Extra=@('--data','data/pcb/pcb_random.yaml'); Seed='0' }
  '08_train_E5'           = @{ Title='正式训练 E5：+P2+Shape-IoU · group · seed=1'; Eta='约 2.5–3.5 小时'; Next='09_eval_E0'; Run='E5_p2_shapeiou_s1'; Extra=@('--p2','--shape-iou'); Seed='1' }
  '08R_resume_E5'         = @{ Title='从 last.pt 原生断点续训 E5（保留优化器/EMA/scaler/epoch，继续剩余 epoch）'; Eta='约 1.3 小时（从第52个epoch后继续）'; Next='09_eval_E0'; Run='E5_p2_shapeiou_s1'; Extra=@(); Seed='1' }
  '09_eval_E0'            = @{ Title='测试集评估 E0（group test，1068 图）'; Eta='约 30–60 秒'; Next='10_eval_E1'; Run='E0_base_group'; Short='E0'; Extra=@() }
  '10_eval_E1'            = @{ Title='测试集评估 E1（group test）'; Eta='约 30–60 秒'; Next='11_eval_E2'; Run='E1_p2_group'; Short='E1'; Extra=@() }
  '11_eval_E2'            = @{ Title='测试集评估 E2（group test）'; Eta='约 30–60 秒'; Next='12_eval_E3'; Run='E2_shapeiou_group'; Short='E2'; Extra=@() }
  '12_eval_E3'            = @{ Title='测试集评估 E3（group test；同时保存 PR/混淆矩阵等曲线）'; Eta='约 1–2 分钟'; Next='13_eval_E4'; Run='E3_p2_shapeiou_group'; Short='E3'; Extra=@('--plots') }
  '13_eval_E4'            = @{ Title='测试集评估 E4（random test，必须使用 random yaml）'; Eta='约 30–60 秒'; Next='14_eval_E5'; Run='E4_base_random'; Short='E4'; Extra=@('--data','data/pcb/pcb_random.yaml') }
  '14_eval_E5'            = @{ Title='测试集评估 E5（group test）'; Eta='约 30–60 秒'; Next='15_benchmark'; Run='E5_p2_shapeiou_s1'; Short='E5'; Extra=@() }
  '15_benchmark'          = @{ Title='复杂度与推理速度：六组新 best.pt 的参数量/GFLOPs/延迟'; Eta='约 1–3 分钟'; Next='16_build_formal_assets'; Run='' }
  '16_build_formal_assets'= @{ Title='用本次新权重/新指标/新截图生成正式图表与结果清单（不改报告正文）'; Eta='约 2–4 分钟'; Next=''; Run='' }
}
if (-not $Meta.Contains($Task)) {
  Write-Host '[ERROR] 未知任务名。可用任务：' -ForegroundColor Red
  $Meta.Keys | ForEach-Object { Write-Host ('  ' + $_) }
  exit 2
}
$m = $Meta[$Task]
$script:TaskLog = Join-Path $LogDir ($Task + '.log')
# The resume launcher finishes the SAME formal task 08 and therefore updates its status file.
$script:StatusFile = if ($Task -eq '08R_resume_E5') { Join-Path $StatusDir '08_train_E5.json' } else { Join-Path $StatusDir ($Task + '.json') }
$script:StartedAt = (Get-Date).ToString('yyyy-MM-ddTHH:mm:ssK')
$script:Stopwatch = [Diagnostics.Stopwatch]::StartNew()

# Idempotence: a genuinely completed task is never silently overwritten by another click.
if (Test-Path -LiteralPath $script:StatusFile) {
  try {
    $prev = Get-Content -LiteralPath $script:StatusFile -Raw -Encoding UTF8 | ConvertFrom-Json
    # 02_make_splits is intentionally manually repeatable (e.g. to record a clean successful run).
    # All other completed tasks keep strict protection against accidental overwrite.
    if ($prev.state -eq 'completed' -and $Task -ne '02_make_splits') {
      Write-Host ''
      Write-Host ('[已完成] ' + $Task + ' 已于 ' + $prev.finished_at + ' 成功完成，本次不会覆盖或重复运行。') -ForegroundColor Green
      if ($m.Next) { Write-Host ('下一步：请双击 ' + $m.Next + '.cmd') -ForegroundColor Cyan }
      exit 0
    }
  } catch {}
}

function Get-FgHwnd {
  try {
    if (-not ('PcbTaskWindowProbe' -as [type])) {
      Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; public static class PcbTaskWindowProbe { [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow(); }'
    }
    return [PcbTaskWindowProbe]::GetForegroundWindow().ToInt64()
  } catch { return 0 }
}
$script:Hwnd = Get-FgHwnd

function Take-Shot([string]$label) {
  if ($script:Hwnd -le 0) { return }
  try { & $CapScript -Hwnd $script:Hwnd -OutDir $ShotDir -Prefix ($Task + '_' + $label) -Once | Out-Null } catch { Write-Host ('[warn] 截图未成功：' + $_.Exception.Message) -ForegroundColor Yellow }
}
function Start-CaptureJob([int]$initial,[int]$interval,[int]$max) {
  if ($script:Hwnd -le 0) { return $null }
  $script:StopFile = Join-Path $ShotDir ('_' + $Tag + '_' + $Task + '.stop')
  if (Test-Path -LiteralPath $script:StopFile) { Remove-Item -LiteralPath $script:StopFile -Force }
  return (Start-Job -ScriptBlock {
    param($cap,$h,$out,$prefix,$stop,$ini,$intv,$mx)
    & $cap -Hwnd $h -OutDir $out -Prefix $prefix -InitialDelay $ini -IntervalSeconds $intv -MaxShots $mx -StopFile $stop
  } -ArgumentList @($CapScript,$script:Hwnd,$ShotDir,($Task + '_periodic'),$script:StopFile,$initial,$interval,$max))
}
function Stop-CaptureJob($job) {
  if (-not $job) { return }
  try { if ($script:StopFile) { [IO.File]::WriteAllText($script:StopFile,'stop') } } catch {}
  try { Wait-Job -Job $job -Timeout 15 | Out-Null } catch {}
  try { Remove-Job -Job $job -Force -ErrorAction SilentlyContinue } catch {}
}
function Write-Status([string]$state,[hashtable]$info=@{}) {
  $o = [ordered]@{
    tag = $Tag; task = $Task; state = $state; started_at = $script:StartedAt
    updated_at = (Get-Date).ToString('yyyy-MM-ddTHH:mm:ssK')
    duration_seconds = [math]::Round($script:Stopwatch.Elapsed.TotalSeconds,1)
    python = $script:Python; project_root = $ProjectRoot
  }
  foreach ($k in $info.Keys) { $o[$k] = $info[$k] }
  if ($state -eq 'completed') { $o['finished_at'] = (Get-Date).ToString('yyyy-MM-ddTHH:mm:ssK') }
  $o | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $script:StatusFile -Encoding UTF8
}
function Get-Status([string]$id) {
  $p = Join-Path $StatusDir ($id + '.json')
  if (-not (Test-Path -LiteralPath $p)) { return $null }
  try { return (Get-Content -LiteralPath $p -Raw -Encoding UTF8 | ConvertFrom-Json) } catch { return $null }
}
function Require-Done([string]$id) {
  $s = Get-Status $id
  if (-not $s -or $s.state -ne 'completed') { throw ('前置任务 ' + $id + ' 尚未完成。请按顺序先双击 ' + $id + '.cmd') }
}
function Move-Quarantine([string]$path,[string]$label) {
  if (-not (Test-Path -LiteralPath $path)) { return }
  $qroot = Join-Path $ProjectRoot 'runs\_incomplete_attempts'
  Ensure-Dir $qroot
  $dest = Join-Path $qroot ($label + '_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
  Move-Item -LiteralPath $path -Destination $dest
  Write-Host ('[提示] 上次未完成任务的部分产物已移到：' + $dest) -ForegroundColor Yellow
}
function Run-PythonLogged([string[]]$ArgList,[string]$LogPath) {
  Write-Host ('[CMD] "' + $script:Python + '" ' + ($ArgList -join ' ')) -ForegroundColor DarkGray
  $old = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  $global:LASTEXITCODE = 0
  try {
    & $script:Python @ArgList 2>&1 | Tee-Object -FilePath $LogPath | ForEach-Object { Write-Host $_ }
    $rc = $LASTEXITCODE
  } finally { $ErrorActionPreference = $old }
  if ($null -eq $rc) { $rc = 1 }
  return [int]$rc
}
function Read-JsonFile([string]$p) { return (Get-Content -LiteralPath $p -Raw -Encoding UTF8 | ConvertFrom-Json) }

if ($SelfTest) {
  $script:Hwnd = Get-FgHwnd
  Write-Host ('[selftest] hwnd=' + $script:Hwnd + ' python_exists=' + (Test-Path -LiteralPath $Python))
  $sd = Join-Path $LogRoot '_selftest_screens'
  if (Test-Path -LiteralPath $sd) { Remove-Item -LiteralPath $sd -Recurse -Force }
  & $CapScript -Hwnd $script:Hwnd -OutDir $sd -Prefix '_engine_selftest' -Once | Out-Null
  $shots = @(Get-ChildItem -LiteralPath $sd -Filter '*.png')
  Write-Host ('[selftest] captured=' + $shots.Count + ' dir=' + $sd)
  if ($shots.Count -lt 1) { exit 1 }
  $rc = Run-PythonLogged @((Join-Path $ProjectRoot 'code\env_report.py')) (Join-Path $LogRoot '_selftest_env.log')
  Write-Host ('[selftest] env_report_rc=' + $rc)
  if ($rc -ne 0) { exit 1 }
  exit 0
}

Write-Host ''
Write-Host '========================================================================' -ForegroundColor Cyan
Write-Host ('  PCB 正式重跑  |  ' + $Task) -ForegroundColor Cyan
Write-Host ('  ' + $m.Title) -ForegroundColor White
Write-Host ('  预计耗时：' + $m.Eta + '   |   日志标记：' + $Tag) -ForegroundColor Gray
Write-Host '========================================================================' -ForegroundColor Cyan
if (Test-Path -LiteralPath $script:TaskLog) {
  try { Move-Item -LiteralPath $script:TaskLog -Destination (Join-Path $LogDir ($Task + '.prev_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.log')) -Force } catch {}
}
$script:PeriodicJob = $null
$script:Extra = @{}
$script:ExitCode = 0
# Keep the machine awake while a visible task is actually running; restored on both success and failure.
try {
  if (-not ('PcbTaskPower' -as [type])) { Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; public static class PcbTaskPower { [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags); }' }
  [void][PcbTaskPower]::SetThreadExecutionState([uint32]2147483649)
} catch {}
Write-Status 'running' @{ title=$m.Title }

try {
  if (-not (Test-Path -LiteralPath $Python)) { throw ('找不到 pcb_venv 解释器：' + $Python) }
  Push-Location -LiteralPath $ProjectRoot
  try {
    $env:PYTHONIOENCODING = 'utf-8'
    $env:PYTHONUTF8 = '1'
    $env:PYTHONUNBUFFERED = '1'
    Take-Shot 'start'

    if ($Task -eq '00_preflight') {
      $init = Join-Path $LogRoot '.initialized'
      if (-not (Test-Path -LiteralPath $init)) {
        $archive = Join-Path $CourseRoot ('09_归档\previous_diagnostics_before_formal_' + $Tag)
        if (Test-Path -LiteralPath $archive) { $archive = $archive + '_' + (Get-Date -Format 'yyyyMMdd_HHmmss') }
        New-Item -ItemType Directory -Path $archive -Force | Out-Null
        Ensure-Dir (Join-Path $archive 'data')
        $moves = @(
          @{ Src=(Join-Path $ProjectRoot 'data\pcb'); Dst=(Join-Path $archive 'data\pcb'); Label='旧/诊断数据 data\pcb' },
          @{ Src=(Join-Path $ProjectRoot 'runs'); Dst=(Join-Path $archive 'runs'); Label='旧/诊断 runs' },
          @{ Src=(Join-Path $ProjectRoot 'results'); Dst=(Join-Path $archive 'results'); Label='旧/诊断 results' },
          @{ Src=(Join-Path $ProjectRoot 'figures'); Dst=(Join-Path $archive 'figures'); Label='旧/诊断 figures' }
        )
        foreach ($mv in $moves) {
          if (Test-Path -LiteralPath $mv.Src) {
            Move-Item -LiteralPath $mv.Src -Destination $mv.Dst
            Write-Host ('[归档] ' + $mv.Label + ' -> ' + $mv.Dst) -ForegroundColor Yellow
          }
        }
        $marker = [ordered]@{ initialized_at=(Get-Date).ToString('yyyy-MM-ddTHH:mm:ssK'); tag=$Tag; archived_previous_to=$archive; interpreter=$Python } | ConvertTo-Json -Depth 5
        Set-Content -LiteralPath $init -Value $marker -Encoding UTF8
        $script:Extra['archived_previous_to'] = $archive
      } else {
        Write-Host '[00] 先前初始化标记已存在；保留日志和现有正式产物，不再次归档。' -ForegroundColor Yellow
      }
      Write-Host ''
      Write-Host '[1/3] 检查 pcb_venv 的 Python / PyTorch / CUDA / Ultralytics ...' -ForegroundColor Cyan
      $rc = Run-PythonLogged @('code\env_report.py') (Join-Path $LogDir '00_env_report.log')
      if ($rc -ne 0) { throw ('env_report.py 退出码 ' + $rc) }
      Write-Host ''
      Write-Host '[2/3] 数值校验 Shape-IoU 与官方实现 ...' -ForegroundColor Cyan
      $rc = Run-PythonLogged @('code\verify_shapeiou.py') (Join-Path $LogDir '00_verify_shapeiou.log')
      if ($rc -ne 0) { throw ('verify_shapeiou.py 退出码 ' + $rc) }
      Write-Host ''
      Write-Host '[3/3] 空闲资源检查（仅报告，不修改正式参数）' -ForegroundColor Cyan
      try {
        $os = Get-CimInstance Win32_OperatingSystem
        $freeRamGB = [math]::Round($os.FreePhysicalMemory / 1024.0 / 1024.0, 2)
        $freeDiskGB = [math]::Round((Get-PSDrive -Name D).Free / 1GB, 2)
        Write-Host ('  可用物理内存约 ' + $freeRamGB + ' GB；D: 可用 ' + $freeDiskGB + ' GB') -ForegroundColor White
        if ($freeDiskGB -lt 15) { Write-Host '  [警告] 磁盘剩余不足 15 GB，建议清理空间。' -ForegroundColor Yellow }
        if ($freeRamGB -lt 4) { Write-Host '  [警告] 当前可用物理内存低于 4 GB。正式训练请关闭占用内存的程序/游戏后运行；不要改 batch=16、workers=2。' -ForegroundColor Yellow }
        $gpuTxt = & nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1
        if ($LASTEXITCODE -eq 0) { Write-Host ('  GPU: ' + ($gpuTxt -join ' | ')) } else { Write-Host '  [警告] nvidia-smi 未返回状态。' -ForegroundColor Yellow }
        $busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'train_yolo\.py|eval_test\.py|benchmark\.py' }
        if ($busy) { Write-Host ('  [警告] 检测到正在运行的实验 Python 进程 PID=' + (($busy | ForEach-Object { $_.ProcessId }) -join ',')) -ForegroundColor Yellow }
      } catch { Write-Host ('  [warn] 资源检查: ' + $_.Exception.Message) -ForegroundColor Yellow }
      $script:Extra['env_report_log'] = (Join-Path $LogDir '00_env_report.log')
      $script:Extra['verify_shapeiou_log'] = (Join-Path $LogDir '00_verify_shapeiou.log')
    }
    elseif ($Task -eq '01_prepare_dataset') {
      Require-Done '00_preflight'
      $dp = Join-Path $ProjectRoot 'data\pcb'
      Move-Quarantine $dp 'data_pcb_partial'
      Write-Host '[01] 只用原始 VOC_PCB 在新目录中重新转换，不使用上次 data/pcb ...' -ForegroundColor Yellow
      $rc = Run-PythonLogged @('code\prepare_dataset.py') $script:TaskLog
      if ($rc -ne 0) { throw ('prepare_dataset.py 退出码 ' + $rc) }
      $sumPath = Join-Path $ProjectRoot 'data\pcb\prepare_summary.json'
      if (-not (Test-Path -LiteralPath $sumPath)) { throw '未找到 prepare_summary.json' }
      $nlab = @(Get-ChildItem -LiteralPath (Join-Path $ProjectRoot 'data\pcb\labels') -Filter '*.txt').Count
      $nimg = @(Get-ChildItem -LiteralPath (Join-Path $ProjectRoot 'data\pcb\images') -Filter '*.jpg').Count
      if ($nlab -ne 10668 -or $nimg -ne 10668) { throw ('新数据数量异常：images=' + $nimg + ' labels=' + $nlab) }
      $script:Extra['artifact'] = $sumPath
      $script:Extra['images'] = $nimg; $script:Extra['labels'] = $nlab
    }
    elseif ($Task -eq '02_make_splits') {
      Require-Done '01_prepare_dataset'
      $dataDir = Join-Path $ProjectRoot 'data\pcb'
      $splitsDir = Join-Path $dataDir 'splits'
      # 02 is deliberately repeatable on every double-click. A completed splits directory is NOT a failed
      # residue: keep it in place, regenerate the same deterministic files in place, and overwrite by name.
      if (Test-Path -LiteralPath $splitsDir) {
        $existingSplitFiles = @(Get-ChildItem -LiteralPath $splitsDir -Force)
        if ($existingSplitFiles.Count -gt 0) {
          Write-Host '[02] 检测到已有划分文件：本次是手动重复运行，将使用新 data/pcb 原地重算并覆盖同名输出，不移动、不删除现有目录。' -ForegroundColor Yellow
        }
      }
      Ensure-Dir $splitsDir
      # Remove only the two YAML roots that make_splits regenerates; txt/summary are overwritten by the script.
      foreach ($n in @('pcb_group.yaml','pcb_random.yaml')) { $p=Join-Path $dataDir $n; if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force } }
      Write-Host '[02] 从新生成的数据重新计算 group 与 random 划分（约 1–2 分钟）...' -ForegroundColor Yellow
      $script:PeriodicJob = Start-CaptureJob 35 45 8
      $rc = Run-PythonLogged @('code\make_splits.py') $script:TaskLog
      Stop-CaptureJob $script:PeriodicJob; $script:PeriodicJob = $null
      if ($rc -ne 0) { throw ('make_splits.py 退出码 ' + $rc) }
      foreach ($n in @('pcb_group.yaml','pcb_random.yaml','splits\split_summary.json','splits\group_assignments.txt','splits\group_test.txt','splits\random_test.txt')) {
        $p=Join-Path $dataDir $n; if (-not (Test-Path -LiteralPath $p)) { throw ('split 产物缺失：' + $p) }
      }
      $script:Extra['artifact'] = (Join-Path $dataDir 'splits\split_summary.json')
    }
    elseif ($Task -eq '08R_resume_E5') {
      Require-Done '02_make_splits'
      $run = 'E5_p2_shapeiou_s1'
      $runDir = Join-Path $ProjectRoot ('runs\' + $run)
      $resumeRel = 'runs\' + $run + '\weights\last.pt'
      $resumeAbs = Join-Path $runDir 'weights\last.pt'
      $best = Join-Path $runDir 'weights\best.pt'
      $csv = Join-Path $runDir 'results.csv'
      $argsYaml = Join-Path $runDir 'args.yaml'
      foreach ($p in @($resumeAbs,$best,$csv,$argsYaml)) { if (-not (Test-Path -LiteralPath $p)) { throw ('续训所需文件缺失：' + $p) } }
      $preLines = @(Get-Content -LiteralPath $csv | Where-Object { $_.Trim() -ne '' })
      $preEpochs = $preLines.Count - 1
      if ($preEpochs -ge 100) { throw ('E5 的 results.csv 已完成 ' + $preEpochs + ' 个 epoch；无需续训。') }
      $histPath = Join-Path $runDir 'pause_history.json'
      $priorCsv = 0.0; $origStart = $script:StartedAt
      if (Test-Path -LiteralPath $histPath) {
        $histObj = Get-Content -LiteralPath $histPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $priorCsv = [double]$histObj.prior_segment_elapsed_seconds_for_final_total
        if ($histObj.paused_segments -and $histObj.paused_segments[0].started_at) { $origStart = [string]$histObj.paused_segments[0].started_at }
      }
      Write-Host ('[断点续训] run=' + $run + '；已有 epoch=' + $preEpochs + '；从 checkpoint 内 epoch/优化器/EMA/scaler/best_fitness 原生恢复，不重新初始化权重。') -ForegroundColor Yellow
      Write-Host '[提示] 不要点 08_train_E5.cmd（那是从头训练，会检测到 paused 并拒绝）；请保持本窗口可见并留在前台，直到100 epoch与最终验证结束。' -ForegroundColor Yellow
      Write-Host ''
      $argsList = @('code\train_yolo.py','--run',$run,'--p2','--shape-iou','--seed','1','--resume-from',$resumeRel)
      $script:PeriodicJob = Start-CaptureJob 25 300 30
      $rc = Run-PythonLogged $argsList $script:TaskLog
      Stop-CaptureJob $script:PeriodicJob; $script:PeriodicJob = $null
      if ($rc -ne 0) { throw ('续训进程非零退出：' + $rc + '（可再次双击 08R_resume_E5.cmd，从最新 last.pt 继续）') }
      $last = $resumeAbs
      foreach ($p in @($best,$last,$csv)) { if (-not (Test-Path -LiteralPath $p)) { throw ('续训完成但产物缺失：' + $p) } }
      $lines = @(Get-Content -LiteralPath $csv | Where-Object { $_.Trim() -ne '' })
      $rowData = @($lines | Select-Object -Skip 1)
      if ($rowData.Count -ne 100) { throw ('续训后 results.csv 应有100行epoch记录，实际 ' + $rowData.Count + ' 行；请检查日志。') }
      $epochSeen = @(); foreach ($ln in $rowData) { $epochSeen += [int]($ln.Split(',')[0]) }
      $expected = 1..100
      if (($epochSeen -join ',') -ne ($expected -join ',')) { throw '续训后 results.csv 的 epoch 序列不是严格的 1..100；请保留现场并检查。' }
      $header = $lines[0].Split(','); $lastRow = $rowData[-1].Split(',')
      $i50 = [Array]::IndexOf($header,'metrics/mAP50(B)'); $i95 = [Array]::IndexOf($header,'metrics/mAP50-95(B)')
      $segCsv = [double]$lastRow[1]
      $script:Extra['run'] = $run
      $script:Extra['epoch_rows'] = 100
      $script:Extra['best_pt'] = $best
      $script:Extra['resumed_from_epochs'] = $preEpochs
      $script:Extra['resume_started_at'] = $script:StartedAt
      $script:Extra['original_started_at'] = $origStart
      $script:Extra['csv_elapsed_before_pause_seconds'] = $priorCsv
      $script:Extra['csv_elapsed_after_resume_seconds'] = $segCsv
      $script:Extra['training_total_csv_seconds'] = [math]::Round($priorCsv + $segCsv,2)
      $script:Extra['last_epoch_mAP50'] = if ($i50 -ge 0) { [double]($lastRow[$i50]) } else { $null }
      $script:Extra['last_epoch_mAP50_95'] = if ($i95 -ge 0) { [double]($lastRow[$i95]) } else { $null }
    }
    elseif ($Task -match '^0[3-8]_train_E[0-5]$') {
      Require-Done '02_make_splits'
      if ($Task -eq '08_train_E5') {
        $e5state = Get-Status '08_train_E5'
        if ($e5state -and $e5state.state -eq 'paused') { throw 'E5 当前处于暂停状态，已有进度和最佳权重已保存。请双击 08R_resume_E5.cmd 续训，不要再次运行08从头开始。' }
      }
      $run = $m.Run
      $runsDir = Join-Path $ProjectRoot 'runs'
      $runDir = Join-Path $runsDir $run
      if (Test-Path -LiteralPath $runDir) { Move-Quarantine $runDir ('train_' + $run) }
      $best = Join-Path $runDir 'weights\best.pt'
      if (Test-Path -LiteralPath $best) { throw ('拒绝覆盖已有权重：' + $best) }
      $argsList = @('code\train_yolo.py','--run',$run,'--epochs','100','--imgsz','640','--batch','16','--workers','2','--lr0','0.01','--lrf','0.01','--momentum','0.937','--weight-decay','0.0005','--warmup-epochs','3','--close-mosaic','10','--seed',$m.Seed,'--device','0')
      foreach ($e in $m.Extra) { $argsList += $e }
      Write-Host ('[正式配置] run=' + $run + ' | epochs=100 imgsz=640 batch=16 workers=2 seed=' + $m.Seed + ' | extras=' + ($m.Extra -join ' ')) -ForegroundColor Yellow
      Write-Host '[提示] 训练期间请让本窗口保持可见、在前台且不要最小化；约每 5 分钟自动截取一张真实窗口图。' -ForegroundColor Yellow
      Write-Host '[提示] 不要关闭窗口，不要同时启动另一组训练。可查看 runs\<run>\results.csv 的 epoch 进度。' -ForegroundColor Yellow
      Write-Host ''
      $script:PeriodicJob = Start-CaptureJob 25 300 40
      $rc = Run-PythonLogged $argsList $script:TaskLog
      Stop-CaptureJob $script:PeriodicJob; $script:PeriodicJob = $null
      if ($rc -ne 0) { throw ('训练进程非零退出：' + $rc + '（日志见 ' + $script:TaskLog + '）') }
      $last = Join-Path $runDir 'weights\last.pt'
      $csv = Join-Path $runDir 'results.csv'
      $argsYaml = Join-Path $runDir 'args.yaml'
      foreach ($p in @($best,$last,$csv,$argsYaml)) { if (-not (Test-Path -LiteralPath $p)) { throw ('训练完成标记存在但产物缺失：' + $p) } }
      $lines = @(Get-Content -LiteralPath $csv | Where-Object { $_.Trim() -ne '' })
      if ($lines.Count -lt 101) { throw ('results.csv 只有 ' + $lines.Count + ' 行，未达到 100 个 epoch 的预期。') }
      $header = $lines[0].Split(',')
      $lastRow = $lines[-1].Split(',')
      $i50 = [Array]::IndexOf($header,'metrics/mAP50(B)'); $i95 = [Array]::IndexOf($header,'metrics/mAP50-95(B)')
      $script:Extra['run'] = $run
      $script:Extra['epoch_rows'] = $lines.Count - 1
      $script:Extra['best_pt'] = $best
      $script:Extra['last_epoch_mAP50'] = if ($i50 -ge 0) { [double]($lastRow[$i50]) } else { $null }
      $script:Extra['last_epoch_mAP50_95'] = if ($i95 -ge 0) { [double]($lastRow[$i95]) } else { $null }
    }
    elseif ($Task -match '^[0-9][0-9]_eval_E[0-5]$') {
      $run = $m.Run; $short = $m.Short
      $trainTask = @{ 'E0'='03_train_E0'; 'E1'='04_train_E1'; 'E2'='05_train_E2'; 'E3'='06_train_E3'; 'E4'='07_train_E4'; 'E5'='08_train_E5' }[$short]
      Require-Done '02_make_splits'; Require-Done $trainTask
      $w = Join-Path $ProjectRoot ('runs\' + $run + '\weights\best.pt')
      if (-not (Test-Path -LiteralPath $w)) { throw ('找不到本次训练的权重：' + $w) }
      $outRel = 'results\' + $run + '_test.json'
      $outAbs = Join-Path $ProjectRoot $outRel
      if (Test-Path -LiteralPath $outAbs) { Move-Quarantine $outAbs ('eval_' + $run) }
      $evalName = $Tag + '_' + $short + '_test'
      $argsList = @('code\eval_test.py','--weights',('runs\' + $run + '\weights\best.pt'),'--out',$outRel,'--name',$evalName,'--split','test','--imgsz','640','--batch','16','--device','0','--workers','0')
      foreach ($e in $m.Extra) { $argsList += $e }
      $script:PeriodicJob = Start-CaptureJob 15 25 10
      $rc = Run-PythonLogged $argsList $script:TaskLog
      Stop-CaptureJob $script:PeriodicJob; $script:PeriodicJob = $null
      if ($rc -ne 0) { throw ('eval_test.py 退出码 ' + $rc) }
      if (-not (Test-Path -LiteralPath $outAbs)) { throw ('评估 JSON 缺失：' + $outAbs) }
      $j = Read-JsonFile $outAbs
      foreach ($k in @('mAP50','mAP50_95','mp','mr','per_class','confusion_matrix')) { if ($j.PSObject.Properties.Name -notcontains $k) { throw ('评估 JSON 缺少字段 ' + $k) } }
      $script:Extra['run'] = $run; $script:Extra['artifact'] = $outAbs; $script:Extra['mAP50'] = [double]$j.mAP50; $script:Extra['mAP50_95'] = [double]$j.mAP50_95; $script:Extra['mp'] = [double]$j.mp; $script:Extra['mr'] = [double]$j.mr
      if ($short -eq 'E3') { $script:Extra['plots_dir'] = (Join-Path $ProjectRoot ('results\val_runs\' + $evalName)) }
    }
    elseif ($Task -eq '15_benchmark') {
      for ($i=0; $i -lt 6; $i++) {
        $tk = @('03_train_E0','04_train_E1','05_train_E2','06_train_E3','07_train_E4','08_train_E5')[$i]
        Require-Done $tk
        $w=Join-Path $ProjectRoot ('runs\' + $Runs[$i] + '\weights\best.pt'); if (-not (Test-Path -LiteralPath $w)) { throw ('缺少本次正式权重：' + $w) }
      }
      $bj = Join-Path $ProjectRoot 'results\benchmark.json'
      if (Test-Path -LiteralPath $bj) { Move-Quarantine $bj 'benchmark_partial' }
      $script:PeriodicJob = Start-CaptureJob 15 30 12
      $rc = Run-PythonLogged @('code\benchmark.py','--device','0','--imgsz','640','--limit','200') $script:TaskLog
      Stop-CaptureJob $script:PeriodicJob; $script:PeriodicJob = $null
      if ($rc -ne 0) { throw ('benchmark.py 退出码 ' + $rc) }
      if (-not (Test-Path -LiteralPath $bj)) { throw 'benchmark.json 缺失' }
      $b = Read-JsonFile $bj
      foreach ($r in $Runs) { if ($b.PSObject.Properties.Name -notcontains $r) { throw ('benchmark 缺少 run：' + $r + '（是否出现 SKIP missing？）') } }
      $script:Extra['artifact'] = $bj
    }
    elseif ($Task -eq '16_build_formal_assets') {
      for ($i=0; $i -lt 6; $i++) { Require-Done @('03_train_E0','04_train_E1','05_train_E2','06_train_E3','07_train_E4','08_train_E5')[$i] }
      # Status ids are zero-padded: 09_eval_E0 ... 14_eval_E5 (do not build '9_eval_E0').
      for ($i=9; $i -le 14; $i++) { Require-Done ('{0:D2}_eval_E{1}' -f $i, ($i-9)) }
      Require-Done '15_benchmark'
      $script:PeriodicJob = Start-CaptureJob 15 30 10
      $rc = Run-PythonLogged @('code\build_formal_assets.py','--tag',$Tag) $script:TaskLog
      Stop-CaptureJob $script:PeriodicJob; $script:PeriodicJob = $null
      if ($rc -ne 0) { throw ('build_formal_assets.py 退出码 ' + $rc) }
      $assetDir = Join-Path $ProjectRoot ('figures\formal\' + $Tag)
      $manifest = Join-Path $assetDir 'manifest.json'
      if (-not (Test-Path -LiteralPath $manifest)) { throw ('正式资产清单缺失：' + $manifest) }
      $script:Extra['artifact'] = $manifest
    }
    else { throw ('未实现的任务：' + $Task) }
  } finally { Pop-Location }
  Stop-CaptureJob $script:PeriodicJob
  $script:PeriodicJob = $null
  $script:Extra['exit_code'] = 0
  $script:Extra['task_log'] = $script:TaskLog
  Write-Host ''
  Write-Host ('[成功] ' + $Task + ' 已真实完成，用时 ' + [math]::Round($script:Stopwatch.Elapsed.TotalSeconds,1) + ' 秒。') -ForegroundColor Green
  if ($m.Next) { Write-Host ('下一步请双击：' + $m.Next + '.cmd') -ForegroundColor Cyan } else { Write-Host '全部正式重跑与图表资产生成已完成。报告正文/截图替换由助手完成；本次脚本没有自动改 Word/PDF。' -ForegroundColor Cyan }
  Start-Sleep -Milliseconds 800
  Take-Shot 'complete'
  try { [void][PcbTaskPower]::SetThreadExecutionState([uint32]2147483648) } catch {}
  Write-Status 'completed' $script:Extra
  exit 0
} catch {
  Stop-CaptureJob $script:PeriodicJob
  $script:PeriodicJob = $null
  $msg = $_.Exception.Message
  Write-Host ''
  Write-Host ('[失败] ' + $Task + '：' + $msg) -ForegroundColor Red
  Write-Host ('日志：' + $script:TaskLog) -ForegroundColor Yellow
  Write-Host '请先保留/阅读失败日志，不要继续点后续训练；排除故障后可重新双击本任务（未完成的同名产物会先自动移到 runs\_incomplete_attempts）。' -ForegroundColor Yellow
  Start-Sleep -Milliseconds 600
  Take-Shot 'failed'
  try { [void][PcbTaskPower]::SetThreadExecutionState([uint32]2147483648) } catch {}
  try { Write-Status 'failed' @{ error=$msg; task_log=$script:TaskLog } } catch {}
  exit 1
}

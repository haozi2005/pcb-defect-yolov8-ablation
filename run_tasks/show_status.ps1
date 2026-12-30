param()
$ErrorActionPreference='Stop'
$here=Split-Path -Parent $MyInvocation.MyCommand.Path
$root=Split-Path -Parent $here
$tag='formal_20261228'
$logRoot=Join-Path $root ('logs\'+$tag)
$statusDir=Join-Path $logRoot 'status'
$shotDir=Join-Path $logRoot 'screenshots'
$ids=@('00_preflight','01_prepare_dataset','02_make_splits','03_train_E0','04_train_E1','05_train_E2','06_train_E3','07_train_E4','08_train_E5','09_eval_E0','10_eval_E1','11_eval_E2','12_eval_E3','13_eval_E4','14_eval_E5','15_benchmark','16_build_formal_assets')
Write-Host ''
Write-Host 'PCB formal rerun status (tag formal_20261228)' -ForegroundColor Cyan
Write-Host '---------------------------------------------------------------'
foreach($id in $ids){
  $p=Join-Path $statusDir ($id+'.json')
  if(Test-Path -LiteralPath $p){
    try{
      $s=Get-Content -LiteralPath $p -Raw -Encoding UTF8 | ConvertFrom-Json
      $state=[string]$s.state
      if($state -eq 'completed'){
        Write-Host ('[DONE] '+$id.PadRight(24)+' '+$s.duration_seconds+' s') -ForegroundColor Green
      } elseif($state -eq 'running'){ Write-Host ('[RUN ] '+$id) -ForegroundColor Yellow }
      elseif($state -eq 'paused'){ Write-Host ('[PAUS] '+$id.PadRight(24)+' completed_epochs='+$s.completed_epochs+'；用 08R_resume_E5.cmd 续训') -ForegroundColor Magenta }
      else { Write-Host ('[FAIL] '+$id+'  '+([string]$s.error)) -ForegroundColor Red }
    } catch { Write-Host ('[????] '+$id) }
  } else { Write-Host ('[ -- ] '+$id) -ForegroundColor DarkGray }
}
Write-Host '---------------------------------------------------------------'
$shots=@(Get-ChildItem -LiteralPath $shotDir -Filter '*.png' -ErrorAction SilentlyContinue)
Write-Host ('Real window screenshots: '+$shots.Count+'  in '+$shotDir)
Write-Host ('Fresh logs: '+$logRoot)
Write-Host ''

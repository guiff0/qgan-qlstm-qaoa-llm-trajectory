# =============================================================================
# run_study_color.ps1 -- colored launcher / resumer for the 4 x 10 confirmatory study
#
# WHAT IS DIFFERENT FROM launch_amendment5.ps1
#   * RESUMES by default: it rejoins the experiment named in logs\full_study_status.json
#     (or -ExperimentId) and never archives results or clears run state.
#     Use -Fresh to archive and start a new experiment (the old behaviour).
#   * Refuses to start if a run_full_study process is already running (two drivers would
#     run the same seeds twice). -Force overrides.
#   * Pre-flight freeze report: which tracked files differ from the newest pre-registration
#     record, split into "line endings only" (CRLF on Windows, harmless) and "content changed".
#   * Runs the whole chain end to end:
#       0 driver-already-running guard   1 config check   2 freeze report
#       3 ADF stationarity tests (scripts.adf_check, only when the data are newer than results\adf_results.json)
#       4 the 4 x 10 runs (scripts.study_runner = scripts.run_full_study with a better scheduler: several runs of
#         one condition at once, a free-RAM guard, threads matched to the runs actually running, and the status
#         file rewritten after every run; at the end it runs the hypothesis tests, which stop at the confirmatory
#         gate by design)
#       5 post-run tables: Table E3 from the walk-forward file (scripts.walk_forward_table_e3, seed means as in
#         Table 45) and a summary of what was produced
#   * Colors every line of the run report (stage tokens, progress bars, OK / FAIL banners,
#     retry queue, warnings, tracebacks) and also writes a plain-text copy to
#     logs\run_color_<time>.log (UTF-8).
#
# USAGE (from the repository root, venv active)
#   .\run_study_color.ps1                       # resume the current experiment, 1 worker
#   .\run_study_color.ps1 -Workers 2
#   .\run_study_color.ps1 -ExperimentId EXP-20261214-FOUR-2416
#   .\run_study_color.ps1 -Fresh -Label "Amendment 5 rerun"   # archive + new experiment
#   .\run_study_color.ps1 -Legend               # show the color legend and exit
#   .\run_study_color.ps1 -DryRun               # check everything, change nothing, start nothing: config, freeze,
#                                               # ADF, which checkpoints would be reused/archived, which runs would
#                                               # start, and the regression tests. Safe while a study is running.
#   .\run_study_color.ps1 -DryRun -Generators Retrain -Fresh    # preview of a retrain launch
#   .\run_study_color.ps1 -Watch                # second window: read-only colored status of the running study
#                                               # (every 120 s; Ctrl+C closes the view, the study keeps running)
#   .\run_study_color.ps1 -NoColor              # plain output (e.g. when redirecting)
#   .\run_study_color.ps1 -PostOnly             # steps 1-3 and 5 only (no runs): refresh ADF and Table E3
#   .\run_study_color.ps1 -SkipAdf              # do not run step 3
#   .\run_study_color.ps1 -Workers 8 -MinFreeGB 4   # start a run only while >= 4 GB RAM is free (default 3)
#   .\run_study_color.ps1 -MaxPerCondition 4    # at most 4 runs of one condition at once (default: no limit)
#
# GENERATORS: reuse the trained checkpoints, or retrain every generator from epoch 0
#   .\run_study_color.ps1 -Workers 8 -Generators Reuse     # default: runs with a checkpoint in models\ skip training
#   .\run_study_color.ps1 -Workers 8 -Generators Retrain   # moves the 40 checkpoints (and their cached synthetic rows)
#                                                          # to models\archive\pre_retrain_<time>\ and starts a NEW
#                                                          # experiment, so all 40 runs train from scratch.
#                                                          # Nothing is deleted; move the files back to reuse them again.
# =============================================================================

param(
    [int]$Workers = 1,
    [string]$ExperimentId = "",
    [switch]$Fresh,
    [string]$Label = "Amendment 5: attack direction fix + shift_sd=2.0 (recalibrated Nov 18), all 40 runs",
    [string]$Config = "config/default_config.yaml",
    [int]$BaseSeed = 53,
    [int]$NRuns = 10,
    [switch]$Force,
    [switch]$NoColor,
    [switch]$Legend,
    [switch]$SkipFreezeReport,
    [switch]$SkipAdf,
    [double]$MinFreeGB = 3.0,
    [int]$MaxPerCondition = 0,
    [switch]$PostOnly,
    [switch]$Watch,
    [switch]$DryRun,
    [int]$WatchSeconds = 120,
    [ValidateSet("Reuse", "Retrain")]
    [string]$Generators = "Reuse"
)

$ErrorActionPreference = "Continue"   # native stderr (Python warnings) must not abort the launcher; failures exit explicitly
$Stamp   = Get-Date -Format "yyyyMMddTHHmmss"
if (-not (Test-Path "logs")) { New-Item -ItemType Directory -Path "logs" | Out-Null }
$LogFile = "logs\run_color_$Stamp.log"

# UTF-8 end to end, so the pipe from Python is not garbled (Windows PowerShell 5 defaults to the OEM code page)
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding           = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING     = "utf-8"
$env:PYTHONUTF8           = "1"
$env:PYTHONUNBUFFERED     = "1"     # without it Python buffers when piped and the report arrives in bursts

# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
function Log-Plain([string]$text) {
    Add-Content -Path $LogFile -Value $text -Encoding UTF8
}

function Seg([string]$text, [string]$color = "Gray") {
    if ($NoColor) { Write-Host $text -NoNewline }
    else          { Write-Host $text -NoNewline -ForegroundColor $color }
}

function Say([string]$text, [string]$color = "Gray") {
    Seg $text $color; Write-Host ""; Log-Plain $text
}

function Status-Color([string]$status) {
    switch -Regex ($status) {
        '^ok'               { return "Green" }
        '^failed_optional'  { return "DarkYellow" }
        '^failed'           { return "Red" }
        '^pending'          { return "DarkGray" }
        '^running'          { return "Cyan" }
        default             { return "Yellow" }
    }
}

# A progress bar such as  [#######-----------]  7/28  25%  : filled part green, empty part dark gray
function Write-Bar([string]$line) {
    $m = [regex]::Match($line, '\[(#*)(>*)(-*)\]')
    Seg $line.Substring(0, $m.Index) "White"
    Seg "[" "DarkGray"; Seg $m.Groups[1].Value "Green"; Seg $m.Groups[2].Value "Yellow"; Seg $m.Groups[3].Value "DarkGray"; Seg "]" "DarkGray"
    $rest = $line.Substring($m.Index + $m.Length)
    $p = [regex]::Match($rest, '\d+%')
    if ($p.Success) {
        $pct = [int]($p.Value.TrimEnd('%'))
        $pc = "Yellow"; if ($pct -ge 100) { $pc = "Green" } elseif ($pct -eq 0) { $pc = "DarkGray" }
        Seg $rest.Substring(0, $p.Index) "White"; Seg $p.Value $pc
        $tail = $rest.Substring($p.Index + $p.Length)
        $r = [regex]::Match($tail, 'running \d+.*$')
        if ($r.Success) { Seg $tail.Substring(0, $r.Index) "Gray"; Seg $r.Value "Cyan" } else { Seg $tail "Gray" }
    } else { Seg $rest "Gray" }
    Write-Host ""
}

# "  stages: calibrate=ok  freeze=failed  main=pending ..." : each token in its own color
function Write-Stages([string]$line) {
    $m = [regex]::Match($line, '^(\s*stages:\s*)(.*)$')
    Seg $m.Groups[1].Value "White"
    foreach ($tok in [regex]::Matches($m.Groups[2].Value, '(\S+?)=(\S+)(\s+\([^)]*\))?')) {
        Seg $tok.Groups[1].Value "Gray"; Seg "=" "DarkGray"
        Seg $tok.Groups[2].Value (Status-Color $tok.Groups[2].Value)
        if ($tok.Groups[3].Success) { Seg $tok.Groups[3].Value "DarkGray" }
        Seg "  " "Gray"
    }
    Write-Host ""
}

# One line of the Python report -> colored console line (and the plain text to the log file)
function Write-ReportLine($obj) {
    $line = "$obj"                 # ErrorRecord (stderr) or string -> text
    Log-Plain $line
    if ($NoColor) { Write-Host $line; return }
    switch -Regex ($line) {
        '^\s*stages:'                                   { Write-Stages $line; return }
        '\[[#>\-]{5,}\]'                               { Write-Bar $line; return }
        'longer than usual'                             { Write-Host $line -ForegroundColor Yellow; return }
        '^\[workers\].*holding'                         { Write-Host $line -ForegroundColor Yellow; return }
        '^\s+inside:'                                   { Write-Host $line -ForegroundColor DarkGray; return }
        '^\s+generator training:'                       { Write-Host $line -ForegroundColor Cyan; return }
        '^\[watch\]'                                    { Write-Host $line -ForegroundColor DarkCyan; return }
        '^\s+progress:.*normal'                         { Write-Host $line -ForegroundColor DarkGreen; return }
        '^\s+progress:'                                 { Write-Host $line -ForegroundColor Gray; return }
        '^>>> START'                                    { Write-Host $line -ForegroundColor Cyan; return }
        '^<<< OK'                                       { Write-Host $line -ForegroundColor Green; return }
        '^<<< FAIL'                                     { Write-Host $line -ForegroundColor Red; return }
        '^~{5,}.*status'                                { Write-Host $line -ForegroundColor DarkCyan; return }
        '^[=~\-#]{10,}'                                 { Write-Host $line -ForegroundColor DarkGray; return }
        '^\[experiment\]'                               { Write-Host $line -ForegroundColor Magenta; return }
        '^\[study\].*(COMPLETE|all selected stages)'    { Write-Host $line -ForegroundColor Green; return }
        '^\[study\].*(STOP|STOPPED)'                    { Write-Host $line -ForegroundColor Yellow; return }
        '^\[(study|workers|launch|prepare)\]'           { Write-Host $line -ForegroundColor Cyan; return }
        'BALANCE AUDIT.*PASS'                           { Write-Host $line -ForegroundColor Green; return }
        'BALANCE AUDIT.*FAIL'                           { Write-Host $line -ForegroundColor Red; return }
        '^\s*\[ok\]'                                    { Write-Host $line -ForegroundColor Green; return }
        '^\s*\[(fail|FAIL)\]'                           { Write-Host $line -ForegroundColor Red; return }
        '^\s*disclosed:'                                { Write-Host $line -ForegroundColor DarkYellow; return }
        '^\s*(QGAN|Classical).*\bx[\d.]+ of matched'    { Write-Host $line -ForegroundColor Gray; return }
        '^retry queue'                                  { Write-Host $line -ForegroundColor Magenta; return }
        '^\s*!\s'                                       { Write-Host $line -ForegroundColor Red; return }
        '^running now:'                                 { Write-Host $line -ForegroundColor Cyan; return }
        '^\s+last progress:'                            { Write-Host $line -ForegroundColor DarkGray; return }
        '^\s+(subtask|between subtasks)'                { Write-Host $line -ForegroundColor White; return }
        '^\s*(experiment|log):\s'                       { Write-Host $line -ForegroundColor DarkGray; return }
        'Traceback|Error\b|ERROR|Exception'             { Write-Host $line -ForegroundColor Red; return }
        'WARNING|WARN\b|deviation'                      { Write-Host $line -ForegroundColor Yellow; return }
        '(three-arm|walk-forward)'                      { Write-Host $line -ForegroundColor DarkCyan; return }
        '^\s*\[gate\]'                                  { Write-Host $line -ForegroundColor Yellow; return }
        '^\[(adf|e3|checkpoints)\]'                      { Write-Host $line -ForegroundColor Cyan; return }
        '^\s+would run:'                                { Write-Host $line -ForegroundColor Gray; return }
        '^\d+ passed'                                   { Write-Host $line -ForegroundColor Green; return }
        '^\d+ failed|^FAILED'                           { Write-Host $line -ForegroundColor Red; return }
        default                                         { Write-Host $line -ForegroundColor Gray }
    }
}

if ($Legend) {
    Write-Host "Color legend" -ForegroundColor White
    Write-Host "  Cyan        run starts, driver messages, 'running now'" -ForegroundColor Cyan
    Write-Host "  Green       run OK, stage ok, [ok] checks, filled part of progress bars" -ForegroundColor Green
    Write-Host "  Red         run FAIL, stage failed, retry entries, errors and tracebacks" -ForegroundColor Red
    Write-Host "  Yellow      warnings, deviations, the confirmatory gate, partial progress" -ForegroundColor Yellow
    Write-Host "  DarkYellow  disclosures of the balance audit, optional stage failed" -ForegroundColor DarkYellow
    Write-Host "  Magenta     experiment id, retry queue header" -ForegroundColor Magenta
    Write-Host "  DarkCyan    status block header, three-arm / walk-forward status" -ForegroundColor DarkCyan
    Write-Host "  DarkGray    pending stages, separators, log paths, last progress" -ForegroundColor DarkGray
    exit 0
}

if ($Watch) {
    & python -u -m scripts.study_watch --watch $WatchSeconds 2>&1 | ForEach-Object { Write-ReportLine $_ }
    exit 0
}

Say ""
Say "==============================================================" Cyan
Say (" STUDY RUN (colored)  --  {0} local" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) Cyan
Say (" Workers: {0}   Config: {1}   Seeds: {2}..{3}" -f $Workers, $Config, $BaseSeed, ($BaseSeed + $NRuns - 1)) Cyan
Say (" Generators: {0}   Plain-text copy: {1}" -f $Generators, $LogFile) Cyan
if ($DryRun) { Say " DRY RUN: nothing is changed, archived or started" Yellow }
Say "==============================================================" Cyan
Say ""

$cpus = [Environment]::ProcessorCount
if ($Workers -gt $cpus) {
    Say ("[workers] -Workers {0} is more than the {1} logical CPUs: each run gets 1 thread and the runs share the CPUs," -f $Workers, $cpus) Yellow
    Say "          so the study does not finish sooner, and memory use grows with every extra run." Yellow
}

# ---------------------------------------------------------------------------
# 0. Another driver already running?
# ---------------------------------------------------------------------------
$running = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction SilentlyContinue |
             Where-Object { $_.CommandLine -match 'scripts\.(run_full_study|study_runner)' })
if ($running.Count -gt 0 -and -not $Force -and -not $PostOnly -and -not $DryRun) {
    Say "[stop] run_full_study is already running (PID $($running.ProcessId -join ', '))." Red
    Say "       Starting a second driver would run the same seeds twice. Let it finish, or stop it first," Red
    Say "       then rerun this script (it resumes where the first one stopped). -Force overrides this check." Red
    exit 1
}

# ---------------------------------------------------------------------------
# 1. Config check (same as launch_amendment5.ps1)
# ---------------------------------------------------------------------------
Say "[check] config patches" Yellow
$cfgOut = python -c @"
import yaml, sys
cfg = yaml.safe_load(open('$Config', encoding='utf8'))
want = {'attack_samples': 200, 'synthetic_ratio': 1.0}
errors = []
for section in ('classical_gan_llm', 'qgan_llm'):
    for key, val in want.items():
        got = cfg[section].get(key)
        if got != val: errors.append('%s.%s = %s (expected %s)' % (section, key, got, val))
p = cfg.get('poisoning', {})
if p.get('shift_sd') != 2.0: errors.append('poisoning.shift_sd = %s (expected 2.0)' % p.get('shift_sd'))
if not p.get('calibrated'): errors.append('poisoning.calibrated = %s (expected true)' % p.get('calibrated'))
for e in errors: print('ERR ' + e)
print('FAILED' if errors else 'OK attack_samples=200, synthetic_ratio=1.0, shift_sd=2.0, calibrated=true')
sys.exit(1 if errors else 0)
"@ 2>&1
foreach ($l in $cfgOut) {
    $t = "$l"
    if ($t -match '^OK') { Say "  $t" Green } elseif ($t -match '^ERR|FAILED') { Say "  $t" Red } else { Say "  $t" Gray }
}
if ($LASTEXITCODE -ne 0) { Say "Config check FAILED -- not launching." Red; exit 1 }
Say ""

# ---------------------------------------------------------------------------
# 2. Freeze report (information only; this launcher does not change the freeze)
# ---------------------------------------------------------------------------
if (-not $SkipFreezeReport) {
    Say "[freeze] tracked files vs the newest pre-registration record" Yellow
    $frz = python -c @"
import glob, hashlib, json, os
recs = sorted(glob.glob('results/preregistration_*.json'))
if not recs:
    print('NONE no pre-registration record found'); raise SystemExit
r = json.load(open(recs[-1], encoding='utf8'))
print('REC ' + os.path.basename(recs[-1]) + '  commit ' + str(r.get('git_commit'))[:8])
for k, v in r['file_sha256'].items():
    if v is None or not os.path.exists(k): continue
    b = open(k, 'rb').read()
    if hashlib.sha256(b).hexdigest() == v: continue
    if hashlib.sha256(b.replace(b'\r\n', b'\n')).hexdigest() == v: print('EOL ' + k)
    else: print('CHG ' + k)
"@ 2>&1
    $nEol = 0; $nChg = 0
    foreach ($l in $frz) {
        $t = "$l"
        if     ($t -match '^REC (.*)')  { Say "  record: $($Matches[1])" Gray }
        elseif ($t -match '^EOL (.*)')  { $nEol++ }
        elseif ($t -match '^CHG (.*)')  { $nChg++; Say "  content changed since the freeze: $($Matches[1])" Red }
        elseif ($t -match '^NONE (.*)') { Say "  $($Matches[1])" Yellow }
        else                            { Say "  $t" Gray }
    }
    if ($nEol -gt 0) { Say "  $nEol file(s) differ only in line endings (CRLF checkout on Windows): not a content change" DarkYellow }
    if ($nChg -eq 0 -and $nEol -eq 0) { Say "  clean: every tracked file matches the record" Green }
    if ($nChg -gt 0) {
        Say "  These changes make 'freeze_preregistration --check' fail, so the confirmatory gate will not open" Yellow
        Say "  until they are recorded as deviations. The runs themselves are not affected." Yellow
    }
    Say ""
}

# ---------------------------------------------------------------------------
# 3. ADF stationarity tests (Chapter 4, Normality Assessment; Appendix I)
# ---------------------------------------------------------------------------
function Run-Step([string]$title, [string[]]$pyArgs) {
    Say $title Yellow
    & python @pyArgs 2>&1 | ForEach-Object { Write-ReportLine $_ }
    $code = $LASTEXITCODE
    if ($code -eq 0) { Say "  done" Green } else { Say "  exit $code (the study itself is not affected)" DarkYellow }
    Say ""
    return $code
}
if ($DryRun -and -not $SkipAdf) {
    $null = Run-Step "[adf] would the ADF tests run? (dry run: checked, not computed)" @("-u", "-m", "scripts.adf_check", "--check-only")
} elseif (-not $SkipAdf) {
    $null = Run-Step "[adf] stationarity tests (skipped when results\adf_results.json is newer than the data)" @("-u", "-m", "scripts.adf_check", "--if-stale")
}

function Run-PostSteps {
    $null = Run-Step "[e3] Table E3 from results\walk_forward_q8.json (seed means, Table 45 estimand)" @("-u", "-m", "scripts.walk_forward_table_e3")
    Say "[outputs]" Yellow
    foreach ($f in @("results\all_results.csv", "results\adf_results.json", "results\walk_forward_table_e3.csv",
                     "results\hypothesis_test_results.json", "logs\full_study_status.json")) {
        if (Test-Path $f) { Say ("  {0,-42} {1}" -f $f, (Get-Item $f).LastWriteTime.ToString("yyyy-MM-dd HH:mm")) Green }
        else              { Say ("  {0,-42} not present" -f $f) DarkGray }
    }
    Say "  The confirmatory tests need the gate: python -m scripts.run_hypothesis_tests --run-confirmatory" DarkYellow
    Say "  (it stops until the post-freeze changes listed in step 2 are recorded as deviations)." DarkYellow
}

if ($PostOnly) {
    Run-PostSteps
    exit 0
}

# ---------------------------------------------------------------------------
# 4. Resume (default) or start fresh
# ---------------------------------------------------------------------------
$seedSpec = "{0}-{1}" -f $BaseSeed, ($BaseSeed + $NRuns - 1)
if ($Generators -eq "Retrain") {
    if (-not $Fresh) {
        Say "[generators] Retrain starts a NEW experiment (-Fresh implied): runs of the current experiment were evaluated" Yellow
        Say "             on reused generators and must not be mixed with retrained ones." Yellow
        $Fresh = $true
    }
    if ($DryRun) {
        $null = Run-Step "[generators] RETRAIN (dry run): checkpoints that would be archived" @("-u", "-m", "scripts.checkpoint_set", "--archive", "--dry-run", "--seeds", $seedSpec)
    } else {
        $null = Run-Step "[generators] RETRAIN: archiving the trained checkpoints of these runs" @("-u", "-m", "scripts.checkpoint_set", "--archive", "--seeds", $seedSpec)
    }
    $Label = "$Label [generators retrained from epoch 0]"
} else {
    $null = Run-Step "[generators] REUSE: trained checkpoints available for these runs" @("-u", "-m", "scripts.checkpoint_set", "--list", "--seeds", $seedSpec)
}

$py = @("-u", "-m", "scripts.study_runner", "--min-free-gb", "$MinFreeGB", "--max-per-condition", "$MaxPerCondition",
        "--base-seed", "$BaseSeed", "--n-runs", "$NRuns", "--workers", "$Workers",
        "--config", $Config, "--no-prepare", "--max-stalled-passes", "5", "--retry-wait", "300")

if ($Fresh) {
    $ResultsCsv = "results\all_results.csv"; $ArchiveDir = "results\archive"
    if ($DryRun -and (Test-Path $ResultsCsv)) {
        Say "[archive] (dry run) results\all_results.csv would be archived and a new experiment started" Yellow
    } elseif (Test-Path $ResultsCsv) {
        if (-not (Test-Path $ArchiveDir)) { New-Item -ItemType Directory -Path $ArchiveDir | Out-Null }
        $ArchivePath = "$ArchiveDir\all_results_pre_$Stamp.csv"
        Copy-Item $ResultsCsv $ArchivePath
        Say "[archive] results\all_results.csv -> $ArchivePath" Yellow
        Get-ChildItem -Path "logs" -Recurse -Filter "state_*.json" -ErrorAction SilentlyContinue | ForEach-Object {
            $j = Get-Content $_.FullName -Raw | ConvertFrom-Json
            $j.completed_seeds = @(); $j.failed_seeds = @()
            $j | ConvertTo-Json -Depth 10 | Set-Content -Path $_.FullName -Encoding UTF8
            Say "  cleared $($_.FullName)" DarkGray
        }
        Rename-Item -Path $ResultsCsv -NewName ("all_results_pre_$Stamp.csv")
        Say "[archive] a fresh results\all_results.csv will be created" Yellow
    }
    $py += @("--new-experiment", "--label", $Label)
    Say "[launch] NEW experiment, $Workers worker(s)" Green
} else {
    if (-not $ExperimentId -and (Test-Path "logs\full_study_status.json")) {
        $st = Get-Content "logs\full_study_status.json" -Raw | ConvertFrom-Json
        $ExperimentId = $st.experiment_id
        Say ("[resume] logs\full_study_status.json: {0}, {1} of {2} runs done, state '{3}'" -f `
             $st.experiment_id, $st.completed, $st.total, $st.state) Cyan
    }
    if (-not $ExperimentId) {
        Say "[stop] no experiment id to resume. Pass -ExperimentId EXP-..., or -Fresh to start a new experiment." Red
        exit 1
    }
    $py += @("--experiment-id", $ExperimentId)
    Say "[launch] RESUME $ExperimentId, $Workers worker(s); finished runs are skipped" Green
}
Say "[launch] python $($py -join ' ')" DarkGray
Say ""

# ---------------------------------------------------------------------------
# 4b. Run, coloring the report line by line
# ---------------------------------------------------------------------------
if ($DryRun) {
    Say "[dry-run] runs the driver would start (read-only: python ... --dry-run)" Yellow
    & python @($py + @("--dry-run")) 2>&1 | ForEach-Object { Write-ReportLine $_ }
    $drc = $LASTEXITCODE
    $trc = Run-Step "[tests] regression tests of the study tooling" @("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_study_tooling_regression.py")
    Say ""
    if ($drc -eq 0 -and $trc -eq 0) { Say "DRY RUN PASSED: nothing was changed. Remove -DryRun to launch." Green }
    else { Say "DRY RUN FOUND PROBLEMS (driver exit $drc, tests exit $trc): see the red lines above." Red }
    exit ([int]($drc -ne 0 -or $trc -ne 0))
}
& python @py 2>&1 | ForEach-Object { Write-ReportLine $_ }
$rc = $LASTEXITCODE

Say ""
# ---------------------------------------------------------------------------
# 5. Post-run tables (also after a failure: they read files already on disk)
# ---------------------------------------------------------------------------
Run-PostSteps
Say ""
if ($rc -eq 0) {
    Say "==============================================================" Green
    Say " Driver finished (exit 0). Final state: logs\full_study_status.json" Green
    Say "==============================================================" Green
} else {
    Say "==============================================================" Red
    Say " Driver exited with status $rc. See the red lines above and $LogFile" Red
    Say " Rerun this script to resume; finished runs are kept." Red
    Say "==============================================================" Red
}
exit $rc

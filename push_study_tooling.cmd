@echo off
rem Commit and push the study tooling (13-14 Dec 2026). Adds ONLY the files listed below; other uncommitted
rem edits (run_hypothesis_tests.py, snapshot_results.py, confirmatory_gate.py) are left out on purpose.
cd /d C:\dev\qgan-qlstm-qaoa-llm-trajectory || goto :fail
echo === git pull --ff-only origin main
git pull --ff-only origin main || goto :fail
echo === staging the tooling files
git add run_study_color.ps1 scripts/study_runner.py scripts/study_dashboard.py scripts/study_watch.py scripts/checkpoint_set.py scripts/adf_check.py scripts/walk_forward_table_e3.py src/utils/run_identity.py tests/test_study_tooling_regression.py push_study_tooling.cmd || goto :fail
echo === staging the result files (skipped if the ignore rules exclude them)
git add results/adf_results.json results/walk_forward_table_e3.json results/walk_forward_table_e3.csv
echo === staged:
git diff --cached --name-status
git commit -m "Study tooling: parallel scheduler, live progress, reuse/retrain option, dry run, watch view" -m "study_runner: several runs per condition, free-RAM guard, threads matched to runs, status file after every run. run_identity: run_id claimed atomically. study_dashboard: whole-log subtask count, training progress, step-based percent through, done/running/queued per condition, no terminal control codes. checkpoint_set: list or archive generator checkpoints (-Generators Reuse|Retrain). study_watch and -Watch: read-only view. -DryRun. adf_check and walk_forward_table_e3 with their results. Regression tests in tests/test_study_tooling_regression.py." || goto :fail
echo === git push origin main
git push origin main || goto :fail
echo.
echo === DONE: pushed. Last commit:
git log -1 --stat
echo.
pause
exit /b 0
:fail
echo.
echo === STOPPED: the step above failed. Nothing after it was run.
pause
exit /b 1

# Captures MLflow UI and API pages with headless Edge into screenshots/.
# Prerequisites: `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000` and
# `uvicorn api.main:app --port 8000` running from the repo root.
param(
    [string]$Edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    [string]$Python = "python"
)
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root "screenshots"
$env:MLFLOW_DISABLE_AGENT_HINT = "1"

$runs = & $Python -c "import mlflow,json; mlflow.set_tracking_uri('sqlite:///mlflow.db'); r=mlflow.search_runs(experiment_names=['heart-disease-2025aa05746']); r=r[r['tags.stage']=='candidate']; print(json.dumps(dict(zip(r['tags.mlflow.runName'], r['run_id']))))" 2>$null | ConvertFrom-Json
$champ = (Get-Content (Join-Path $root "models\model_metadata.json") | ConvertFrom-Json).mlflow_run_id
$ids = ($runs.PSObject.Properties.Value | ForEach-Object { "%22$_%22" }) -join ","

$shots = [ordered]@{
    "mlflow_experiments" = "http://127.0.0.1:5000/#/experiments/1/runs"
    "mlflow_run_detail"  = "http://127.0.0.1:5000/#/experiments/1/runs/$champ"
    "mlflow_metrics"     = "http://127.0.0.1:5000/#/experiments/1/runs/$champ/model-metrics"
    "mlflow_artifacts"   = "http://127.0.0.1:5000/#/experiments/1/runs/$champ/artifacts/plots/roc_curve.png"
    "mlflow_compare"     = "http://127.0.0.1:5000/#/compare-runs?runs=[$ids]&experiments=[%221%22]"
    "mlflow_registry"    = "http://127.0.0.1:5000/#/models/heart-disease-classifier"
    "api_model_info"     = "http://127.0.0.1:8000/model-info"
    "api_metrics"        = "http://127.0.0.1:8000/metrics"
}
foreach ($name in $shots.Keys) {
    $file = Join-Path $out "$name.png"
    $size = if ($name -eq "api_model_info") { "1600,170" } else { "1600,1000" }
    & $Edge --headless=new --disable-gpu --hide-scrollbars --window-size=$size `
        --virtual-time-budget=10000 --screenshot="$file" $shots[$name] 2>$null | Out-Null
    "{0,-20} {1}" -f $name, (Test-Path $file)
}

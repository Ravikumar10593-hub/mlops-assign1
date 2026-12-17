# Screenshots

`scripts/build_report.py` embeds these files automatically when present (PNG/JPG):

| File | What to capture |
|---|---|
| `mlflow_experiments.png` | MLflow UI: experiment `heart-disease-2025aa05746` with the 4 model runs |
| `mlflow_run_detail.png` | Champion run: parameters and metrics |
| `mlflow_artifacts.png` | Champion run: artifacts tab (plots and model) |
| `mlflow_registry.png` | Models tab: `heart-disease-classifier` with the `champion` alias |
| `swagger_ui.png` | `http://localhost:8000/docs` with a `/predict` response |
| `docker_build_run.png` | Terminal: `docker build`, `docker run`, and the curl `/predict` output |
| `ci_pipeline.png` | GitHub Actions run graph with all jobs green |
| `ci_artifacts.png` | Artifacts section of the workflow run |
| `k8s_resources.png` | `kubectl -n heart-risk get pods,svc,ingress,hpa` |
| `k8s_predict.png` | curl `/predict` through the LoadBalancer or Ingress |
| `prometheus_targets.png` | Prometheus targets page or a query graph |
| `grafana_dashboard.png` | Grafana "Heart Risk API" dashboard showing traffic |

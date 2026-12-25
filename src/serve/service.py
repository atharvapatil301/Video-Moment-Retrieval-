"""BentoML service: serves the FastAPI app (api.py) and adds monitoring around it.

What BentoML adds
  GET /metrics            Prometheus metrics: request count, latency and in-flight requests per
                          endpoint (bentoml_service_*), plus the custom moment_* metrics
  GET /livez, /healthz    the server process is alive
  GET /readyz             the models are loaded and requests can be served
  monitoring/moment_predictions/data/*.log   one JSON line per prediction, without query text

One worker, because uploaded videos and their features are kept in memory and the models share
one GPU. The timeout is long because SlowFast on a 10-minute video can take minutes on a CPU.

Run (from the folder that contains repo/):
  bentoml serve repo.src.serve.service:MomentRetrieval --port 3000
"""
import os

import bentoml

from repo.src.serve import api


@bentoml.service(
    name="moment_retrieval",
    workers=1,
    traffic={"timeout": 900, "max_concurrency": 16},
    metrics={"enabled": True, "namespace": "bentoml_service",
             "duration": {"buckets": [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0,
                                      300.0]}},
    monitoring={"enabled": True, "type": "default",
                "options": {"log_path": os.environ.get("MONITOR_DIR", "monitoring")}},
    logging={"access": {"enabled": True,
                        "skip_paths": ["/metrics", "/healthz", "/livez", "/readyz", "/health"]}},
)
@bentoml.asgi_app(api.app, path="/")
class MomentRetrieval:
    def __is_ready__(self) -> bool:
        return api.service is not None

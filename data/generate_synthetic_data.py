"""Deterministic synthetic GCP support-ticket generator (stdlib only, seed=42).

Outputs
-------
data/raw/tickets.jsonl        2,000 labelled tickets (5 product areas x 3 severity tiers)
data/drift_batch.jsonl        200 tickets containing *unseen* terminology (new products,
                              new error enums, new jargon) used to exercise drift alerts
data/sample_tickets.jsonl     20-row stratified sample (committed to git)

Design notes
------------
* Every ticket embeds realistic noise: GCP error strings, BigQuery/Vertex job IDs, 12-digit
  project numbers, IPv4 addresses, e-mail PII and (for ~1/3 of tickets) a stack trace.
* The same error strings appear in more than one severity tier (a ``CrashLoopBackOff`` can be
  an outage or a nuisance) and ~12% of tickets describe their urgency in the language of a
  neighbouring tier. The task is therefore *learnable but not trivially separable*, so
  benchmark numbers are not a flat 1.00.
* All randomness flows through one ``random.Random(seed)`` instance, so output is
  byte-identical for a given Python minor version.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

SEED = 42
N_TICKETS = 2000
N_DRIFT = 200
N_SAMPLE = 20

AREAS = [
    "BigQuery_Analytics",
    "GKE_Kubernetes",
    "IAM_Security",
    "Cloud_Networking",
    "Vertex_AI_ML",
]
SEVERITIES = ["P1_Critical_Outage", "P2_Degraded_Performance", "P3_General_Guidance"]
SEVERITY_SHARE = (0.20, 0.40, 0.40)  # P1 is the minority class, like real life
LANGUAGE_NOISE = 0.12  # probability that a ticket "sounds like" a neighbouring tier

REGIONS = [
    "us-central1",
    "us-east4",
    "us-west1",
    "europe-west1",
    "europe-west4",
    "asia-northeast1",
    "asia-southeast1",
    "northamerica-northeast2",
]
COMPANIES = [
    "acme-retail",
    "globex-fin",
    "initech-labs",
    "hooli-media",
    "umbrella-health",
    "stark-logistics",
    "wayne-energy",
    "vandelay-ind",
]
ENVS = ["prod", "stg", "data", "ml", "platform"]
FIRST_NAMES = [
    "maria",
    "daniel",
    "priya",
    "kenji",
    "sofia",
    "liam",
    "aisha",
    "mateo",
    "chen",
    "olga",
]
LAST_NAMES = [
    "garcia",
    "okafor",
    "tanaka",
    "novak",
    "silva",
    "haddad",
    "meyer",
    "iyer",
    "rossi",
    "kim",
]
APPS = [
    "checkout-api",
    "payments-worker",
    "ingest-gateway",
    "ml-serving",
    "web-frontend",
    "etl-runner",
]
NAMESPACES = ["payments", "checkout", "ingest", "ml-serving", "web", "batch"]
DATASETS = ["events_raw", "billing_export", "clickstream", "orders_curated", "ml_features"]
TABLES = ["daily_events", "orders_v2", "sessions", "invoice_lines", "feature_snapshot"]
ROLES = [
    "bigquery.dataViewer",
    "iam.serviceAccountUser",
    "storage.objectAdmin",
    "aiplatform.user",
    "compute.networkAdmin",
]

# --------------------------------------------------------------------------------------
# Language shared by every product area, keyed by severity tier.
# --------------------------------------------------------------------------------------
OPENERS = {
    "P1": [
        "Production {service} is completely down for all of our users.",
        "Total outage: every request to {service} in {region} is failing and customers are affected.",
        "SEV1 - {service} has been unavailable for {minutes} minutes and we cannot recover it.",
        "Revenue-impacting outage. {service} is hard down across the whole organization.",
        "All production workloads that depend on {service} have stopped. We need an engineer on a call immediately.",
    ],
    "P2": [
        "We are seeing intermittent failures on {service}; roughly {pct}% of requests error out.",
        "Latency on {service} has increased significantly since this morning but the service is still up.",
        "{service} is degraded: jobs still complete but throughput dropped by about {pct}%.",
        "Sporadic errors from {service} in {region}; retrying usually works.",
        "Performance regression on {service} after last week's change. It is not a full outage.",
    ],
    "P3": [
        "Quick question about {service}.",
        "We are planning a rollout and would like guidance on {topic}.",
        "Looking for best-practice advice: {topic}.",
        "The documentation for {service} is unclear to us regarding {topic}. There is no production impact.",
        "Could you help us understand {topic}? This is for design purposes only.",
    ],
}
IMPACT = {
    "P1": [
        "On-call has been paged and the incident bridge is open.",
        "This breaches our SLA with enterprise customers.",
        "No workaround is available and all production traffic is affected.",
        "Customer-facing checkout is failing and we are losing revenue every minute.",
    ],
    "P2": [
        "A workaround is to retry or reduce concurrency, but it hurts our SLOs.",
        "A subset of users notice slowness; most traffic is still served.",
        "Dashboards show elevated error rates, still within our error budget for now.",
    ],
    "P3": [
        "There is no current impact and no deadline.",
        "We are in the design phase and nothing is deployed yet.",
        "This is a non-urgent request; reply whenever convenient.",
    ],
}
SUBJECTS = {
    "P1": [
        "[URGENT] {service} outage in production",
        "SEV1: {service} down - {error_code}",
        "All requests failing on {service} ({error_code})",
        "Production outage: {service} in {region}",
    ],
    "P2": [
        "Intermittent {error_code} on {service}",
        "{service} latency regression",
        "Degraded {service} performance in {region}",
        "Elevated error rate on {service}: {error_code}",
    ],
    "P3": [
        "Question: {topic}",
        "Guidance on {topic}",
        "How to configure {service}: {topic}",
        "Best practice for {topic}",
    ],
}
ERROR_INTROS = ["Error observed:", "The logs show:", "We keep getting:", "Full error message:"]

# --------------------------------------------------------------------------------------
# In-distribution product-area content.
# --------------------------------------------------------------------------------------
AREA_SPECS: dict[str, dict] = {
    "BigQuery_Analytics": {
        "services": [
            "BigQuery",
            "BigQuery scheduled queries",
            "BigQuery Data Transfer Service",
            "BigQuery BI Engine",
            "BigQuery Storage Write API",
        ],
        "topics": [
            "partitioning and clustering strategy for a 40 TB events table",
            "how slot reservations and autoscaling interact",
            "column-level security with policy tags",
            "estimating query cost before running a job",
            "migrating scheduled queries to Dataform",
        ],
        "exc": "google.api_core.exceptions.GoogleAPICallError",
        "details": [
            "Dataset: {dataset}, table: {table}",
            "Reservation: {project_id}:{region}.prod-slots with 500 slots",
            "Job ID: {bq_job}",
            "Project number: {project_number}",
            "Billing project: {project_id}",
        ],
        "errors": {
            "P1": [
                (
                    "Service unavailable: backendError, job {bq_job} failed after 3 retries",
                    "backendError",
                ),
                (
                    "HTTP 503 Service Unavailable from bigquery.googleapis.com for every jobs.insert call in {region}",
                    "HTTP 503",
                ),
                (
                    "INTERNAL: An internal error occurred and the request could not be completed (job {bq_job})",
                    "INTERNAL",
                ),
                (
                    "RESOURCE_EXHAUSTED: Quota exceeded for every query in the project, HTTP 429 for the last {minutes} minutes",
                    "RESOURCE_EXHAUSTED",
                ),
            ],
            "P2": [
                (
                    "Exceeded rate limits: too many table update operations for this table (job {bq_job})",
                    "rateLimitExceeded",
                ),
                (
                    "Resources exceeded during query execution: Not enough resources for query planning (job {bq_job})",
                    "resourcesExceeded",
                ),
                (
                    "RESOURCE_EXHAUSTED: Quota exceeded: Your project exceeded quota for concurrent interactive queries. HTTP 429",
                    "RESOURCE_EXHAUSTED",
                ),
                (
                    "Query exceeded resource limits: 8412 CPU seconds were used, limit is 4000 for tier 1",
                    "resourcesExceeded",
                ),
            ],
            "P3": [
                (
                    "Access Denied: Permission bigquery.tables.getData denied on table {project_id}:{dataset}.{table}",
                    "accessDenied",
                ),
                (
                    "Not found: Dataset {project_id}:{dataset} was not found in location {region}",
                    "notFound",
                ),
            ],
        },
        "traces": [
            "Traceback (most recent call last):\n"
            '  File "/app/pipelines/load_daily.py", line {line}, in run_query\n'
            "    rows = client.query(sql, job_config=job_config).result()\n"
            '  File "/usr/local/lib/python3.12/site-packages/google/cloud/bigquery/job/query.py", line 1580, in result\n'
            "    return super().result(timeout=timeout, **kwargs)\n"
            "{exc}: {err}",
        ],
    },
    "GKE_Kubernetes": {
        "services": [
            "GKE",
            "GKE Autopilot",
            "GKE node pools",
            "GKE Ingress",
            "Anthos Service Mesh",
        ],
        "topics": [
            "choosing between Autopilot and Standard clusters",
            "pod disruption budgets for node upgrades",
            "sizing node pools for batch workloads",
            "enabling Workload Identity on an existing cluster",
            "configuring Gateway API for multi-cluster ingress",
        ],
        "exc": "kubernetes.client.exceptions.ApiException",
        "details": [
            "Cluster: {cluster} ({zone})",
            "Namespace: {namespace}, workload: {app}",
            "Operation ID: {operation}",
            "Node IP: {ip}",
            "GKE version: 1.{minor}.5-gke.{build}",
        ],
        "errors": {
            "P1": [
                (
                    "NodeNotReady: all 12 nodes in pool prod-pool-1 of cluster {cluster} are NotReady; control plane unreachable at {ip}",
                    "NodeNotReady",
                ),
                (
                    "CrashLoopBackOff on every replica of {app} in namespace {namespace}; Back-off restarting failed container",
                    "CrashLoopBackOff",
                ),
                (
                    "Unable to connect to the server: dial tcp {ip}:443: i/o timeout (kube-apiserver unavailable)",
                    "i/o timeout",
                ),
            ],
            "P2": [
                (
                    "OOMKilled (exit code 137) for pod {pod}; memory limit 512Mi reached repeatedly",
                    "OOMKilled",
                ),
                (
                    "FailedScheduling: 0/6 nodes are available: 6 Insufficient cpu",
                    "FailedScheduling",
                ),
                (
                    "ImagePullBackOff: failed to pull image gcr.io/{project_id}/{app}:v2.14: HTTP 429 Too Many Requests",
                    "ImagePullBackOff",
                ),
                (
                    "CrashLoopBackOff: pod {pod} restarted 14 times in the last hour",
                    "CrashLoopBackOff",
                ),
            ],
            "P3": [
                (
                    "Warning FailedMount: MountVolume.SetUp failed for volume pvc-{hex}",
                    "FailedMount",
                ),
                ("Readiness probe failed: HTTP probe failed with statuscode: 503", "HTTP 503"),
            ],
        },
        "traces": [
            "panic: runtime error: invalid memory address or nil pointer dereference\n"
            "[signal SIGSEGV: segmentation violation code=0x1 addr=0x0 pc=0x4a7c3e]\n\n"
            "goroutine 1 [running]:\n"
            "main.(*Server).handle(0xc0001a2000, 0xc000214000)\n"
            "\t/src/cmd/api/server.go:{line} +0x1d2\n"
            "main.main()\n"
            "\t/src/cmd/api/main.go:42 +0x2f5\n"
            "exit status 2",
            "Events:\n"
            "  Type     Reason   Age    From     Message\n"
            "  ----     ------   ----   ----     -------\n"
            "  Warning  BackOff  {minutes}s    kubelet  Back-off restarting failed container {app} in pod {pod}\n"
            "  Warning  Failed   {minutes}s    kubelet  {err}",
        ],
    },
    "IAM_Security": {
        "services": [
            "Cloud IAM",
            "Workload Identity Federation",
            "Cloud KMS",
            "Secret Manager",
            "Organization Policy",
        ],
        "topics": [
            "least-privilege custom roles for a data engineering team",
            "Workload Identity Federation with GitHub Actions",
            "how IAM conditions evaluate alongside deny policies",
            "rotating service account keys safely",
            "structuring organization policy constraints across folders",
        ],
        "exc": "google.auth.exceptions.RefreshError",
        "details": [
            "Principal: {sa}",
            "Affected user: {email}",
            "Project number: {project_number}",
            "Role: roles/{role}",
            "Project ID: {project_id}",
        ],
        "errors": {
            "P1": [
                (
                    "PERMISSION_DENIED: The caller does not have permission. HTTP 403 for every production service account since the IAM policy change {minutes} minutes ago",
                    "PERMISSION_DENIED",
                ),
                (
                    "UNAUTHENTICATED: Request had invalid authentication credentials. HTTP 401 across all workloads after the org-wide key rotation",
                    "UNAUTHENTICATED",
                ),
                (
                    "invalid_grant: Invalid JWT Signature for {sa}; every workload using Workload Identity fails to obtain tokens",
                    "invalid_grant",
                ),
            ],
            "P2": [
                (
                    "PERMISSION_DENIED: Permission 'iam.serviceAccounts.actAs' denied on service account {sa}",
                    "PERMISSION_DENIED",
                ),
                (
                    "HTTP 403: Permission 'secretmanager.versions.access' denied for resource 'projects/{project_number}/secrets/db-password/versions/latest'",
                    "HTTP 403",
                ),
                (
                    "Error 403: Policy violates organization policy constraints/iam.disableServiceAccountKeyCreation",
                    "HTTP 403",
                ),
                (
                    "DEADLINE_EXCEEDED: sts.googleapis.com token exchange timed out intermittently",
                    "DEADLINE_EXCEEDED",
                ),
            ],
            "P3": [
                (
                    "INVALID_ARGUMENT: The condition expression in the IAM binding could not be parsed",
                    "INVALID_ARGUMENT",
                ),
                (
                    "PERMISSION_DENIED while testing a custom role; it seems to need resourcemanager.projects.get",
                    "PERMISSION_DENIED",
                ),
            ],
        },
        "traces": [
            "Traceback (most recent call last):\n"
            '  File "/app/auth/impersonate.py", line {line}, in get_token\n'
            "    creds.refresh(Request())\n"
            '  File "/usr/local/lib/python3.12/site-packages/google/auth/impersonated_credentials.py", line 301, in refresh\n'
            "    self._update_token(request)\n"
            "{exc}: {err}",
        ],
    },
    "Cloud_Networking": {
        "services": [
            "Cloud Load Balancing",
            "Cloud NAT",
            "Cloud VPN",
            "Cloud Interconnect",
            "VPC peering",
            "Cloud DNS",
        ],
        "topics": [
            "a hub-and-spoke VPC with Network Connectivity Center",
            "Cloud NAT port allocation settings",
            "differences between HA VPN and Dedicated Interconnect",
            "private DNS zones across peered VPCs",
            "a firewall policy hierarchy for several folders",
        ],
        "exc": "requests.exceptions.ConnectTimeout",
        "details": [
            "Load balancer: {lb} ({region})",
            "VPN tunnel: {vpn}, peer address {ip}",
            "Client IP: {ip}",
            "Backend instance group in {zone}",
            "Project number: {project_number}",
        ],
        "errors": {
            "P1": [
                (
                    "502 Bad Gateway from external HTTPS load balancer {lb}: backend service has 0 healthy backends",
                    "HTTP 502",
                ),
                (
                    "Cloud VPN tunnel {vpn} to {ip} is DOWN; all traffic to on-prem is dropped",
                    "tunnel DOWN",
                ),
                (
                    "Connection timed out to {ip}:443 for every client; VPC firewall rules were not changed",
                    "ETIMEDOUT",
                ),
            ],
            "P2": [
                (
                    "Cloud NAT OUT_OF_RESOURCES: port allocation failed for VM in {zone}, dropped packets rising",
                    "OUT_OF_RESOURCES",
                ),
                (
                    "DEADLINE_EXCEEDED on calls to {ip}:8443; p99 latency is 4.2s",
                    "DEADLINE_EXCEEDED",
                ),
                ("Cloud DNS SERVFAIL for internal zone corp.internal, intermittently", "SERVFAIL"),
                ("HTTP 504 Gateway Timeout from {lb} for roughly {pct}% of requests", "HTTP 504"),
            ],
            "P3": [
                (
                    "Firewall rule denied egress to {ip}; we do not know which rule to relax",
                    "firewall denied",
                ),
                (
                    "Cloud NAT shows ALLOCATION_FAILED in the logs once in a while, though traffic is fine",
                    "ALLOCATION_FAILED",
                ),
            ],
        },
        "traces": [
            "$ curl -v https://{ip}/healthz\n"
            "*   Trying {ip}:443...\n"
            "* connect to {ip} port 443 failed: Connection timed out\n"
            "curl: (28) Failed to connect to {ip} port 443 after 130000 ms: Connection timed out",
            "Traceback (most recent call last):\n"
            '  File "/app/clients/upstream.py", line {line}, in call_backend\n'
            "    resp = session.get(url, timeout=(3.05, 10))\n"
            "{exc}: HTTPSConnectionPool(host='{ip}', port=443): Max retries exceeded ({err})",
        ],
    },
    "Vertex_AI_ML": {
        "services": [
            "Vertex AI online prediction",
            "Vertex AI custom training",
            "Vertex AI Pipelines",
            "Vertex AI Feature Store",
            "Vertex AI text embedding API",
            "Vertex AI hyperparameter tuning",
        ],
        "topics": [
            "custom containers versus prebuilt serving images",
            "batching requests for the text embedding API",
            "versioning models in the Model Registry",
            "scheduling retraining with Vertex AI Pipelines",
            "monitoring feature skew on deployed endpoints",
        ],
        "exc": "google.api_core.exceptions.ResourceExhausted",
        "details": [
            "Endpoint ID: {endpoint_id}",
            "Custom job: {vertex_job}",
            "Region: {region}",
            "Project number: {project_number}",
            "Machine type: n1-standard-8 with 1 x NVIDIA_TESLA_T4",
        ],
        "errors": {
            "P1": [
                (
                    "Endpoint {endpoint_id} returns HTTP 500 INTERNAL for 100% of online predictions; ModelServerError: container crashed on startup",
                    "ModelServerError",
                ),
                (
                    "UNAVAILABLE: Endpoint {endpoint_id} has 0 deployed replicas after a failed rollout",
                    "UNAVAILABLE",
                ),
                (
                    "RESOURCE_EXHAUSTED: all online prediction requests rejected with HTTP 429 for {minutes} minutes",
                    "RESOURCE_EXHAUSTED",
                ),
            ],
            "P2": [
                (
                    "RESOURCE_EXHAUSTED: Quota exceeded for aiplatform.googleapis.com/online_prediction_requests_per_base_model. HTTP 429",
                    "RESOURCE_EXHAUSTED",
                ),
                (
                    "Custom training job {vertex_job} failed: out of memory in worker-pool0, exit code 137",
                    "exit code 137",
                ),
                (
                    "FAILED_PRECONDITION: Hyperparameter tuning trial 7 failed: GPU quota exceeded for NVIDIA_TESLA_T4 in {region}",
                    "FAILED_PRECONDITION",
                ),
                (
                    "textembedding-gecko returned HTTP 429 RESOURCE_EXHAUSTED during batch embedding",
                    "HTTP 429",
                ),
            ],
            "P3": [
                (
                    "INVALID_ARGUMENT: Request payload size exceeds the limit: 1572864 bytes",
                    "INVALID_ARGUMENT",
                ),
                (
                    "FAILED_PRECONDITION: the model artifact URI is not in the same region as the endpoint",
                    "FAILED_PRECONDITION",
                ),
            ],
        },
        "traces": [
            "Traceback (most recent call last):\n"
            '  File "/app/serving/client.py", line {line}, in predict\n'
            "    response = endpoint.predict(instances=instances)\n"
            '  File "/usr/local/lib/python3.12/site-packages/google/cloud/aiplatform/models.py", line 2412, in predict\n'
            "    return self._prediction_client.predict(request=request)\n"
            "{exc}: 429 {err}",
        ],
    },
}

# --------------------------------------------------------------------------------------
# Out-of-distribution content for the drift batch: new products, new error enums, new jargon.
# --------------------------------------------------------------------------------------
DRIFT_OPENERS = {
    "P1": [
        "Our agentic RAG assistant on {service} is dead in prod and every tool call is bombing out.",
        "Hard down: {service} behind our LLM gateway returns nothing for any tenant.",
        "Complete meltdown of the {service} fleet; the copilot is unreachable for all customers.",
    ],
    "P2": [
        "Token throughput on {service} fell by {pct}% and some agent runs time out, but it is limping along.",
        "Flaky behaviour from {service}; a few multi-agent workflows stall mid-run.",
        "Cold starts for {service} got much slower after the latest rollout.",
    ],
    "P3": [
        "Curious how to wire {service} into our existing setup. What is the recommended pattern for {topic}?",
        "Design question about {service}: {topic}.",
        "Planning a proof of concept with {service}; can someone explain {topic}?",
    ],
}
DRIFT_SUBJECTS = {
    "P1": [
        "{service} fully down, {error_code} everywhere",
        "Agent platform outage: {error_code}",
        "{service} unusable in {region}",
    ],
    "P2": [
        "{service} flaky: {error_code}",
        "Agent latency regression on {service}",
        "Sporadic {error_code} from {service}",
    ],
    "P3": [
        "How should we approach {topic}?",
        "{service}: {topic}",
        "Design review: {topic}",
    ],
}
DRIFT_IMPACT = {
    "P1": [
        "Every tenant of our copilot is hosed, the pager is melting and leadership is watching the dashboard.",
        "Zero successful agent runs right now; the whole assistant product is dark.",
    ],
    "P2": [
        "Evals regress and a share of agent runs need a manual rerun, though the platform mostly holds.",
        "Users report sluggish copilots; guardrails still hold and nothing is lost.",
    ],
    "P3": [
        "Purely exploratory, we have a sandbox tenant only and zero deadlines.",
        "Happy to wait for a written answer; nothing is live yet.",
    ],
}
DRIFT_SIGNOFF = "Cheers,\n-- {first} (platform guild)\nping me at {email}"
DRIFT_DETAILS = [
    "Resource: {drift_res}",
    "Agent ID: {agent_id}",
    "Region: {region}",
    "Tracking ID: {operation}",
    "Project number: {project_number}",
    "Tenant mesh: ambient mode with waypoint proxies enabled",
]
DRIFT_AREA_SPECS: dict[str, dict] = {
    "BigQuery_Analytics": {
        "services": [
            "BigQuery Iceberg tables",
            "Dataplex Universal Catalog",
            "BigQuery vector search index",
        ],
        "topics": [
            "managed Iceberg table compaction",
            "semantic search over catalog metadata",
            "agent-driven data quality rules",
        ],
        "errors": [
            (
                "ICEBERG_METADATA_STALE: snapshot id mismatch for table {table} in {dataset}",
                "ICEBERG_METADATA_STALE",
            ),
            (
                "GROUNDING_SOURCE_UNAVAILABLE: vector index {vindex} is not queryable",
                "GROUNDING_SOURCE_UNAVAILABLE",
            ),
        ],
    },
    "GKE_Kubernetes": {
        "services": [
            "GKE Autopilot compute classes",
            "Cloud Service Mesh ambient",
            "GKE Inference Gateway",
        ],
        "topics": [
            "compute class fallback priorities",
            "ambient mode waypoint sizing",
            "model-aware load balancing for vLLM pods",
        ],
        "errors": [
            (
                "HYPERDISK_IOPS_THROTTLED on volume {hd} attached to pod {pod}",
                "HYPERDISK_IOPS_THROTTLED",
            ),
            (
                "AXION_C4A_QUOTA_EXHAUSTED in {region} while scaling compute class arm-general",
                "AXION_C4A_QUOTA_EXHAUSTED",
            ),
        ],
    },
    "IAM_Security": {
        "services": ["Model Armor", "Agent Identity", "Privileged Access Manager"],
        "topics": [
            "prompt injection templates per tenant",
            "agent-to-agent trust boundaries",
            "just-in-time entitlements for agent tools",
        ],
        "errors": [
            (
                "MODEL_ARMOR_POLICY_VIOLATION: prompt blocked by template sanitize-prod-v3",
                "MODEL_ARMOR_POLICY_VIOLATION",
            ),
            (
                "A2A_HANDSHAKE_FAILED: remote agent card signature invalid for {agent_id}",
                "A2A_HANDSHAKE_FAILED",
            ),
        ],
    },
    "Cloud_Networking": {
        "services": [
            "Private Service Connect interfaces",
            "Cloud Service Mesh ambient",
            "Cross-Cloud Interconnect",
        ],
        "topics": [
            "producer-initiated PSC interfaces",
            "multi-cloud agent traffic routing",
            "L7 policies for MCP servers",
        ],
        "errors": [
            (
                "PSC_INTERFACE_ATTACH_FAILED: network attachment {na} rejected by producer",
                "PSC_INTERFACE_ATTACH_FAILED",
            ),
            (
                "MCP_TOOL_TIMEOUT: tool call lookup_inventory exceeded 30s via waypoint proxy",
                "MCP_TOOL_TIMEOUT",
            ),
        ],
    },
    "Vertex_AI_ML": {
        "services": ["Gemini Enterprise Agent Platform", "TPU v6e Trillium", "Agent Engine"],
        "topics": [
            "long-context prompt caching",
            "multi-agent orchestration with the Agent Development Kit",
            "LLM-as-judge evaluation pipelines",
        ],
        "errors": [
            (
                "TPU_SLICE_PREEMPTED: v6e-64 slice reclaimed during training step 18240",
                "TPU_SLICE_PREEMPTED",
            ),
            (
                "CONTEXT_WINDOW_EXCEEDED: 1048576 tokens requested, limit is 1000000",
                "CONTEXT_WINDOW_EXCEEDED",
            ),
            (
                "AGENT_ENGINE_SESSION_EVICTED: session store at capacity for {agent_id}",
                "AGENT_ENGINE_SESSION_EVICTED",
            ),
        ],
    },
}
DRIFT_TRACE = (
    "Traceback (most recent call last):\n"
    '  File "/srv/agents/orchestrator.py", line {line}, in run_agent\n'
    "    result = await runner.run_async(session_id=session_id, new_message=msg)\n"
    '  File "/srv/agents/tools/mcp_client.py", line {line}, in call_tool\n'
    "    raise McpToolError(code)\n"
    "agentkit.errors.McpToolError: {err}"
)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _hex(rng: random.Random, n: int) -> str:
    return f"{rng.randrange(16**n):0{n}x}"


def _ip(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.5:
        return f"10.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
    if kind < 0.65:
        return f"172.{rng.randint(16, 31)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
    if kind < 0.8:
        return f"192.168.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
    return f"{rng.choice([34, 35, 104])}.{rng.randint(1, 254)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"


def _context(rng: random.Random) -> dict:
    """Per-ticket values substituted into templates."""
    company = rng.choice(COMPANIES)
    project_id = f"{company}-{rng.choice(ENVS)}-{rng.randint(1000, 9999)}"
    region = rng.choice(REGIONS)
    first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
    app = rng.choice(APPS)
    project_number = rng.randint(10**11, 10**12 - 1)
    return {
        "project_id": project_id,
        "project_number": project_number,
        "region": region,
        "zone": f"{region}-{rng.choice('abc')}",
        "ip": _ip(rng),
        "email": f"{first}.{last}@{company}.com",
        "first": first.title(),
        "last": last.title(),
        "sa": f"svc-{rng.choice(['etl', 'api', 'ml', 'deploy'])}@{project_id}.iam.gserviceaccount.com",
        "bq_job": f"bquxjob_{_hex(rng, 8)}_{_hex(rng, 11)}",
        "vertex_job": f"projects/{project_number}/locations/{region}/customJobs/{rng.randint(10**18, 10**19 - 1)}",
        "endpoint_id": rng.randint(10**18, 10**19 - 1),
        "cluster": f"{rng.choice(ENVS)}-gke-{region}",
        "namespace": rng.choice(NAMESPACES),
        "app": app,
        "pod": f"{app}-{_hex(rng, 9)}-{_hex(rng, 5)}",
        "operation": f"operation-{rng.randint(1_600_000_000_000, 1_790_000_000_000)}-{_hex(rng, 12)}",
        "dataset": rng.choice(DATASETS),
        "table": rng.choice(TABLES),
        "role": rng.choice(ROLES),
        "lb": f"lb-{company}-{rng.randint(1, 40)}",
        "vpn": f"vpn-tunnel-{rng.randint(1, 8)}",
        "hex": _hex(rng, 8),
        "minor": rng.randint(27, 32),
        "build": rng.randint(1_000_000, 1_999_999),
        "line": rng.randint(18, 640),
        "minutes": rng.randint(5, 180),
        "pct": rng.choice([5, 10, 15, 25, 40]),
        "vindex": f"projects/{project_number}/locations/{region}/indexEndpoints/{rng.randint(10**15, 10**16 - 1)}",
        "hd": f"hyperdisk-{_hex(rng, 8)}",
        "na": f"psc-attach-{_hex(rng, 6)}",
        "agent_id": f"agent-{_hex(rng, 10)}",
        "drift_res": f"projects/{project_number}/locations/{region}/reasoningEngines/{rng.randint(10**15, 10**16 - 1)}",
    }


def _language_tier(rng: random.Random, tier: str) -> str:
    """Occasionally describe urgency in the language of a neighbouring tier."""
    if rng.random() >= LANGUAGE_NOISE:
        return tier
    neighbours = {"P1": ["P2"], "P2": ["P1", "P3"], "P3": ["P2"]}[tier]
    return rng.choice(neighbours)


def _plan(n: int, rng: random.Random) -> list[tuple[str, str]]:
    """Exact (area, severity) quotas, shuffled: balanced areas, 20/40/40 severities."""
    base, extra = divmod(n, len(AREAS))
    plan: list[tuple[str, str]] = []
    for idx, area in enumerate(AREAS):
        k = base + (1 if idx < extra else 0)
        n_p1 = round(k * SEVERITY_SHARE[0])
        n_p2 = round(k * SEVERITY_SHARE[1])
        n_p3 = k - n_p1 - n_p2
        plan += [(area, SEVERITIES[0])] * n_p1
        plan += [(area, SEVERITIES[1])] * n_p2
        plan += [(area, SEVERITIES[2])] * n_p3
    rng.shuffle(plan)
    return plan


def _compose(
    rng: random.Random,
    spec: dict,
    area: str,
    severity: str,
    *,
    drift: bool,
    i: int,
    created: datetime,
) -> dict:
    tier = severity[:2]
    lang = _language_tier(rng, tier)
    ctx = _context(rng)
    ctx["service"] = rng.choice(spec["services"])
    ctx["topic"] = rng.choice(spec["topics"])

    # Errors: P3 tickets quote an error only about half the time; errors cross tiers 30% of the time.
    include_error = tier != "P3" or rng.random() < 0.55
    if drift:
        pool = spec["errors"]
        include_error = include_error or rng.random() < 0.5
    else:
        err_tier = tier if rng.random() >= 0.30 else rng.choice(["P1", "P2", "P3"])
        pool = spec["errors"][err_tier]
    err_msg, err_code = rng.choice(pool)
    err_msg = err_msg.format(**ctx)
    ctx["error_code"] = err_code

    subjects = (DRIFT_SUBJECTS if drift else SUBJECTS)[lang]
    subjects = [s for s in subjects if include_error or "{error_code}" not in s]
    subject = rng.choice(subjects).format(**ctx)

    openers = (DRIFT_OPENERS if drift else OPENERS)[lang]
    parts = [rng.choice(openers).format(**ctx)]

    detail_templates = DRIFT_DETAILS if drift else spec["details"]
    details = rng.sample(detail_templates, k=rng.randint(2, 3))
    parts.append("\n".join(d.format(**ctx) for d in details))

    if include_error:
        parts.append(f"{rng.choice(ERROR_INTROS)}\n{err_msg}")
        trace_p = 0.45 if tier != "P3" else 0.10
        if rng.random() < trace_p:
            trace = DRIFT_TRACE if drift else rng.choice(spec["traces"])
            parts.append(trace.format(exc=spec.get("exc", ""), err=err_msg, **ctx))

    if rng.random() < 0.7:
        parts.append(rng.choice((DRIFT_IMPACT if drift else IMPACT)[tier]))
    if rng.random() < 0.6:
        signoff = DRIFT_SIGNOFF if drift else "Thanks,\n{first} {last}\n{email}"
        parts.append(signoff.format(**ctx))

    return {
        "ticket_id": f"{'DRF' if drift else 'TCK'}-{i + 1:06d}",
        "created_at": created.isoformat().replace("+00:00", "Z"),
        "product_area": area,
        "severity": severity,
        "subject": subject,
        "body": "\n\n".join(parts),
    }


def generate_tickets(n: int = N_TICKETS, seed: int = SEED) -> list[dict]:
    """In-distribution training/evaluation tickets."""
    rng = random.Random(seed)
    start = datetime(2026, 1, 5, 8, 0, tzinfo=UTC)
    rows = []
    for i, (area, severity) in enumerate(_plan(n, rng)):
        created = start + timedelta(minutes=17 * i + rng.randint(0, 9))
        rows.append(
            _compose(rng, AREA_SPECS[area], area, severity, drift=False, i=i, created=created)
        )
    return rows


def generate_drift_batch(n: int = N_DRIFT, seed: int = SEED + 1) -> list[dict]:
    """Tickets using terminology the classifier has never seen."""
    rng = random.Random(seed)
    start = datetime(2026, 9, 1, 8, 0, tzinfo=UTC)
    rows = []
    for i, (area, severity) in enumerate(_plan(n, rng)):
        # Drift specs hold a flat error list (not split by tier); see _compose(drift=True).
        created = start + timedelta(minutes=23 * i + rng.randint(0, 9))
        rows.append(
            _compose(rng, DRIFT_AREA_SPECS[area], area, severity, drift=True, i=i, created=created)
        )
    return rows


def select_sample(tickets: list[dict], n: int = N_SAMPLE) -> list[dict]:
    """Stratified, deterministic sample: n/5 per area, every severity represented."""
    per_area = max(n // len(AREAS), len(SEVERITIES))
    sample: list[dict] = []
    for area in AREAS:
        rows = [t for t in tickets if t["product_area"] == area]
        picked = [next(r for r in rows if r["severity"] == sev) for sev in SEVERITIES]
        for r in rows:
            if len(picked) >= per_area:
                break
            if r not in picked:
                picked.append(r)
        sample.extend(picked[:per_area])
    return sample[:n]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=here, help="Directory for generated files")
    parser.add_argument("--n-tickets", type=int, default=N_TICKETS)
    parser.add_argument("--n-drift", type=int, default=N_DRIFT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    tickets = generate_tickets(args.n_tickets, args.seed)
    drift = generate_drift_batch(args.n_drift, args.seed + 1)
    sample = select_sample(tickets)

    write_jsonl(args.out_dir / "raw" / "tickets.jsonl", tickets)
    write_jsonl(args.out_dir / "drift_batch.jsonl", drift)
    write_jsonl(args.out_dir / "sample_tickets.jsonl", sample)
    print(
        f"wrote {len(tickets)} tickets, {len(drift)} drift rows, {len(sample)} sample rows "
        f"to {args.out_dir}"
    )


if __name__ == "__main__":
    main()

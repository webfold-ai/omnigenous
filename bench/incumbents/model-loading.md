# Model loading and Kubernetes evidence

## Verified CPU loading

Use `peregrine_modeling::tensorizer::restore` for an owned batch,
`restore_into` for disjoint caller-owned buffers or `restore_each` to stage
one weight at a time. Supply an absolute, trusted reader path, a snapshot
from Caretaker, independent object and index digests and ordered weight
specifications. Keep the worker deadline active. Only publish the model
and send receipts to Nexus after successful return. The callback can
observe a valid prefix of a failing batch. Discard its staged state on
error. The direct API clears all slots on error.

The staging APIs select IOTADB_TENSOR_STREAM=1 in the child. Older readers
still work but buffer the whole output. With webfold-ai/iotadb#71 the reader
reuses one output vector. Each process still hashes the whole object once.
These paths support flat F32, F16 and BF16 Tensorizer weights. They do not
parse SafeTensors.

## Reader experiment

CoreWeave Tensorizer 2.12.1 serialized sixteen named F32 vectors w0 through w15.
Vector i contained arange(262144) + i. The resulting file was 17,040,647
bytes. Five pairs ran buffered then streamed on the same CPU host during
a build. Each process read a fresh handle. The Python consumer verified
each 1 MiB read with hashlib. Times below include startup and verification.
The isolated build used the iotaDB Index and reader with Apeiron SHA-256
and a whole-file read adapter for sha256_file. These timings measure the
reader and consumer, excluding Omnigenous and model initialization.

| Pair | Buffered first ms | Stream first ms | Buffered total ms | Stream total ms |
|---|---:|---:|---:|---:|
| 1 | 846 | 273 | 1489 | 1353 |
| 2 | 1612 | 406 | 2749 | 2422 |
| 3 | 1008 | 1147 | 2076 | 2264 |
| 4 | 2288 | 1124 | 2900 | 2945 |
| 5 | 1098 | 520 | 1964 | 1459 |

The output vector held at most 1 MiB of live tensor bytes in streaming mode
versus 16 MiB in buffered mode. This excludes file hashing, index, pipe and
allocator capacity. Two runs regressed in total time. Repeat on an idle host
with randomized order before setting a throughput threshold.

[fastsafetensors](https://github.com/foundation-model-stack/fastsafetensors/blob/main/docs/overview.md)
provides a useful GPU comparator. Measure matched logical tensors, dtype,
shard placement, storage, cold and warm cache, host RSS, device memory,
first verified tensor and first request. Separate file verification,
transfer and first inference. Direct CPU destinations still cross a pipe.
No GPU Direct Storage, DLPack or GPU sharding result is claimed here.

## Kubernetes evidence boundaries

Use the [CNCF checklist](https://github.com/cncf/k8s-ai-conformance/blob/main/docs/AIConformance-1.37.yaml)
only on a matching 1.37 cluster. Record cluster version, accelerator,
driver and runtime, workload image digest, exact test revision and raw
evidence paths. Base Kubernetes conformance is a prerequisite. Every row
is unverified until exercised on a cluster. Preserve the upstream conditions
on autoscaling. Run [upstream tests](https://github.com/kubernetes-sigs/ai-conformance/tree/main/test)
where available and attach manual evidence where required.

| Required ID | Evidence to collect |
|---|---|
| ai_inference | Gateway API routing and traffic management against a deployed inference endpoint |
| gang_scheduling | A distributed job held until all resources are available and admitted together |
| cluster_autoscaling | Accelerator node group scale up and down where provided |
| pod_autoscaling | HPA replica changes for accelerator workloads where supported |
| accelerator_metrics | Exporter discovery and per-device samples during load |
| ai_service_metrics | Scraped workload metrics under inference-perf load |
| secure_accelerator_access | Assigned device access and denied unassigned access in isolated pods |
| robust_controller | Complex AI operator installation, CRD reconciliation and recovery |

Use gpu-operator.sh and k8s-launch-kit.sh for supplementary driver and
fabric records. The other recommended areas cover sharing, virtualization,
advanced inference ingress, disaggregated inference and sandboxing. A local
loader test supplies no cluster conformance evidence.

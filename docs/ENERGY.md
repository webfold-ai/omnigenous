# Measured energy in the harness

`webtrain-harness` fills `RunRecord.energy` for `local` and `ssh` arms when the machine the arm runs on has a source it can
read. The code is `webtrainer-harness/src/energy.rs` (std only). The design is the window technique of modelfold's
`examples/energy_bracket.rs`: read a cumulative counter before the arm, read it after, take the difference. The device
modules and the wraparound rule come from `docs/research/zeus.md` (sections 4 and 6); nothing is copied from Zeus.

```sh
webtrain-harness energy probe     # which sources work on this host, or "none available"
```

## Sources

| Label (the record's `method`) | Reads | Domains | Counter or sampled | Wrap |
|---|---|---|---|---|
| `rapl` | powercap sysfs, `/sys/class/powercap/intel-rapl:*/energy_uj` (Intel, and AMD Zen through the same driver) | each `package-N`, and its `dram` sub-zone | counter | `max_energy_range_uj`, per zone |
| `nvml-counter` | `nvidia-smi --query-gpu=index,total_energy_consumption --format=csv,noheader,nounits` (millijoules, since the driver loaded) | `gpuN` | counter | none (u64) |
| `smi-sampled` | `nvidia-smi --query-gpu=index,power.draw --format=csv,noheader,nounits`, sampled on an interval, trapezoid rule | `gpuN` | sampled | none (integrated) |
| `amd-smi-counter-unverified` | `amd-smi metric --energy` (`TOTAL_ENERGY_CONSUMPTION: 131.426 J`) | `gpuN` | counter | none known |

`smi-sampled` is used only when `nvml-counter` fails on this host (an older board or driver, `[N/A]`, a field the driver does
not know). The two NVIDIA sources are one group, so the board is never counted twice. `rapl` counts the `package-N` zones and
their `dram` sub-zone and leaves out `core`, `uncore` (inside the package) and `psys` (contains the package). Every source that
works contributes; the record's `method` is their labels joined by `+` (`rapl+nvml-counter`), `coverage` is the list of domains
that were summed, and the record's env carries `energy_kind` = `counter`, `sampled` or `mixed`.

Units: every counter is converted to microjoules at the source (NVML millijoules times 1000, amd-smi joules times 10^6), differences
are taken in integers, and `total_joules` is the sum over domains divided by 10^6. `wall_s` is the window's own clock, from the
first reading to the last.

## What a reading is, and is not

* A reading is never zero for want of a source: with none, `energy` stays `None`, and `webtrain-harness energy probe` says
  `none available`. This box (no GPU, no powercap) prints exactly that.
* A counter that goes backwards is a wrap only if the source states a range, both readings are inside it, and the draw the wrap
  implies is at most 10 kW for the domain; otherwise the window is an **error reading** and the field stays `None` with the
  reason on stderr. A counter that did not move at all over a window of a second or more is called stuck, not zero joules.
* The wrap is added once. A counter that wrapped twice inside one window reads low; the 10 kW bound catches the cases where it
  would read absurdly, not all of them. RAPL's range is tens of minutes to hours under load, so a run longer than that needs the
  keepalive reader zeus.md section 6 describes; this window has none.
* Over ssh the same commands run on the remote host through the existing `Transport` (one connection per command), so nothing
  is read on the harness machine. Sampling over ssh is every 5 s, locally every 1 s.
* The existing `energy_pue` field is separate and untouched; a reading is the device's, before any PUE.

## Accuracy

* RAPL covers the CPU package and DRAM, not the wall socket, the fans, the disks or the GPU. Reading `energy_uj` needs root on
  current kernels (a permission refusal is reported as the reason the source is unavailable). Inside a container the tree is
  often masked.
* NVML covers the board (GPU, its memory, board losses it can see), not the host. It is a counter the driver maintains; it
  resets when the driver reloads, which shows as a backwards counter and an error reading.
* `sampled` is not a counter. It misses what happens between samples, `power.draw` is itself a short average the driver
  reports (published work finds some boards sample power for only part of the time), and a window shorter than the
  interval has only its two end samples. Treat `smi-sampled` and `mixed` as estimates of measured power, not as a meter.
* The arm's window includes its own startup, and on a shared host other tenants' load. Per-token or per-step energy wants the
  difference method (two sizes of the same run), as in `energy_bracket.rs`.

## Verified and unverified

Verified by tests against fakes, named as fakes in the test code (scripted command output, a fake sysfs tree under a temp dir, a
fake transport): the wrap arithmetic, the backwards-counter refusal, the plausibility bound, the trapezoid integral, window
bracketing, fallback order, the no-source case, the remote command line, the parsers for the shapes below.

Verified against documentation: the NVML energy counter is millijoules and monotonic (modelfold's `nvml` module, which calls
`nvmlDeviceGetTotalEnergyConsumption`, and its comment). The `amd-smi metric --energy` option exists (`-E, --energy: Amount of
energy consumed`, AMD SMI CLI documentation).

**Not verified, and no hardware on this box to run any of it:**

* The `nvidia-smi` query field name `total_energy_consumption` and its unit in `--query-gpu` mode. The NVIDIA nvidia-smi page
  (`docs.nvidia.com/deploy/nvidia-smi`) did not show it in the text retrieved; the name is from memory of
  `nvidia-smi --help-query-gpu`. If a driver rejects the field, the source reports the error and the sampled fallback takes over.
  Confirm with `nvidia-smi --help-query-gpu | grep -i energy` on a GPU host.
* `power.draw` in `--query-gpu` (the name is older than driver 525's `power.draw.average` and `power.draw.instant`; both
  exist in NVIDIA's text, `power.draw` itself was not seen there).
* The `amd-smi` parser. The only output found is a pasted older release in ROCm/amdsmi issue 22
  (`ENERGY:` then `TOTAL_ENERGY_CONSUMPTION: 131.426 J`). The current release's wording, a `--json` form, the counter's wrap and
  its resolution (the same issue shows a counter stuck at one value) were not found in AMD's documentation. Any other shape is
  refused, not guessed, and the label says `unverified`. `rocm-smi` has no parser: its energy output shape was not found, so it
  is not implemented.
* RAPL on a real host: the sysfs layout is the kernel's documented one and the tests build it, but no host here has it.
* No source has been run against a live arm, local or over ssh.

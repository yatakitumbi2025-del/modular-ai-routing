# Modular AI Routing Engine

Four small services. A prompt goes in, a semantic router decides which kernel it
means, a blocked compute engine executes it, and a telemetry layer says what
happened. Runs on a phone under Termux.

| Service | Port | Job |
|---|---|---|
| `control_center.py` | 5000 | API gateway, orchestration, serves the web UI |
| `frontend.py` | 8080 | Intent router — prompt to route, nothing else |
| `compute_engine.py` | 9000 | Async job runner with blocked, memory-bounded kernels |
| `response_layer.py` | 7000 | Formats results, keeps run history |

## Run it

```bash
pip install -r requirements.txt      # on Termux: pkg install python-numpy first
./run_all.sh                         # one process, all four services
./run_all.sh --split                 # one process per service
```

Open `http://localhost:5000`. Stop with `./stop_all.sh` — not `Ctrl+Z`, which
only suspends the foreground job and leaves the ports bound.

Optional, for real semantic routing instead of the lexical fallback:

```bash
export JINA_API_KEY=your_key_here
./stop_all.sh && ./run_all.sh
```

Check everything works:

```bash
python3 smoke_test.py      # 13 checks, including kernel correctness
```

## What changed from the first draft, and why

**The API key was hardcoded in the source.** Now read from `JINA_API_KEY`, and
missing means the router falls back to lexical scoring rather than failing.
Every response reports which mode produced it.

**`debug=True` on `0.0.0.0` is a remote shell.** The Werkzeug debugger exposes an
interactive console to anyone on the same Wi-Fi. Debug is off, and the default
bind is `127.0.0.1`. Set `MAR_BIND_HOST=0.0.0.0` when you actually want LAN access.

**The embedding was computed and then ignored.** The draft called Jina, threw the
vector away, and assigned `routing_destination` from a constant. Routing is now
cosine similarity against per-route description embeddings, with the same guard
shape as the packs router: an absolute threshold, plus a margin test so a near-tie
reports as `ambiguous` instead of being silently picked. Route embeddings are
cached to `.cache/`, keyed by a hash of the descriptions — edit `routes.json` and
the cache invalidates itself.

Descriptions in `routes.json` are task-shaped: they list the questions a user
would actually ask, not abstract prose about what the route is.

**Every call blocked on the one below it.** The chain was control center to
router to compute to telemetry, all synchronous, with a timeout on only one of
the four hops. A long compute would time out the whole chain. Compute now returns
a job id immediately and runs on a background thread; the browser polls. The
router no longer dispatches at all, so it stays a pure function of prompt to
route and can be tested alone. Every inter-service call has a `(connect, read)`
timeout.

**`matrix_size**3` was not an operation count, and the arrays would not fit.**
A matmul is `2n³` floating-point operations, not `n³`, and a 16384² float32 array
is 1 GB — three of them are not happening on a phone. The kernel is blocked:
sub-blocks are generated on demand from a seeded RNG, multiplied, accumulated,
and discarded. Memory is `O(block²)` regardless of `n`.

Measured here on a 16384 job — a notional 2.1 GB per matrix:

```
RSS 65 MB | 0.98% | 8.590e+10 FLOP | 68.3 GFLOP/s
RSS 65 MB | 3.03% | 2.663e+11 FLOP | 70.4 GFLOP/s
RSS 65 MB | 6.05% | 5.326e+11 FLOP | 70.4 GFLOP/s
```

Flat memory, real arithmetic. `smoke_test.py` checks the blocked result against
the full matrix product it claims to compute (relative error 2.7e-11) — without
that test the reported numbers would just be a counter incrementing.

## Memory

The arithmetic was never the expensive part. Measured here:

```
single process   65 MB      one Python, one numpy, one OpenBLAS
split processes 167 MB      four of each
```

So four interpreters cost 100 MB more than the entire working set of a
trillion-operation job. Single process is the default for that reason; `--split`
exists for when you want a service to fail, restart or profile independently.

Peak working set for one job, and the reason those constants are what they are:

| Kernel | Peak | Why |
|---|---|---|
| `matmul` | `20 × block²` | two input blocks and a product temp at float32, plus a float64 accumulator |
| `elementwise` | `16 × chunk` | input, temp, result |
| `montecarlo` | `24 × chunk` | x, y, two squares, comparison mask |

At block 512 that's 5 MB; at 1024, 21 MB; at 2048, 84 MB. Chunked kernels are
the greedier ones — the default 4,000,000-element chunk is 64 MB.

Every job is measured against a budget before it starts. The budget is a quarter
of what `/proc/meminfo` says is *available* — not of total RAM, because on a
phone the difference is everything else you have open. Anything over is halved
until it fits and the adjustment is reported, rather than left to raise
`MemoryError` halfway through. Override with `MAR_MEM_BUDGET_MB`.

That budget is then divided by `MAR_WORKERS`, so each job is sized against its
own share. Sizing every job against the *full* budget independently would let
two workers each pass their own check and collectively blow through it — the
guard has to be cumulative to mean anything once concurrency is on. Dividing up
front is race-free: no shared counter, and the answer doesn't depend on what
happens to be running at submit time.

Concurrency is capped at `MAR_WORKERS` (default 1). Submitting twenty jobs costs
one job's memory; the rest queue and report their position.

Swap is reported alongside free RAM because "1 GB free" reads as healthy on a
device already paging heavily. Swap on a phone is flash: a hot working set that
lands there falls off a cliff rather than degrading gently, so treat swap
pressure as a hard limit, not a cushion.

## Autotune

Block size trades cache behaviour against memory, and the right value is a
property of the device. `Tune block for this device` times the same matmul at
256/512/1024/2048, skips anything over budget, and applies the winner:

```
chose 512 at 53.44 GFLOP/s
```

It runs through the same queue as everything else, so it never competes with a
job already running — which would have made the measurement meaningless.

## Scale

| `size` | Operations | Notes |
|---|---|---|
| 1024 | 2.1e9 | seconds |
| 2048 | 1.7e10 | |
| 4096 | 1.4e11 | |
| 8192 | 1.1e12 | the trillion |
| 16384 | 8.8e12 | |

Divide by your device's measured rate for a time estimate. Run a 1024 first and
read the throughput off the telemetry — a phone is typically 1–8 GFLOP/s, so a
trillion operations is minutes, not seconds. Long runs are cancellable.

Writing "about a trillion operations" in the prompt sizes the matrix to match;
the router parses the magnitude and converts it to the right parameter for
whichever kernel it picked. Anything you set explicitly overrides that.

## Kernels

- `matmul` — blocked dense matrix product, `2n³` operations
- `elementwise` — chunked scale-and-offset pass with a reduction, `3N`
- `montecarlo` — chunked pi estimation, roughly `4N`
- `autotune` — times the matmul across candidate block sizes
- `noop` — health probe, no arithmetic

Add a kernel by writing the function, registering it in `KERNELS`, and adding a
task-shaped route to `routes.json`. The embedding cache invalidates on its own.

## Configuration

All optional, all environment variables: `MAR_BIND_HOST`, `MAR_CONTROL_PORT`,
`MAR_ROUTER_PORT`, `MAR_COMPUTE_PORT`, `MAR_TELEMETRY_PORT`, `MAR_READ_TIMEOUT`,
`MAR_BLOCK`, `MAR_MAX_MATRIX_SIZE`, `MAR_ROUTE_THRESHOLD`, `MAR_MARGIN_FLOOR`,
`MAR_MARGIN_RATIO`, `MAR_LOG_LEVEL`, `MAR_WORKERS`, `MAR_MEM_BUDGET_MB`,
`MAR_MEM_BUDGET_FRACTION`.

## Tuning, measured

Two knobs matter and both are device-specific. `sweep.py` and
`worker_mode_test.py` measure them rather than guessing.

```bash
./stop_all.sh
python3 sweep.py --passes 24 --procs 1,2,3   # process-parallelism available?
python3 worker_mode_test.py --block 1536     # does the engine capture it?
```

Measured on one 8-core phone (3.5 GB RAM, ~1 GB free, already 1.4 GB into swap),
24 matmul passes of n=1536 per configuration, 173.9 GFLOP total:

| block | workers | BLAS | GFLOP/s |
|---|---|---|---|
| 512 | 1 | auto | 16.07 |
| 512 | 2 | auto | 20.47 |
| 1536 | 1 | auto | 21.54 |
| 1536 | 2 | pinned to 1 | 30.04 |
| **1536** | **2** | **auto** | **40.83** |

Three findings worth carrying to other devices, all of which contradicted a
reasonable prior:

**Block size determines whether concurrency helps at all.** At block 512 two
workers bought +27%; at 1536 they bought +90%. Small blocks mean the Python
scaffolding around each block — RNG construction, loop overhead, progress
bookkeeping — holds the GIL between short bursts of BLAS. Larger blocks make
compute dominate that overhead, so the threads actually overlap.

**Do not pin BLAS threads inside the engine.** Pinning cost 27% at the winning
configuration. It helps for *separate processes* (each would otherwise spawn a
full thread pool) but hurts for threads in one process, which share OpenBLAS's
pool and can spread across all cores.

**Two workers, then nothing.** Three showed no further gain and started paging.
Memory bandwidth saturates well before core count does.

Run the winner with:

```bash
MAR_WORKERS=2 MAR_BLOCK=1536 ./run_all.sh
```

Defaults stay at 1 worker and block 512 because they are safe on an unknown
device, including single-core ones. Measure before changing them; the numbers
above are one phone, not a law.

The `Tune block for this device` button measures block size under whatever
worker count the engine is currently running, so tune *after* setting
`MAR_WORKERS`, not before.

## Checkpoint recovery

Every completed row-band of a matmul is written to `data/checkpoints.db`. If the
process dies mid-run — OS reclaims memory, phone reboots, `stop_all.sh` at the
wrong moment — the next start-up finds it and marks it `interrupted`:

```bash
curl localhost:5000/api/resumable
curl -X POST localhost:5000/api/resume/<job_id>
```

Resume continues from the saved band with the saved partial checksum, not from
zero. Tested: killed a job at 10/16 bands, restarted, resumed — checksum matched
a clean full run bit for bit. `MAR_CHECKPOINT_EVERY` controls the write
frequency (default: every band).

Only `matmul` checkpoints. The chunked kernels (`elementwise`, `montecarlo`)
are commutative sums — cheap enough to just restart — so checkpointing them
would add write overhead for no real benefit.

## Cluster dispatch

`cluster_matmul` splits the same row-bands across peers instead of running them
all locally. A peer is a `worker_node.py` instance — nothing more than an HTTP
endpoint that computes whichever bands it's given, using the exact same
`matmul_kernel.py` functions the local engine uses. That shared kernel is what
makes the checksums match: a shard has to compute bit-for-bit what the local
engine would have computed for the same band, or sharding silently changes the
answer. Tested against a local-only run at the same size/block/seed — identical
checksum, `rel_diff=0.00e+00`.

If a peer fails to answer or errors mid-shard, its bands are reassigned to the
local kernel rather than failing the job — a dead device should cost
throughput, not correctness. Tested by killing a peer mid-cluster-run: same
exact checksum as the two-peer run.

### Emulated devices

```bash
./emulate_peers.sh 2       # two worker_node instances on 127.0.0.1:9100, :9101
```

The coordinator dispatches to these exactly as it would to real hardware — same
HTTP+JSON protocol, no code path difference. Develop and test the cluster
protocol solo, then repoint at real devices with no code change:

```bash
curl -X POST http://<coordinator-ip>:5000/api/cluster/register \
  -d '{"url":"http://<peer-ip>:9100"}'
```

Discovery is manual registration, not mDNS. That's deliberate: mDNS/zeroconf
usually means a C-extension dependency, and this project already spent real
time fighting a numpy/Termux ABI mismatch. Manual registration is five lines of
Flask with nothing new to install; mDNS is a reasonable upgrade later if you
want devices to find each other without a curl command.

Prompt the router directly instead of curling the compute engine — "distribute
this matrix multiply across my other devices" routes to `cluster_dense_matmul`
automatically once peers are registered.

## Known limits

Flask's development server is running these. It is fine for one operator on
loopback and wrong for anything else — put `gunicorn` in front before exposing it.
Run history persists to SQLite in `data/runs.db`; in-flight jobs do not, and die
with the process. There is no authentication, which is why the default bind is
loopback. Everything runs on CPU — numpy and OpenBLAS use the ARM cores, never
the GPU. Peer HTTP calls are plaintext with no auth — fine on a trusted home
network, not fine to expose past it. Zombie processes from a hard kill (SIGKILL)
can fool a naive PID-liveness check into thinking a dead process is still
running; `run_all.sh` now confirms the port actually answers before trusting
its pidfile, found by testing the checkpoint-recovery path against a real
`kill -9`.

# Run:ai launchers

Everything that starts a pod or a job on RCP. Both read `.env` at the repo root
(copy `.env.example`).

## Dev pod

```bash
runai/dev.sh            # start the interactive dev pod
runai/dev.sh --restart  # delete it and start a fresh one (kills tmux jobs in it)
runai/dev.sh --rebuild  # build + push the image from ./Dockerfile, then restart
```

## Simulations

```bash
runai/submit.py --list                                  # datasets, setups, defaults
runai/submit.py synthetic 1_baseline                    # one job
runai/submit.py synthetic all --seeds 42 43 44          # every setup x every seed
runai/submit.py tripclick-exp2 start_keys --max-events 50000
runai/submit.py amazon all --dry-run                    # print the runai commands only
runai/submit.py tripclick-exp2 vamana --tag beam16      # a variant: tripclick_exp2_vamana_beam16
runai/submit.py tripclick-exp1 all --concentration 10   # exp1 rebuilt with T*alpha = 10 (data tripclick_2m_exp1_c10)
```

`--concentration` (tripclick-exp1 only) picks the dataset rebuilt with that topic
concentration, `tripclick_2m_exp1_c<N>` (built: 5, 10, 20; see
`tripclick_datasets.md`), and adds `_c<N>` to the run name, e.g.
`tripclick_exp1_linear_mem_c10`.

One job per (setup, seed). Resources default per dataset and can be overridden
with `--cpu`, `--cpu-limit`, `--memory`, `--memory-limit`. `--metrics-window`
(default 1000) sets the rolling-metrics window for every dataset.

### Where results go

Every run is stored in `ZeroRAG-data/results/<run name>/seed<N>/`, with run names
`<dataset>_<setup>[_e<max events>][_<tag>]`:

| command | run name |
|---|---|
| `tripclick-exp2 vamana` | `tripclick_exp2_vamana` |
| `tripclick-exp2 vamana --max-events 50000` | `tripclick_exp2_vamana_e50000` |
| `tripclick-exp2 vamana --tag beam16` | `tripclick_exp2_vamana_beam16` |
| `synthetic 1_baseline` | `synthetic_1_baseline_e1000` (`_t<N>` for a trace seed other than 0) |
| `amazon 1_baseline --aggregate-peers 500` | `amazon_agg500_1_baseline` |

`--list` shows the name of every setup. Next to the simulation's `metrics.json`
and `run_manifest.json`, the job writes `run.json` (name, dataset, setup, tag,
seed, submit time).

Results are never replaced by accident: submitting a run and seed that already has
a `metrics.json` is refused, both by `submit.py` (when the NFS share is mounted) and
by the job itself. Pass `--overwrite` to replace them, or `--tag` for a variant.

`src/results.ipynb` reads runs back by name (`runs.select("tripclick_exp2_*")`).

### Moving old results

Runs from before this layout (under each dataset's own `results/` folder) are moved
with:

```bash
runai/migrate_results.py           # show old path -> new run name; changes nothing
runai/migrate_results.py --apply   # move them, leaving a link at each old path
```

| dataset          | data                                                  | setups |
|------------------|-------------------------------------------------------|--------|
| `synthetic`      | `ZeroRAG…/data/synthetic_large` (shuffled trace from `src/lab.ipynb`) | `1_baseline` … `5_baseline_vamana` |
| `amazon`         | `ZeroRAG-data/data/amazon/electronics/aggregate_<N>`  | same five |
| `tripclick-exp1` | `ZeroRAG-data/data/tripclick_2m_exp1`                 | `linear_memory`, `bucket_memory` |
| `tripclick-exp2` | `ZeroRAG-data/data/tripclick_2m_exp2`                 | `vamana`, `local_catapults`, `start_keys`, `skc_ppeer`, `skc_ppeer_near` |

### Adding a dataset or a setup

Setups are plain argument lists in `submit.py`. Add a setup to the dataset's
`setups` dict, or a new dataset as a function returning a `Dataset` and register
it in `DATASETS`. Flags every simulation shares are in
`COMMON_SIMULATION_ARGUMENTS`, so a dataset only lists what differs.

From a notebook, import it instead of shelling out:

```python
sys.path.insert(0, str(repo_root / "runai"))
import submit
submit.submit("synthetic", ["1_baseline"], seeds=[42], max_events=100)
```

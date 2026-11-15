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
```

One job per (setup, seed); results go to
`<data_dir>/results/[<sample>/]<setup>/seed<N>`. Resources default per dataset
and can be overridden with `--cpu`, `--cpu-limit`, `--memory`, `--memory-limit`.
`--metrics-window` (default 1000) sets the rolling-metrics window for every dataset.

| dataset          | data                                                  | setups |
|------------------|-------------------------------------------------------|--------|
| `synthetic`      | `ZeroRAG…/data/synthetic_large` (shuffled trace from `src/lab.ipynb`) | `1_baseline` … `5_baseline_vamana` |
| `amazon`         | `ZeroRAG-data/data/amazon/electronics/aggregate_<N>`  | same five |
| `tripclick-exp1` | `ZeroRAG-data/data/tripclick_2m_exp1`                 | `linear_memory`, `bucket_memory` |
| `tripclick-exp2` | `ZeroRAG-data/data/tripclick_2m_exp2`                 | `vamana`, `local_catapults`, `start_keys` |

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

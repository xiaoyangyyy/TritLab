![TritLab. Three physical keys marked minus, zero and plus.](docs/figures/tritlab.png)

<p align="center"><a href="README.md">简体中文</a> · <strong>English</strong> · <a href="https://github.com/xiaoyangyyy/TritLab/releases">Downloads</a> · <a href="docs/Architecture.md">Architecture</a> · <a href="scale/tables/summary.csv">Benchmark data</a></p>

# From a ternary CPU to a ternary Transformer

Step through a balanced ternary addition on an ordinary CPU. Give a handwritten-digit recognizer one more piece of feedback and watch it withdraw a decision. Then see what happens to memory, speed and accuracy when a Transformer's projection weights use the codes **−1, 0 and +1**.

**Download any one of the HTML files and open it in Chrome or Edge.** Each demo runs offline, without Python, a GPU or an API key. The interfaces and detailed research reports are in Chinese. The commands and tables below work independently of the interface.

| Experiment | Download | First thing to try |
| --- | --- | --- |
| Virtual machine and symbolic reasoning | [TritLab 0.5](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-0.5.html) | Give symbol S024 a single B vote. |
| Transformer, CNN and GNN | [TritLab Deep](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-Deep.html) | Select CNN, occlude part of a garment and compare predictions. |
| Weight precision and deployment budgets | [TritLab Scale](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-Scale.html) | Switch between equal parameter counts and equal file limits. |

![Three paths through TritLab. A TASM program adds two words, feedback changes a symbolic decision, and character models compare five weight formats.](docs/figures/paths-en.svg)

**Zero** plays a different role in each experiment. It is a digit in the VM, an unresolved conclusion in the knowledge base and a zero contribution to a dot product in the neural network. Separate controls help identify which mechanism changed the result.

## How can one vote change a decision?

The default image in [TritLab 0.5](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-0.5.html) is a handwritten 8. The encoder was trained with labels only for digits 0 through 7. Later, the system used unlabeled examples to add new prototypes, including **S024**.

![The actual symbol discovery view. A 32-dimensional representation of digit 8 matches S024 at 0.933 and the current rule selects A.](docs/figures/vm-demo.png)

1. The original dictionary rejects the image. The expanded one accepts S024 at a similarity of **0.933**, above the **0.803** threshold.
2. Select **调整这个符号的反馈**. S024 has two A votes and no B votes. With a uniform prior, the probability estimate for A is `(2 + 1) / (2 + 0 + 2) = 75%`, above the action threshold of `2/3`.
3. Click **B 反馈** once. The estimate drops to **60%**. The symbol still matches, but the policy defers. Click **撤回最近一次教学** to undo the vote.

Across 20 paired seeds, with 128 feedback events per run, expanding the dictionary improved action accuracy on new handwritten classes from **56.48% to 77.46%**. In a separate control, Boolean rules with validity flags and three-valued rules agreed in all 432,000 scenarios. These results support updating the dictionary. They do not establish a learning advantage for the number system itself.

[Experiment report](vm/docs/RESULTS-05.md) · [Knowledge base](vm/mind/knowledge.py) · [Symbol discovery](vm/mind/symbols.py)

## Does the ternary advantage grow with model size?

**The clearest gains are smaller files and lower decoding memory.** At matched parameter counts, the FP32-to-T3 file size ratio grows from **8.58× to 18.89×** as the model grows from 156,608 to 85,154,304 parameters. Training retains floating-point master weights, gradients and AdamW states, so training memory stays close to FP16.

![At 85.15M parameters, T3 uses 17.20 MiB on disk, 1,766.09 MiB for the training arena and 19.52 MiB for decoding. FP16 uses 162.42, 1,766.92 and 164.79 MiB respectively.](docs/figures/memory-en.svg)

### Equal parameter counts

Each model below has 85,154,304 parameters. Throughput is the median in characters per second over six runs on an RTX 3070 Laptop GPU. Lower test perplexity (PPL) means the model put more probability on the correct next characters overall.

| Format | Train ↑ | Prefill ↑ | Decode ↑ | PPL ↓ |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 9,904 | 30,920 | 866 | 7.524 |
| FP16 | **22,934** | **96,043** | 1,503 | 7.691 |
| INT8 | 22,352 | 88,344 | **2,182** | 7.626 |
| INT4 | 22,487 | 87,904 | 1,787 | 7.558 |
| T3 | 22,435 | 79,475 | 1,595 | **7.267** |

FP16 has the highest training and prefill rates at this size. INT8 leads single-stream decoding. T3 has the lowest point estimate for test PPL, but the paired intervals against all four baselines include zero.

### Equal storage limits

![Compared with FP16, T3 closes the test perplexity gap as model size grows at equal parameter counts. At equal storage limits the gap moves in the other direction. Whiskers show paired 95% intervals.](docs/figures/quality-en.svg)

The vertical axis is `(T3 PPL / FP16 PPL − 1) × 100%`. Values below zero favor T3. Both horizontal axes are logarithmic.

- **A 16 MiB file** fits 78.21M parameters in T3 or 4.11M in FP32. Their test perplexities are **7.323 and 6.538**, respectively. Every model receives the same 2,457,600 training targets, leaving fewer targets per parameter for the wider model.
- **At a validation target of PPL ≤ 5.5**, both T3 and INT4 qualify in all six runs. T3's median minimum file is about 19% smaller. It needs a wider network, with a training arena about 43% larger. Adjust the target under **学习曲线** in the Scale demo to explore this trade-off.

<details>
<summary><strong>Scale screenshot, measurement protocol and data</strong></summary>

![Scale dashboard with the five model formats, scaling curves and paired comparison.](docs/figures/scale-demo.png)

- This snapshot covers 10 common widths, 7 file limits, 5 formats and 6 seeds. One configuration appears in both comparisons, giving **504 distinct training runs**. Larger, incomplete comparisons and supplementary measurements are excluded.
- Three causal Transformer blocks, four heads, context length 64. Each run has 2,400 updates of 16 × 64 targets. The checkpoint with the lowest validation loss over 200-step intervals is evaluated after serialization. PPL is the geometric mean across seeds.
- T3 stores five projection codes per byte and a scale per output row. INT8, INT4 and T3 describe weight formats in the main experiment. Quantization-aware training uses FP16 inputs and FP32 accumulation. Prefill expands projections one at a time. Single-stream decoding reads packed weights directly and reuses a KV cache.
- Results are specific to a binary GPU and a short-context character task. They do not predict native ternary hardware efficiency, general cognition or the performance of fully trained language models.

[Report](scale/TritLab-Scale-Report.md) · [Protocol](scale/PROTOCOL.md) · [Summary](scale/tables/summary.csv) · [Paired estimates](scale/tables/paired.csv) · [Per-run data](scale/tables/individual.csv) · [Raw records](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-Scale-504.zip)

</details>

## Do training and post-training conversion give the same result?

Deep compares weight formats at matched architectures and training budgets. Converting an existing model and training with ternary weights yield very different results on Fashion-MNIST. On Cora the measured gap is just 0.03 percentage points.

| Task | FP32 | Direct conversion | Trained T3 |
| --- | ---: | ---: | ---: |
| Fashion-MNIST · CNN | 92.04% | 45.32% | 90.19% |
| Cora · graph convolutional network | 80.23% | 78.72% | 78.69% |

<details>
<summary><strong>CNN screenshot and calibration</strong></summary>

![Deep compares classification accuracy, file size and predictions under partial image occlusion.](docs/figures/deep-demo.png)

The converted, calibrated and ternary-trained CNN files are all **16,787 bytes**. Re-estimating batch normalization statistics on just 1,024 unlabeled training images recovers accuracy from 45.32% to 80.47%. Training with ternary weights reaches 90.19%.

[Deep report](deep/TritLab-Deep-Report.md) · [Scores](deep/results/scores.csv) · [618 models and evaluation data](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-Deep.zip)

</details>

## Run locally

Python 3.11 or later is sufficient for the VM, the score viewer and snapshot verification.

```sh
git clone https://github.com/xiaoyangyyy/TritLab.git
cd TritLab
python vm/run.py run vm/examples/add.tasm --exact --watch 2
python vm/run.py run vm/examples/decision.tasm --set 0=0 --trace
python scale/run.py show --width 1536
python scale/run.py show --kib 16384
python scale/verify_snapshot.py
```

The [addition program](vm/examples/add.tasm) loads 8 and 5. Register R2 becomes `000000+++`, meaning `9 + 3 + 1 = 13`. Look for `M[2] = 13` and `OUT [13]`. The [decision example](vm/examples/decision.tasm) skips the dot product and outputs `[0]` when the evidence at address 0 is unknown. Use `--step` to inspect individual instructions.

Install NumPy to try CPU inference and run the VM and Scale tests. Deep experiments also use PyTorch. GPU training requires a compatible CUDA toolchain.

```sh
python -m pip install -r scale/requirements.txt
python scale/run.py predict --mode T3 --prompt "The king " --length 24
python scale/run.py predict --mode INT4 --slot --length 12
python vm/run.py test
python scale/run.py test
python docs/figures/draw.py --check
```

The Deep test suite includes all 20 sets of symbolic reasoning fixtures. To run it from the same directory, install its separate dependencies.

```sh
python -m pip install -r deep/requirements.txt
python deep/tests.py
```

## Source and data

| Directory | Implementation | Data attribution |
| --- | --- | --- |
| [vm/](vm/) | [ISA](vm/docs/CPU.md) · [Training](vm/docs/NETWORK.md) · [Knowledge base](vm/docs/KNOWLEDGE.md) | [Digits](vm/data/NOTICE.md) · [Phone sensors](vm/data/HAR-NOTICE.md) |
| [deep/](deep/) | [Training and evaluation](deep/README.md) · [Protocol](deep/PROTOCOL.md) | [Text, images and citation graphs](deep/data/NOTICE.md) |
| [scale/](scale/) | [CUDA and CPU](scale/README.md) · [Integer paths](scale/ARITHMETIC.md) | [Corpus and schema](scale/DATA.md) |

Each module ships its own `check_files.py` and SHA-256 manifest. Full experiment archives and older versions are on the [releases page](https://github.com/xiaoyangyyy/TritLab/releases). To regenerate the figures from the checked CSV files, run `python docs/figures/draw.py`.

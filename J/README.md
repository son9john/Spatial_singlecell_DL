# Juxtaposition index J

**v0.6.0 · 2026-12-19 EST** · [Try six genes in a colorectal section](https://son9john.github.io/Spatial_singlecell_DL/assets/try-j.html) · [한국어로 실습하기](https://son9john.github.io/Spatial_singlecell_DL/assets/try-j.html?lang=ko)

Start with two aligned expression vectors and a spatial graph. A positive boundary J means opposing changes dominate across neighboring spots. A negative J means the changes tend to agree. Near zero, check for local contributions that cancel. Regional J measures shared neighborhoods. The signed evidence map locates strong local changes. It cannot establish cell communication or causality.

```python
import juxtaposed as jx
pair = jx.map_pair(x, y, graph)
print(pair["boundary_j"], pair["regional_j"])
```

```r
pair <- juxtaposed::map_pair(x, y, graph)
print(c(pair$boundary_j, pair$regional_j))
```

[Move the markers yourself](https://son9john.github.io/Spatial_singlecell_DL/#story) · [한국어 설명](https://son9john.github.io/Spatial_singlecell_DL/?lang=ko#story) · [bioRxiv preprint](https://doi.org/10.64898/2026.12.07.772129) · [v1 PDF](https://www.biorxiv.org/content/10.64898/2026.12.07.772129v1.full.pdf)

## Where does one gene give way to another?

At a geography lecture as an undergraduate, I wondered what would happen if I replaced neighborhoods on a city map with spots on a tissue slide. Each gene would have its own map. Could a statistic from geography tell us where the two maps meet?

In [October 2021](https://github.com/son9john/Spatial_singlecell_DL/commit/94156124a90602450cef30d428b849ab4f48048d), I applied Lee’s L to Visium data in `adata_bsc.py` (`calculate_bsc_all`). At first I looked at the extremes. Positive L suggested that the two markers tended to be high in the same neighborhoods. Negative L suggested that high values on one map lined up with low values on the other.

**What kept drawing me back was a cross L near zero.** I looked for pairs in which both maps remained structured after averaging nearby spots (large Lxx and Lyy), then inspected those with Lxy closest to zero. Sometimes one patch ended precisely where the other began. But distant patches could look almost identical to that screen.

In the paper’s controlled example, each marker covers eight sites on a ring of 256. Moving just one patch changes the answer to the biological question.

| Arrangement | Lxx | Lyy | Lxy | Boundary J₁ |
|---|---:|---:|---:|---:|
| Share one edge | 0.871 | 0.871 | +0.032 | +0.500 |
| 24 empty sites between patches | 0.871 | 0.871 | −0.032 | 0.000 |

The next step was to follow the tissue one edge at a time. **When one marker falls, does the other rise on that very step?** Boundary J combines the answers into one score for each pair. Mapping the contributions shows where to look.

## What the sign means

After standardization and smoothing, read both changes across each edge in the same direction. With edge weight w and nonzero total squared change,

    J = −2 Σ_e w_e Δx_e Δy_e / Σ_e w_e (Δx_e² + Δy_e²)

| Boundary J | Reading the map |
|---|---|
| Near +1 | Opposing changes dominate. At +1 the changes match in magnitude and point in opposite directions on every weighted edge. |
| Near 0 | The two markers may change in different places, their changes may differ greatly in size, or opposing and concordant regions may cancel. Inspect the edge map. |
| Near −1 | Both markers rise or fall together. At −1 their changes match in size and direction on every weighted edge. Two markers can trace the same boundary this way. |

## Why look at the edge map?

In a colorectal section, **EPCAM and MGP had L = −0.877 and J₁ = +0.539**. A near-zero L filter would have discarded them. The local J map highlights a candidate epithelial–stromal interface. Compare panels C and D with the red contours in E. This specimen lacks independent boundary annotations. The pattern alone cannot establish cell contact, regulation or signaling.

![Figure 3. Colorectal section GSM8594561. The lower panels show EPCAM, MGP and the locations of opposing changes in red.](site/assets/j-figure3.png)

[Song et al., Fig. 3](https://doi.org/10.64898/2026.12.07.772129), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

In human cortex, CST3 and PPP3CA gave **J₁ = +0.052** across section 151507 but **+0.405** on the 204 annotated edges between layers 1 and 2 (Fig. 10). Those edges accounted for just 2.26% of total gradient energy. A small whole-section score can hide a localized transition.

For opposing transitions, score all eligible pairs at a common scale and sort by decreasing boundary J. Compare the strongest local contributions with histology or independent annotations. The spectral sign-flip test assesses pair-level evidence. For shared neighborhoods, use **regional J**, a descriptive score without a p-value.

## From J to Jetwork in CosMx

Rank gene pairs by boundary J, then use the network to rank neighboring cells. We asked which neighbors had different cell-type annotations in 100 fields from 58 ovarian cancer donors (SCP2640).

| Clustering alone | 25% clustering + 75% Jetwork v2 |
|:---:|:---:|
| ![Clustering in SMI_T11_F002](site/assets/cosmx/t11-k30.png) | ![Clustering with Jetwork v2 in the same field](site/assets/cosmx/t11-combined.png) |
| 34 same-type pairs among the top 1,147 | 2 same-type pairs among the top 1,147 |
| Field AUROC 0.8947 | Field AUROC 0.9180 |
| Mean AUROC across 58 donors 0.8191 | **Mean AUROC across 58 donors 0.9227** |

Boundary AUROC rose in 57 of 58 donors. Light teal shows shared cross-type pairs, dark teal shows cross-type pairs unique to each map, and orange shows pairs with the same study annotation. We chose the weights on this cohort, so these results are exploratory.

**From v1 to v2.** In the same field, Jetwork v1 scored opposing changes on smoothed expression (0.7433). Averaging the ranks before and after smoothing gave 0.7459. Giving coexpression a separate score raised AUROC to 0.8384. Two additional scores for gene groups brought Jetwork v2 to 0.8439. Neither version used cell clusters. Jetwork v2 alone averaged 0.8949 across donors.

[Methods and results](https://son9john.github.io/Spatial_singlecell_DL/assets/cosmx/index.html#results) · [한국어 설명](https://son9john.github.io/Spatial_singlecell_DL/assets/cosmx/index.html?lang=ko#results) · [Supplementary comparison](site/assets/cosmx/supplement.html)

## Contents

| Folder | What it holds |
|---|---|
| `python/` | Python package `juxtaposed` 0.6.0 |
| `r/` | R package `juxtaposed` 0.6.0 |
| `analysis/code/` | Scripts that draw the manuscript figures |
| `analysis/benchmark/` | Benchmark scripts and result tables; Monte Carlo checks in `benchmarks/v3/mc_check`; post hoc experiments of the Supplementary Results in `experiments/` and `revisions/` |
| `site/` | Website: apps for R and Python, Seurat vignette, Scanpy notebook (<https://son9john.github.io/Spatial_singlecell_DL/>) |

## Install

```bash
pip install ./J/python                   # Python
R CMD INSTALL J/r/juxtaposed             # R
```

## Quick start (Python)

```python
import juxtaposed as jx
graph = jx.spatial_graph(coords, neighbors=6)
res = jx.juxtaposition(expr, graph, features=genes, method="auto")
res.top(20, direction="opposing")    # largest J
res.top(20, direction="concordant")  # smallest J
```

`res.table()` lists J, z, p and q for every gene pair, and `modes`, the number of spectral modes behind each test. With
`method="auto"`, pairs with fewer than 20 modes get Monte Carlo sign-flip p-values instead of the normal approximation.

The 2021 files in the repository root are unchanged. Their original commit dates are in the history (`git log --diff-filter=A --date=iso --name-only`).

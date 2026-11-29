# stavag: the tutorial's path

The call sequence of the authors' tutorial (`stavag/Case_I_STAVAG_on_2D_cSCC_data.md`), in the order it
runs it. The source repository's `tools/run_l2_stavag.py` reproduces this path on tutorial Case I;
its record is in that repository's `docs/acceptance.md`.

1. `sc.pp.normalize_total(adata, target_sum=1e4)` -- *Data loading*
   library-size normalise the counts.
2. `sc.pp.log1p(adata)` -- *Data loading*
   log transform.
3. `coord_dict = STAVAG.DVG_detection(adata, coords, threshold=0.05)` -- *Detect DVGs along y axis*
   fit one gain-importance booster per axis and keep genes above the shuffled baseline.
4. `Z, corr, df = STAVAG.gene_modules(adata, DVG_along_y_axis)` -- *Gene modules detection*
   correlate the y-axis DVGs and build their complete linkage.
5. `clusters = fcluster(Z, 6, criterion='maxclust')` -- *Gene modules detection*
   cut the dendrogram into six modules.

The L2 driver caps the gene universe at 2,000 by variance before `DVG_detection` -- the port's stand-in for scanpy's HVG subsetting -- and pins the booster seed where upstream leaves it unset.

# Experimental results

The final reported experiment is the 10% labeled BDD100K study, with three complete matched seeds and 10,000 validation images per evaluation. The 5% experiment was discontinued; its existing warmup and partial logs are retained for transparency, not used in the main comparison.

- [Main mean and sample SD table](tables/paper_mean_sd.md)
- [Individual final endpoints](tables/paper_final.md)
- [Paired gains](tables/paired_gains.csv)
- [Raw final metrics](tables/results_paper_original.csv)
- [All recorded evaluations](tables/evaluations_percent.csv)
- [Figures](figures/)
- [Logs](logs/)
- [Experiment metadata and split manifests](metadata/)
- [Checkpoint inventory and hashes](metadata/weights_manifest.json)
- [Checkpoint download guide](tools/README_SETUP.md)
- [Archived run artifacts](run_artifacts/)

Reported figures and raw artifacts retain original identifiers. Aggregate AP is expressed as percentage points in derived tables; the original CSV stores fractions. Partial runs are not promoted to completed results. The comparisons are within this implementation, not claims of global SOTA. The release includes 57 archived checkpoint files from completed runs, including the 5% warmup. 

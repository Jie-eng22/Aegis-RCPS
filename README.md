# Aegis| segmentation and  imaging prognosis

Python reference implementation of the manuscript scoring, segmentation and survival analyses.

## From segmentation labels to measurements

    python scripts/02_prepare_morphology_table.py prediction.nii.gz --output morphology.csv
    python scripts/03_derive_rcps_features.py morphology.csv features.csv
    python scripts/01_compute_segmentation_metrics.py prediction.nii.gz --reference reference.nii.gz

Supply a registered 3-D NIfTI label image with millimeter units. Labels are background 0, necrotic/nonenhancing core 1, edema 2 and enhancing tumor 3. The inclusive axis-aligned box encloses all nonzero labels. An empty WT mask has undefined occupancy. With a reference mask, the program reports regional Dice and pooled bidirectional surface HD95. Empty predictions and references are flagged. Both-empty Dice and any-empty HD95 are undefined.

## Segmentation training and prediction

See [nnU-Net instructions](docs/NNUNET_V2.md) for trainer registration, channel order, missing inputs and prediction.



## Repository layout

- configs/ — scoring parameters, workflow configuration, training plans and candidate models.
- data/ — synthetic scoring example.
- docs/ — segmentation setup.
- scripts/ — numbered analysis entry points.
- scripts/nnunet/ — planning, training and prediction.
- src/rcps/ — shared implementation and trainer.



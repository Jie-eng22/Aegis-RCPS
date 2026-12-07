# Aegis training and five-fold prediction


The optional GPU workflow requires a working nnU-Net v2 installation compatible with the 2.6.4 trainer API, PyTorch, and the nnU-Net training dependencies. Register nnUNetTrainer_AegisRevisionV1.py in the installed nnunetv2.training.nnUNetTrainer package so the upstream commands and predictor can discover its four trainer classes. Configure the nnU-Net environment for your own data. configs/plans.json and configs/dataset.json document the study configuration. For a new dataset, prepare compatible four-channel data and a five-fold patient-level split. The public trainer uses nnU-Net's split handling. For a matched comparison reuse the same split and plans across all four strategies. Private job scheduling and recovery scripts are omitted.

    nnUNetv2_train DATASET 3d_fullres 0 -tr nnUNetTrainer_AegisRevV1_Weighted

Replace DATASET with your registered dataset and repeat for folds 0 through 4. The four class suffixes are Baseline, FLAIR, Uniform and Weighted. Dropout is the final training augmentation. When triggered (0.25 per sample for the three dropout variants), exactly one channel is zeroed. Weighted conditional probabilities in T1/T1ce/T2/FLAIR order are 0.20/0/0.30/0.50. The baseline trigger probability is zero.

    python scripts/nnunet/02_predict.py --model MODEL_DIRECTORY --channels t1.nii.gz t1ce.nii.gz t2.nii.gz - --output prediction.nii.gz

Use your own compatible model directory with plans, dataset metadata and five final checkpoints. A dash marks a single missing sequence. Inputs must already be aligned. The missing input is zero-filled before nnU-Net preprocessing. The official predictor averages the five folds' class logits, then exports labels on the original grid. No pretrained weights are distributed here.


Optional entry points: scripts/nnunet/00_plan_and_preprocess.py DATASET_ID and scripts/nnunet/01_train.py DATASET FOLD STRATEGY. Planning a new dataset creates its own plans. Use manuscript-compatible plans and trusted checkpoints for inference.

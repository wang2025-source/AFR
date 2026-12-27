# Align, Fuse, Realign (AFR)

**Feature Feedback for Joint Infrared–Visible Image Registration and Fusion**

AFR is a three-stage network in which features formed during fusion refine the infrared sampling coordinates before final reconstruction:
1. **Align (Stage I):** Multi-scale correspondence, match-uncertainty propagation (peak probability and entropy), and Polarity-Invariant Refinement (PIR).
2. **Fuse (Stage II):** Local and Global feature exchange feeding a spatially gated, bounded Residual Displacement Head (FGDC), followed by single-pass Direct Realignment of the original infrared input.
3. **Realign & Reconstruct (Stage III):** Infrared high-frequency restoration, source-preserving luminance base rendering, Dual-Band Missing-Detail Injection (DBDI), and gradient-domain Selective Edge Recovery (SER).

## Usage

### Environment

```bash
pip install torch torchvision pillow numpy
```

### Training

AFR uses a two-phase schedule: 24 epochs of Stage I matcher pre-training followed by 36 epochs of joint end-to-end training on RoadScene and MSRS pairs.

```bash
# Stage I pre-training + Stage II/III joint training
python train.py --data_root ./data --save_dir ./checkpoints --pretrain_epochs 24 --joint_epochs 36
```

### Testing & Inference

```bash
# Quantitative evaluation on MSRS / M3FD / LLVIP
python test.py --data_root ./data --dataset MSRS --weights ./checkpoints/best.pth --save_dir ./outputs/MSRS

# Run on a single infrared-visible image pair
python infer.py --ir ./samples/ir.png --vis ./samples/vis.png --weights ./checkpoints/best.pth --output ./outputs/pair
```

## Method Overview

![Fig. 1. Sequential registration and fusion, iterative refinement, and AFR](figures/fig-01.png)

*Fig. 1. Sequential registration and fusion (left), iterative refinement (center), and AFR (right).*

![Fig. 2. Joint registration and fusion comparison](figures/fig-02.png)

*Fig. 2. Joint registration and fusion with SuperFusion, HMMF, IterRF, URMIF, and AFR.*

![Fig. 3. Overview of AFR](figures/fig-03.png)

*Fig. 3. Overview of the three-stage AFR architecture.*

![Fig. 4. Fusion-Guided Displacement Correction](figures/fig-04.png)

*Fig. 4. Fusion-Guided Displacement Correction (FGDC).*

![Fig. 5. Selective Edge Recovery](figures/fig-05.png)

*Fig. 5. Gradient-domain Selective Edge Recovery (SER).*

## Qualitative Fusion Results

![Fig. 6. Qualitative fusion on M3FD 00825](figures/fig-06.png)

*Fig. 6. Qualitative fusion results on M$^3$FD (`M3FD_00825.png`).*

![Fig. 7. Qualitative fusion on M3FD 01320](figures/fig-07.png)

*Fig. 7. Qualitative fusion results on M$^3$FD (`M3FD_01320.png`).*

![Fig. 8. Qualitative fusion on MSRS 00241D](figures/fig-08.png)

*Fig. 8. Qualitative fusion results on MSRS (`MSRS_00241D.png`).*

![Fig. 9. Qualitative fusion on MSRS 00581D](figures/fig-09.png)

*Fig. 9. Qualitative fusion results on MSRS (`MSRS_00581D.png`).*

![Fig. 10. Qualitative fusion on RoadScene FLIR_04688](figures/fig-10.png)

*Fig. 10. Qualitative fusion results on RoadScene (`RoadScene_FLIR_04688.png`).*

![Fig. 11. Qualitative fusion on RoadScene FLIR_06953](figures/fig-11.png)

*Fig. 11. Qualitative fusion results on RoadScene (`RoadScene_FLIR_06953.png`).*

## Qualitative Registration Results

![Fig. 12. Registration on MSRS 00337D](figures/fig-12.png)

*Fig. 12. Registration on MSRS (`MSRS_00337D.png`).*

![Fig. 13. Registration on M3FD 01789](figures/fig-13.png)

*Fig. 13. Registration on M$^3$FD (`M3FD_01789.png`).*

![Fig. 14. Registration on RoadScene FLIR_06307](figures/fig-14.png)

*Fig. 14. Registration on RoadScene (`RoadScene_FLIR_06307.png`).*

## Ablation, Robustness, and Feedback Analysis

![Fig. 15. Registration ablation on MSRS 00024N](figures/fig-15.png)

*Fig. 15. Registration ablation on MSRS (`00024N`).*

![Fig. 16. Checkerboard ablation on MSRS 01486D](figures/fig-16.png)

*Fig. 16. Checkerboard ablation on MSRS (`01486D`).*

![Fig. 17. Fusion ablation on MSRS 00241D](figures/fig-17.png)

*Fig. 17. Fusion ablation on MSRS (`00241D`).*

![Fig. 18. Robustness to increasing misalignment](figures/fig-18-1.png)

*Fig. 18. Robustness to increasing affine misalignment and elastic TPS deformation.*

![Fig. 19a. Region-wise feedback realignment on MSRS (scene 1)](figures/fig-19-1.png)

![Fig. 19b. Region-wise feedback realignment on MSRS (scene 2)](figures/fig-19-2.png)

*Fig. 19. Two representative scenes from two-stage feedback realignment on MSRS.*

![Fig. 20a. Qualitative feedback realignment on MSRS 00218D](figures/fig-20-1.png)

![Fig. 20b. Qualitative feedback realignment on MSRS 00337D](figures/fig-20-2.png)

![Fig. 20c. Qualitative feedback realignment on MSRS 00196D](figures/fig-20-3.png)

*Fig. 20. Qualitative feedback realignment on MSRS (`00218D`, `00337D`, and `00196D`).*

![Fig. 21. Sensitivity to gamma_b and N on MSRS](figures/fig-21.png)

*Fig. 21. Sensitivity to the feedback bound $\gamma_b$ and iteration count $N$ on MSRS.*

![Fig. 22. Local sensitivity on MSRS 00241D and 00581D](figures/fig-22.png)

*Fig. 22. Local sensitivity heatmaps on MSRS (`00241D` and `00581D`).*

![Fig. 23. Fine-grained ablations on MSRS](figures/fig-23.png)

*Fig. 23. Fine-grained ablations of feedback, resampling, and loss terms on MSRS.*

## Downstream Tasks

![Fig. 24. Semantic segmentation on MSRS](figures/fig-24.png)

*Fig. 24. Semantic segmentation on MSRS (`00275D` and `01074N`).*

![Fig. 25. Object detection on M3FD](figures/fig-25.png)

*Fig. 25. Object detection on M$^3$FD (`00495` and `02077`).*

## License

Released under the [MIT License](LICENSE).

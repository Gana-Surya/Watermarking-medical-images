# Final Research Results Report

**Project:** Watermarking Medical Images Using Deep Learning and Hybrid DWT-DCT-QIM  
**Authors:** Datthi Sucharitha, Sateesh, Karthikeya, Gana Surya  
**Institution:** Anil Neerukonda Institute of Technology and Sciences, Visakhapatnam, Andhra Pradesh, India  
**Source of Truth:** `outputs/attack_evaluation/attack_results_detailed.csv` (`41,952` rows), `outputs/final_audit/cnn_live_verification.json`, `outputs/final_audit/cnn_leakage_audit.json`, `outputs/final_audit/embedding_failure_root_cause_analysis.csv`.

---

## Denominator & Calculation Policy
- **Dataset-level embedding success/failure rates** use `N = 1,311` total held-out test MRI images.
- **Baseline imperceptibility/extraction metrics (PSNR, SSIM, BER, NC)** use `n = 785` successfully embedded images.
- **Attack-level robustness verification rates** (`NC >= 0.80` AND `BER <= 20.0%`) report both `n = 785` embedded (`verification_success_rate_among_embedded_pct`) and `N = 1,311` overall (`verification_success_rate_overall_pct`). Embedding failures are **never** counted as attack failures.

## Table 1. Dataset Distribution by Tumor Class

| Class | Training | Testing | Total | Share_Pct |
| --- | --- | --- | --- | --- |
| Glioma | 1321 | 300 | 1621 | 23.08 |
| Meningioma | 1339 | 306 | 1645 | 23.42 |
| Notumor | 1595 | 405 | 2000 | 28.48 |
| Pituitary | 1457 | 300 | 1757 | 25.02 |
| Total | 5712 | 1311 | 7023 | 100.0 |

## Table 2. CNN Classification Performance & Leakage Subsets

| Split | Samples | Correct | Accuracy_Pct | Macro_Precision | Macro_Recall | Macro_F1 | Weighted_F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Validation (20% of Training) | 1143 | 982 | 85.9143 | 0.8742 | 0.8564 | 0.8576 | 0.861 |
| Held-Out Testing (Full, Live) | 1311 | 1089 | 83.0664 | 0.8389 | 0.8262 | 0.8254 | 0.8299 |
| Testing — Exact-MD5 Overlap | 216 | 143 | 66.2037 |  |  | 0.437 |  |
| Testing — Exact-MD5 Deduplicated | 1095 | 946 | 86.3927 |  |  | 0.8551 |  |
| Testing — Perceptual dHash<=4 Overlap | 846 | 710 | 83.9243 |  |  | 0.823 |  |
| Testing — Perceptual Deduplicated (dHash>4) | 465 | 379 | 81.5054 |  |  | 0.7875 |  |

## Table 3. Held-Out Testing Classification Metrics by Class (N = 1,311)

| Class | Precision | Recall | F1_Score | Support |
| --- | --- | --- | --- | --- |
| Glioma | 0.9539 | 0.69 | 0.8008 | 300 |
| Meningioma | 0.6676 | 0.7418 | 0.7028 | 306 |
| Notumor | 0.8908 | 0.8864 | 0.8886 | 405 |
| Pituitary | 0.8433 | 0.9867 | 0.9094 | 300 |

## Table 4. Watermark Embedding Success & Failure Statistics (N = 1,311)

| Class | Total | OK | Failed_Total | FAILED_CAPACITY | FAILED_ROI_NONE | FAILED_BRAIN_MASK | Success_Rate_Pct | Failure_Rate_Pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Glioma | 300 | 144 | 156 | 156 | 0 | 0 | 48.0 | 52.0 |
| Meningioma | 306 | 198 | 108 | 105 | 2 | 1 | 64.71 | 35.29 |
| Notumor | 405 | 143 | 262 | 261 | 1 | 0 | 35.31 | 64.69 |
| Pituitary | 300 | 300 | 0 | 0 | 0 | 0 | 100.0 | 0.0 |
| Total | 1311 | 785 | 526 | 522 | 3 | 1 | 59.88 | 40.12 |

## Table 10. Class-Wise Baseline Watermark Evaluation (n = 785 Embedded)

| Class | Embedded_n | Mean_PSNR_dB | Mean_SSIM | Mean_BER_Pct | Mean_NC | Verified_Count | Exact_Recovery_Count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Glioma | 144 | 48.1961 | 0.9971 | 0.0102 | 0.999895 | 144 | 137 |
| Meningioma | 198 | 48.1797 | 0.997131 | 0.0163 | 0.999831 | 198 | 187 |
| Notumor | 143 | 48.2218 | 0.995739 | 0.125 | 0.99869 | 143 | 126 |
| Pituitary | 300 | 48.1757 | 0.996567 | 0.0013 | 0.999987 | 300 | 298 |

## Table 11. Embedding Failure Root-Cause Distribution (n = 526)

| Root_Cause | Count | Pct_of_Failures_526 | Pct_of_TestSet_1311 |
| --- | --- | --- | --- |
| ROI_PROTECTION_CONSUMED_FOREGROUND_BLOCKS | 519 | 98.67 | 39.59 |
| SMALL_BRAIN_FOREGROUND_AREA (<342 foreground blocks) | 3 | 0.57 | 0.23 |
| INVALID_OR_FLAT_GRADCAM_HEATMAP (max=0.000000, std=0.000000) | 3 | 0.57 | 0.23 |
| INVALID_FOREGROUND_MASK (brain_area=100.00%, img_min=0, img_max=255, img_mean=94.6) | 1 | 0.19 | 0.08 |

## Table 12. Overall Experimental Summary

| Metric | Value | Denominator_Note |
| --- | --- | --- |
| Raw & Processed Dataset Total | 7,023 (5,712 Train / 1,311 Test) | 4 tumor classes |
| BrainTumorCNN Trainable Parameters | 98,148 | models/brain_mri_cnn.pth |
| CNN Validation Accuracy | 85.91% | n = 1,143 (20% of Training) |
| CNN Held-Out Test Accuracy (Full) | 83.0664% | n = 1,311 (1,089 correct) |
| CNN Macro F1 / Weighted F1 | 0.8254 / 0.8299 | n = 1,311 |
| CNN Exact-MD5 Deduplicated Accuracy | 86.39% | n = 1,095 (216 exact overlap) |
| CNN Perceptually Deduplicated Accuracy (dHash>4) | 81.51% | n = 465 (846 near-dup) |
| Watermark Embedding Succeeded | 785 (59.88%) | N = 1,311 test scans |
| Watermark Embedding Failed | 526 (40.12%) | 522 capacity, 3 ROI None, 1 mask |
| Baseline Mean PSNR / SSIM | 48.19 dB / 0.996656 | n = 785 embedded |
| Baseline Mean BER / NC | 0.0292% / 0.999694 | n = 785 embedded |
| Total Attack Evaluation Records | 41,952 | 1,311 images x 32 conditions |
| Verification Rule | NC >= 0.80 AND BER <= 20.0% | Evaluated on n = 785 embedded |

## Table 9. Attack-Wise Robustness Summary (All 32 Conditions)

| attack_type | parameter_label | alignment_mode | total_dataset_images | embedding_succeeded | embedding_failed | successful_extractions | verification_passed_count | verification_failed_count | verification_success_rate_among_embedded_pct | verification_success_rate_overall_pct | mean_ssim | std_ssim | mean_psnr_db | mean_ber_percent | std_ber_percent | mean_nc | std_nc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No Attack (Baseline) | 0 | none | 1311 | 785 | 526 | 785 | 785 | 0 | 100.0 | 59.87795575896262 | 0.9966562983123224 | 0.001605321568234 | 48.1888345485768 | 0.0292346735668789 | 0.2491743139736729 | 0.999694217666836 | 0.0026223257107981 |
| Gaussian Noise | var=0.001 | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.7120697822383538 | 0.0506432021136014 | 30.67638669848589 | 42.98106588375797 | 1.3502370073748309 | 0.5608379864805441 | 0.0152046212538629 |
| Gaussian Noise | var=0.005 | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.4491621421004339 | 0.0596824950966203 | 23.98745092457675 | 50.62164112261146 | 1.311058464611302 | 0.4843067874101801 | 0.0156741135816257 |
| Gaussian Noise | var=0.01 | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.3461282896560478 | 0.0560457410310623 | 21.109040430889134 | 49.53013037420382 | 1.3726772921874215 | 0.4947598685950253 | 0.0164316164047749 |
| Gaussian Noise | var=0.02 | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.2575405787270197 | 0.0501173602556854 | 18.28740698887585 | 50.13398188694268 | 1.4681424485613133 | 0.4895309893770098 | 0.0166478519025947 |
| Salt-and-Pepper Noise | d=0.01 | direct | 1311 | 785 | 526 | 785 | 785 | 0 | 100.0 | 59.87795575896262 | 0.8211954735340115 | 0.013304911093126 | 24.138339570811887 | 7.435061703821656 | 1.672080566819843 | 0.9232986147620788 | 0.0172666922840038 |
| Salt-and-Pepper Noise | d=0.03 | direct | 1311 | 785 | 526 | 785 | 371 | 414 | 47.261146496815286 | 28.299008390541573 | 0.5672678776455521 | 0.0278434151520146 | 19.3404729906943 | 19.527642316878985 | 2.918044990854393 | 0.7992452555832541 | 0.0300761908389659 |
| Salt-and-Pepper Noise | d=0.05 | direct | 1311 | 785 | 526 | 785 | 12 | 773 | 1.5286624203821657 | 0.9153318077803204 | 0.4218677419554314 | 0.0343671993215166 | 17.14703617622349 | 27.13027468152866 | 3.395738254746397 | 0.7218288786713178 | 0.0346052457859147 |
| Salt-and-Pepper Noise | d=0.10 | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.2321323965670568 | 0.0395252982113912 | 14.158231454655926 | 39.32523885350319 | 3.5537922648046703 | 0.5981999446163694 | 0.0362590284825375 |
| JPEG Compression | QF=90 | direct | 1311 | 785 | 526 | 785 | 785 | 0 | 100.0 | 59.87795575896262 | 0.9833339212922902 | 0.0049649677265206 | 41.2641840730148 | 0.8382265127388535 | 0.7264471900712268 | 0.99129614506034 | 0.0078983787399404 |
| JPEG Compression | QF=70 | direct | 1311 | 785 | 526 | 785 | 582 | 203 | 74.14012738853503 | 44.39359267734554 | 0.9527213394051988 | 0.0117695638108439 | 36.7656142303038 | 17.04095342356688 | 3.2749769309354013 | 0.8225352272536927 | 0.0339571586544128 |
| JPEG Compression | QF=50 | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.9476066518925532 | 0.0134289711674346 | 34.86953040134314 | 31.03764430732484 | 3.434184567575997 | 0.6755450327786942 | 0.0343780049023796 |
| JPEG Compression | QF=30 | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.9246805716365448 | 0.0167111908694631 | 33.048130448390054 | 42.99972631369427 | 2.266068993850922 | 0.5426852481780157 | 0.0214159562199706 |
| Image Rotation | 5° | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.5664513433292016 | 0.0969386007163669 | 19.86525377967705 | 49.57802547770701 | 1.589767177674942 | 0.4644818586810701 | 0.0257047169967705 |
| Image Rotation | 5° | aligned | 1311 | 785 | 526 | 785 | 102 | 683 | 12.993630573248408 | 7.780320366132723 | 0.96963060498235 | 0.0111314640393895 | 34.07992225224307 | 25.827154657643312 | 6.056057328093207 | 0.7305257483821546 | 0.0620950923915587 |
| Image Rotation | 10° | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.4613962482804201 | 0.101253681383625 | 17.610315747752 | 49.8594247611465 | 1.538813673348653 | 0.4615103159632065 | 0.0254870268855656 |
| Image Rotation | 10° | aligned | 1311 | 785 | 526 | 785 | 96 | 689 | 12.229299363057326 | 7.322654462242563 | 0.9541929614325244 | 0.0202617360315741 | 33.028957052943035 | 26.581658041401276 | 6.424883509567916 | 0.7231880398322392 | 0.0660396460676692 |
| Image Rotation | 15° | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.4062543888040419 | 0.1012298991790621 | 16.590984537888325 | 49.76040007961783 | 1.5220610816541889 | 0.459481570119474 | 0.0261404287055443 |
| Image Rotation | 15° | aligned | 1311 | 785 | 526 | 785 | 107 | 678 | 13.630573248407645 | 8.161708619374524 | 0.9392758477770567 | 0.0290157492368289 | 32.29439151691231 | 26.39667097929936 | 6.486690135417674 | 0.7253585103547747 | 0.0667465013965653 |
| Image Rotation | 30° | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.3297347120251749 | 0.0984148740331955 | 15.350787329465527 | 49.78503184713376 | 1.48489788579332 | 0.4480498039431873 | 0.0299733004937633 |
| Image Rotation | 30° | aligned | 1311 | 785 | 526 | 785 | 125 | 660 | 15.92356687898089 | 9.534706331045005 | 0.9072636003096786 | 0.0461612268703244 | 31.166357491033157 | 25.25390625 | 6.48394856892477 | 0.7376150766063214 | 0.0669107407242215 |
| Image Cropping | 5% | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.6445132243904428 | 0.0816824684737108 | 19.37786982283381 | 47.33205613057325 | 3.1255845298517597 | 0.4866500524862919 | 0.035968277383395 |
| Image Cropping | 5% | aligned | 1311 | 785 | 526 | 785 | 785 | 0 | 100.0 | 59.87795575896262 | 0.9912219561555148 | 0.0069450778451222 | 40.02813380520886 | 0.2983180732484076 | 0.7737862880359396 | 0.9968984647534068 | 0.0080541735484327 |
| Image Cropping | 10% | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.4918692722655526 | 0.0903090902345488 | 16.78504048726616 | 48.94419287420382 | 1.9378824534600323 | 0.4663765833608411 | 0.0276896658979503 |
| Image Cropping | 10% | aligned | 1311 | 785 | 526 | 785 | 785 | 0 | 100.0 | 59.87795575896262 | 0.9779049373156764 | 0.0159739176692105 | 36.31511410363925 | 0.5788465366242038 | 1.5305710174020035 | 0.9938957937918418 | 0.0162322959167727 |
| Image Cropping | 20% | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.3619529259850228 | 0.0771078628750702 | 14.594684623008174 | 49.50164211783439 | 1.6045750784724255 | 0.4488920984252033 | 0.0320632800042879 |
| Image Cropping | 20% | aligned | 1311 | 785 | 526 | 785 | 785 | 0 | 100.0 | 59.87795575896262 | 0.9147585242336232 | 0.0494665930367072 | 30.820415953361 | 1.045357285031847 | 2.480382632322648 | 0.9887580149546602 | 0.027066473116625 |
| Image Cropping | 30% | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.2891161625742974 | 0.06527929978355 | 13.745672645414542 | 49.56446556528663 | 1.580685229626866 | 0.4327795511991079 | 0.0420867403198062 |
| Image Cropping | 30% | aligned | 1311 | 785 | 526 | 785 | 770 | 15 | 98.08917197452227 | 58.73379099923722 | 0.8434600451049024 | 0.0805668750401039 | 26.578866935264305 | 2.7366142515923566 | 4.610457055715674 | 0.970051209987286 | 0.0522250302849265 |
| Median Filtering | 3x3 | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.9513258899511684 | 0.0187088176582153 | 33.02652628958915 | 37.82382066082803 | 4.272367937817749 | 0.5865402934000234 | 0.0397012166132791 |
| Median Filtering | 5x5 | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.8719095637260339 | 0.0399191609411036 | 28.116960442844803 | 48.66378881369427 | 1.5557209577484654 | 0.4230498337689082 | 0.0415781089636214 |
| Median Filtering | 7x7 | direct | 1311 | 785 | 526 | 785 | 0 | 785 | 0.0 | 0.0 | 0.8079946178999747 | 0.0522756188354285 | 25.719553958046284 | 49.12146695859872 | 1.4701502400586384 | 0.3883533872690378 | 0.0500443383968082 |

*(Full per-condition mean, std, min, median, and max tables for PSNR, SSIM, BER, and NC are stored in `Final_Results_Tables.xlsx`.)*
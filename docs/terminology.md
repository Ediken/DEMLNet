# Paper-code terminology (single source of truth)

The manuscript is authoritative. Python identifiers cannot contain hyphens, so
paper abbreviations are represented without hyphens only where required by the
language.

| Manuscript term | Abbreviation | Canonical code location | Notes |
|---|---|---|---|
| DEMLNet: Mutual Learning of Degradation and Enhancement for UAV Low-Light Images | DEMLNet | `models.demlnet.DEMLNet` | Training-time container for WDG, S-WEN, and discriminator |
| Wavelet Degradation Generator | WDG | `models.degradation.wdg.WaveletDegradationGenerator` (`WDG` alias) | Normal light to recoverable pseudo low light |
| Illumination Modulation Block | IMB | `models.degradation.illumination_modulation_block.IlluminationModulationBlock` (`IMB` alias) | Low-frequency IMBs at encoder depths 3/2/1 and decoder depths 1/2/3, following the training archive |
| Wavelet Degradation Feature Generation | - | `WaveletDownBlock`, `WaveletUpBlock` | Three IMB–IWT stages yield `F_d` via `WDG.wavelet_degradation_feature_generation` |
| Factorized Degradation Synthesis | A, C, N | `WDG.factorized_degradation_synthesis` | Equations (2–6) |
| Brightness attenuation map | A | `WDG.head_A` / auxiliary key `A` | Single channel, bounded by `a_min` and `a_max` |
| Color modulation map | C | `WDG.head_C` / auxiliary key `C` | Three channels, bounded around 1 |
| Additive residual perturbation map | N | `WDG.head_N` / auxiliary key `N` | Three channels, bounded around 0 |
| UAV Degradation Prior | UDP | `models.degradation.udp.UAVDegradationPrior` (`UDP` alias) | Fixed mild quadratic vignetting, no learnable parameters |
| Discriminator | D_psi | `models.degradation.discriminator.Discriminator` | Training-time adversarial constraint only |
| SNR-guided Wavelet Enhancement Network | S-WEN | `models.enhancement.swen.SNRGuidedWaveletEnhancementNetwork` (`SWEN` alias) | Only inference-time DEMLNet branch |
| Low-Frequency Subband Enhancement | S1 | `SWEN.low_frequency_enhancement` | Predicts `M_LL` and produces `I_s1` |
| SNR guidance map | M_snr | `SWEN.compute_snr_guidance_map` | Equation (17) |
| SNR-Guided Wavelet Refinement | S2 | `SWEN.snr_guided_refinement` | Low-frequency compensation and high-frequency reliability gating |
| Spatial-Domain Residual Reconstruction | R_phi | `SWEN.spatial_domain_residual_reconstruction` | Predicts a local residual on the wavelet-refined image |
| WDG Pretraining | Stage 1 | `trainers.wdg_pretraining.pretrain_wdg` | 80 epochs in paper-aligned config |
| Static Pseudo-Paired Data Generation | Stage 2 | `trainers.static_pseudo_pair_generation.generate_static_pseudo_pairs` | WDG output paired with its normal-light input |
| S-WEN Pretraining | Stage 3 | `trainers.swen_pretraining.pretrain_swen` | 80 epochs in paper-aligned config |
| Dynamic Mutual Learning | Stage 4 | `trainers.dynamic_mutual_learning.train_dynamic_mutual_learning` | 500 epochs. S-WEN joins the alternating updates at epoch 21. |

Legacy checkpoint prefixes `WaveS1.*` and `WaveS2.*` are accepted only by the
compatibility mapper in `SWEN.load_state_dict`; newly saved state dictionaries
use the canonical names above.

Historical WDG checkpoints load through `WDG.load_state_dict`, which maps the
archived IMB parameters to the current names and skips the unused bottleneck
visualization projection.

Training loss implementations use the paper's terminology. `HighFrequencyConsistencyLoss`
computes the Haar subband distance used by `L_hf`, `L_ehf` and `L_dhf` with the
respective stage inputs. `luminance_and_black_level_losses` computes `L_lum`
and `L_black`, while `chromaticity_and_total_variation_losses` computes
`L_chroma` and `L_tv`. The dynamic WDG trainer names the feedback loss `loss_fb`.

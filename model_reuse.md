# Reusable simulation models for UV / u-band "weird" phenomena

Survey of **redback** (`nikhil-sarin/redback` @ c5be703, 2026-12-05), **MOSFiT** (`guillochon/MOSFiT` @ 042f146, 2026-12-06) and **LightCurveLynx** (`lincc-frameworks/lightcurvelynx` @ 0eeb3f5, 2026-12-09), read from source.
Kilonovae and comets are out of scope.

## Plumbing: how things combine

- All redback/MOSFiT models below go through the lynx wrappers. "🧩 compose" means `AdditiveMultiObjectModel`; "template" means `SEDTemplateModel`.
- **Swapping the SED:**
  - **redback:** models in `supernova_models.py`, `tde_models.py` and `stellar_interaction_models.py` accept `sed=` (e.g. `redback.sed.Blackbody`, `CutoffBlackbody` (default cutoff 3000 Å), `PowerlawPlusBlackbody`, `BlackbodyWithSpectralFeatures`, `Synchrotron`, `Line`). Every other redback model has a `*_bolometric` twin, so you can take L_bol(t) (plus T or R if exposed) and attach your own SED.
  - **MOSFiT:** the SED is a module named in each model's JSON. Options in `mosfit/modules/seds/` are `blackbody`, `blackbody_cutoff` (linear suppression blueward of `cutoff_wavelength`), `blackbody_supressed`, `multiblackbody`, `line`, `synchrotron`, `sesn_sedona`. A new UV behaviour usually means a new module or a different module in a copied model JSON.
- **Gaps in lynx:**
  - **No IGM (Lyman-forest/Lyman-limit) attenuation effect.** This is needed for any z ≳ 2.5 "u-dropout" case. An `EffectModel` with Madau (1995) or Inoue et al. (2014) attenuation would be a small, high-value addition.
  - `Microlensing` effect is achromatic (point-source point-lens, PSPL).
  - Dust extinction (`ExtinctionEffect`) is present and matters a lot in u.

## Model map

Legend: ✅ use as-is · 🔧 reuse with SED/parameter change · 🧩 compose from parts · ❌ nothing usable, needs new model

| Phenomenon (u-band oddity) | redback | MOSFiT | LightCurveLynx | Verdict / what to change |
|---|---|---|---|---|
| CCSN shock breakout / shock cooling (early UV flash, hours–days) | `shockcooling_morag`, `shockcooling_sapirandwaxman`, `shock_cooling` (+`_and_arnett` combos), `csm_shock_breakout` | `shockni` (blackbody) | via wrapper | ✅ redback Morag / Sapir & Waxman are the best choice, built for the UV-bright cooling phase. Check whether each uses a frequency-dependent SED or a plain blackbody before trusting u−g. |
| Failed-SN weak breakout / disappearing star (hypothetical) | `shock_cooling_bolometric`, `csm_shock_breakout` at low energy | — | — | 🔧 Push energy down to ~10⁴⁷–10⁴⁸ erg with a red supergiant (RSG) radius. Then subtract the progenitor's flux: a `ConstantSEDModel` going negative after t0, or a `StepModel`. |
| SN Ia early UV excess from companion interaction | `shock_cooling` (blackbody) as a crude stand-in | `ia` (no interaction) | **Kasen (2010) companion model, lynx PR #1038** (3 companions, 40 viewing angles, first ~10 d) | ✅ once merged; real Kasen spectra, so the UV/u shape is right. Combine with SALT3/BayeSN for the full light curve. CSM-interaction variants are not covered. |
| SN Ia UV deficit / early red (He-shell double detonation; NUV-red vs NUV-blue Ia) | `type_1a` with `sed=CutoffBlackbody` | `ia` uses `blackbody_cutoff` + `line` | SALT3 colour | 🔧 Make the cutoff wavelength / strength time-dependent or set it per object, or use published double-detonation spectra (Polin et al. 2019) in `SEDTemplateModel`. |
| LFBOTs (AT2018cow-like; hot ~constant T, very blue u−g, slow late UV plateau) | `wr_bh_merger` (Metzger 2022), `evolving_blackbody`, `smooth_evolving_blackbody` | `csm`, `exppow` | **`LFBOTModel`** (Metzger 2022 WR–BH) | ✅ `LFBOTModel` / `wr_bh_merger` directly. 🧩 Add a constant late-time UV term with an additive `ConstantSEDModel` or disk SED. Minute-scale flares (AT2022tsd-like) need a custom model. |
| Interacting Ibn/Icn/Ien SNe (fast, hot) | `csm_interaction`, `csm_nickel`, `csm_shock_and_arnett` | `csm`, `csmni` | via wrapper | ✅ Standard blackbody versions are fine for u−g at early times. |
| TDEs (persistent T~2–4×10⁴ K, blue u−g) | `tde_analytical`, `tde_fallback`, `cooling_envelope`, `gaussianrise_cooling_envelope`, `bpl_cooling_envelope`, `stream_stream_tde` | `tde` (blackbody) | via wrapper | ✅ Any of these. MOSFiT `tde` and redback `tde_fallback` are the standard choices. |
| TDE late-time UV plateau (disk) | `powerlaw_plus_blackbody` (phenomenological) | — | `AGN.compute_sed_standard_disk` (static method) | 🧩 TDE model + additive steady-state disk SED (lynx's thin-disk integral), or a fixed-T blackbody plateau. |
| Repeating partial TDEs (ASASSN-14ko-like) | any TDE model | `tde` | `MultiObjectModel` | 🧩 Sum N copies with t0 offsets = period. A `PeriodicModel` subclass would be cleaner. |
| Off-nuclear / intermediate-mass black hole (IMBH) TDEs | same, low M_BH | `tde` (BH-mass grid limits) | + host offset sampling | 🔧 Parameter ranges only; check MOSFiT's M_BH lower bound. |
| ANTs / ENTs / Bowen fluorescence flares / AT2021lwx-like | TDE models with long timescales; `smooth_evolving_blackbody`; `evolving_blackbody_with_features`, `line_spectrum` for Bowen lines | `tde` | via wrapper | 🔧 Phenomenological. Bowen lines (He II 4686, N III 4640) fall in g, not u, but add contrast in u−g. |
| AGN / changing-look AGN / quasar rest-FUV variability | — | — | **`AGN`** (thin disk + DRW), **`EzTaoXWrapperModel`** (multiband GP, Yu et al. 2025) | ⚠️ **Prefer EzTaoX.** The `AGN` model's wavelength scaling looks wrong: `compute_structure_function_at_inf` returns `sf_inf_4000aa * 10**(-0.479) * λ/4000Å`, and `compute_tau` similarly. Suberlak et al. (2021) give a power law (λ/4000 Å)^B, so SF should *decrease* with λ. As coded, **u is less variable than red bands**, which is backwards and exactly the effect we care about. The DRW sampler also uses `rng.random()` (uniform [0,1)) where a standard normal is expected. Worth an issue/PR upstream. Changing-look transitions: 🧩 a time-dependent `edd_ratio` in the disk SED. |
| BBH counterparts in AGN discs (UV/blue flare on top of AGN) | `exp_rise_powerlaw_decline`, `smooth_exponential_powerlaw`, `evolving_blackbody` | — | AGN/EzTaoX + additive | 🧩 AGN + hot-blackbody flare. |
| SMBH-binary self-lensing / periodic quasars | — | — | `PeriodicModel` base; pyLIMA / BAGLE (binary lens) | 🧩 Periodic Doppler-boosted disk SED is not provided. Self-lensing flares: periodic PSPL on a disk source; needs custom code. |
| Chromatic quasar microlensing (disk size ∝ λ^(4/3)) | — | — | `CausticsStrongLensSystem`, `ResolvedStrongLensModel` | ❌ Lens geometry exists but no finite, λ-dependent source size. Needs a new effect. |
| High-z SLSNe (rest-FUV in u; metal line blanketing) | `slsn` (uses `CutoffBlackbody`), `general_magnetar_slsn`, `magnetar_nickel` | **`slsn`** (`blackbody_cutoff`), `slsnni` (`blackbody_supressed`) | via wrapper | ✅ The UV cutoff is already a fit parameter (Nicholl et al. 2017 convention, ~3000 Å). Needs an IGM effect at z ≳ 2.5. |
| Pair-instability / Pop III SNe (UV-faint, very slow; u-dropouts) | `arnett` with large M_Ni as a crude stand-in | `default`/`magni` (blackbody) | `SEDTemplateModel` | 🔧/❌ Blackbody badly overpredicts UV. Use published PISN spectral sequences (e.g. Kasen, Woosley & Heger 2011) as templates, plus IGM. |
| GRB afterglows / orphan afterglows (synchrotron; high-z u-dropouts) | full suite: `tophat`, `gaussian`, `powerlawcore` (afterglowpy), `jetsimpy_*`, `vegas_*`, `*_redback`, refreshed / energy injection | — | via wrapper | ✅ for the spectrum. Needs the missing lynx IGM effect for dropouts, and host extinction (redback `extinction_with_afterglow_base_model` or lynx `ExtinctionEffect`). |
| Magnetar-boosted merger-nova (non-KN merger case) | `basic_mergernova`, `general_mergernova*` | `bns_magnetar` | via wrapper | ✅ Hot, UV-bright. (Pure KN models deliberately skipped.) |
| M-dwarf flares (Δu ≫ Δg, Balmer jump) | `fred`, `gaussian_prompt` (time profile only) | — | **`MDwarfFlareModel`** (Mendoza 2022 profile, ~10⁴ K blackbody × `balmer_jump_ratio` below 3645 Å; `MDwarfSamplerKowalski2013`) | ✅ Directly. Exactly the u-specific Balmer-continuum behaviour. |
| Brown-dwarf / L-dwarf superflares | — | — | `MDwarfFlareModel` with low `star_temp` | 🔧 Parameter change; amplitude priors from the literature, not the pzflow default. |
| Dwarf nova outbursts (UV delay vs optical) | — | — | `AdditiveMultiObjectModel` | 🧩 Two blackbody or disk components with a time lag; no existing CV model anywhere. |
| Classical / recurrent novae, micronovae | `evolving_blackbody`, `exp_rise_powerlaw_decline`, `fred` | — | `LightcurveTemplateModel` / `SEDTemplateModel` | 🔧 Phenomenological only. Micronovae: short (~hours) hot-blackbody burst on a constant CV, built with `StepModel`/`fred` + blackbody. |
| Symbiotic / CV flickering (amplitude largest in U) | — | — | `EzTaoXWrapperModel` (DRW per band) | 🔧 Set the per-band amplitude ratio by hand. |
| ZZ Ceti / BLAP / sdBV pulsators (amplitude grows into UV) | — | — | `PeriodicVariableStar` base, `SinWaveModel` (achromatic) | 🧩 Small subclass: blackbody with T(phase) = T₀(1+ε sin φ) (+R(phase)). Chromatic amplitude follows automatically. |
| Reflection-effect / HW Vir / hot double WDs | — | — | `EclipsingBinaryStar` (blackbody, no reflection or limb darkening) | 🔧 Extend with a reflection term (irradiated hemisphere at higher T) and limb darkening. |
| LBV S Dor phases (constant L_bol, T swings → u anti-correlated with V) | `evolving_blackbody` (power-law T, R evolution) | — | custom `SEDModel` | 🔧 `evolving_blackbody` with T↓, R↑ at fixed L. A slow periodic or DRW T(t) needs a ~20-line custom model. |
| YSO accretion bursts / veiling (u excess) | — | — | reuse the `MDwarfFlareModel` SED logic | 🧩 Photosphere + hot spot (8–10 kK blackbody × Balmer-jump factor) with a DRW or burst filling factor. EXor/FUor via templates. |
| PBH / stellar microlensing chromaticity (finite source, limb darkening stronger in u) | — | — | **`PyLIMAWrapperModel`**, **`BagleWrapperModel`** (bandflux, per-band) | ✅ pyLIMA / BAGLE finite-source models take per-band limb-darkening coefficients, so you get the chromatic signal directly. lynx's own `Microlensing` effect is PSPL, i.e. achromatic. |
| Strongly lensed SNe (magnified early UV phase, repeated) | any SN model | any | `ResolvedStrongLensModel` | ✅ Compose with any of the above. |
| FRB optical counterparts, WD–WD/WD–NS merger transients, stellar mergers | `exp_rise_powerlaw_decline`, `evolving_blackbody` | — | — | ❌ No physical models; phenomenological stand-ins only. |

## Priorities

1. **Free wins (as-is):** `MDwarfFlareModel`, `LFBOTModel`, redback shock-cooling family, TDE models, MOSFiT/redback `slsn` with UV cutoff, afterglow suite, pyLIMA/BAGLE finite-source microlensing.
2. **Small code (≲100 lines each):**
   - IGM attenuation `EffectModel` (unlocks every high-z case).
   - Pulsating-blackbody `PeriodicVariableStar` subclass (ZZ Ceti / BLAP / sdBV).
   - Constant-L, varying-T model (LBV).
   - Fix of the lynx `AGN` SF/τ λ-scaling and DRW noise.
3. **Composition:** SN Ia + companion shock, TDE + disk plateau, AGN + flare, YSO hot spot, dwarf nova lag. All via `AdditiveMultiObjectModel`.
4. **Need external spectra:** PISN / Pop III, double-detonation Ia, novae.

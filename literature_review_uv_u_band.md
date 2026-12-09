# UV-distinctive time-domain phenomena and what they would look like in the Rubin LSST *u* band

*Literature review, compiled 2026-12-09.*

**Scope.** This review covers transients and variables whose UV behaviour stands out from their optical behaviour, so that LSST *u* (about 320–400 nm) data would flag them as anomalous. That signature can be a *u−g* colour, a flare seen mainly in *u*, a UV excess or deficit, a *u* dropout, or chromatic variability. For luminous sources at *z*≈1–3, *u* samples rest-frame FUV/EUV (about 1000–2000 Å), and for *z*≳2.7–3 it falls below the Lyman limit or into the Lyα forest.
**Excluded (per user request):** kilonovae (including AT2017gfo-like blue kilonovae, neutron precursors and cocoon cooling) and all Solar-System objects (comets, main-belt comets). Merger-related transients other than kilonovae are kept.

**Conventions.** All magnitudes are AB. "est." marks a number I derived rather than took from the cited paper; the method is given each time. Most colour estimates use a blackbody evaluated at LSST effective wavelengths (*u* 367 nm, *g* 482 nm, *r* 622 nm). The reference grid, computed by me:

| T_BB (K) | *u−g* (z=0) | *u−g* (z=0.1) | *u−g* (z=0.5) | *g−r* (z=0) |
|---|---|---|---|---|
| 5 000 | +1.15 | +1.35 | +2.16 | +0.64 |
| 8 000 | +0.40 | +0.52 | +1.02 | +0.12 |
| 10 000 | +0.16 | +0.26 | +0.65 | −0.04 |
| 15 000 | −0.13 | −0.08 | +0.16 | −0.24 |
| 20 000 | −0.27 | −0.23 | −0.06 | −0.33 |
| 30 000 | −0.39 | −0.37 | −0.27 | −0.41 |
| ≥10^5 (Rayleigh–Jeans) | −0.54 → −0.59 | −0.53 | −0.51 | −0.52 |

Two consequences matter throughout. (i) A hot thermal transient cannot be bluer than *u−g* ≈ −0.6, so "persistently ≲ −0.3" already means T ≳ 2.5×10^4 K. (ii) The *u−g* gap between a 10^4 K and a 3×10^4 K photosphere is only about 0.5 mag. For thermal sources, the strongest *u* discriminant is therefore usually the **time evolution** of *u−g* (no cooling versus rapid cooling), not a single colour. Non-thermal and line or edge features (Balmer jump, Fe-group line blanketing, Lyman break) can give much larger *u* signals.

---

## 1. Executive summary

- **Largest *u*-specific amplitudes** come from (a) **M-dwarf and ultracool-dwarf flares**: Δ*u* of 1–5 mag in minutes while Δ*g* is a fraction of that. This is both a science case and the dominant false positive for fast extragalactic searches. (b) **Lyman-break dropouts**: high-*z* GRB afterglows, Pop III/PISN candidates and *z*≳3 SLSNe give *u−g* ≳ 1.5–2. (c) **Fe-group line-blanketing deficits**: He-shell double detonations such as SN 2018byg, with *g−r* ≈ 2 at peak, so *u−g* is even redder (est.).
- **Hot-and-not-cooling transients** keep *u−g* ≈ −0.3 to −0.5 for weeks to months, while ordinary SNe redden by ≳1 mag in *u−g* within about 2–4 weeks. This group includes TDEs, LFBOTs (AT2018cow-like), late-time TDE/LFBOT UV plateaus, Bowen fluorescence flares and some AGN-disc flares. It is LSST's most robust *u*-based classifier and the case UV missions (ULTRASAT, UVEX, QUVIK) stress most.
- **Very early (hours–days) UV excesses** come from SN II shock cooling, SN Ia companion interaction (iPTF14atg, SN 2017cbv, 2019yvq, 2021aefx, 2023bee) and CSM interaction. They are short (≈1–5 d in the rest frame), and LSST's sparse *u* sampling (median **54 *u* visits per field over 10 yr** in the low-dust WFD, PSTN-056) will catch them only rarely, mainly in DDFs, rolling-cadence active seasons or ToO-like follow-up.
- **Chromatic AGN phenomena**, where the UV amplitude is larger than the optical: quasar variability (about 2× larger at 1000 Å than at 6000 Å; GALEX year-scale structure function about 5× optical), changing-look AGN, Doppler-boosted SMBH binaries (UV amplitude predicted 2–3× optical), finite-source self-lensing and chromatic microlensing. Here *u* is the lever arm. At *z*≈1–3 it samples rest-frame FUV, where the amplitude is largest.
- **Galactic accretion and pulsation**: YSO accretion (UV excess 0.1–3 mag, *u* far more variable than *r*), micronovae, novae, symbiotic flickering (T CrB has been in its super-active phase since 2015 and had not erupted as of the 2026 papers checked), dwarf novae with a UV delay, BLAPs and high-gravity BLAPs, ZZ Cetis (UV amplitude > optical), and LBVs in S Dor phases (*u* muted relative to *V*).
- **UV deficits are anomalies too**: failed-SN red transients, luminous red novae after the first peak, NUV-red SNe Ia, PISNe/SLSNe at high metallicity, reflection-effect binaries (amplitude grows to the red) and dust-occultation events (Δ*u*/Δ*g* ≈ 1.3 for ISM-like dust). These are just as diagnostic.
- **Practical**: *u* is about 7% of LSST time. Since PSTN-056 (Phase 3), *u* visits are 1×38 s with about 10% more visits than baseline_v3.0, partly to recover the ≲30% *u* throughput lost to triple-silver mirror coatings. Single-visit depth is about 23.5–23.9 (est.). *u* extinction is ≈1.3× *g* (A_u/E(B−V) = 4.24 versus 3.30 for SDSS-like bands), so the Galactic plane gets few *u* visits and reddening mimics UV deficits.

## 2. Summary table

Column notes. **max Δ*u*** is the characteristic or maximum amplitude of the distinctive *u* change; Δ(*u−g*) is given where the colour is the natural signature. **Timescale** is how long the UV-specific feature lasts, not the event duration (observer frame at low *z* unless stated).

| # | Phenomenon | Rate / rarity | What is weird in *u* | max Δ*u* or Δ(*u−g*) | Timescale of the *u*-band change | Key refs |
|---|---|---|---|---|---|---|
| 1 | SN II shock cooling (RSG) | Common (CCSNe), but the <1–2 d phase is rarely caught; ULTRASAT expects >85 SN/yr in this phase | Very blue early, *u* rises before and faster than *g*, then rapid reddening | Δ(*u−g*) ≈ 0.5–0.6 mag reddening from T≈3×10^4 to 10^4 K (est., BB grid) | Hours to ≈2–5 d | Rabinak & Waxman 2011; Sapir & Waxman 2017; Ganot+2016; Zimmerman+2024 |
| 1b | Shock breakout flash (RSG) | As above, much rarer to catch | EUV/X-ray flash; only the *u* tail visible | Not well defined for *u* (peaks in X-ray/EUV) | Breakout ≲ hours (minutes–hours for RSGs) | Waxman & Katz 2017; Schawinski+2008; Gezari+2008 |
| 1c | Failed-SN shock (unnova) | Speculative; perhaps 10–30% of RSG deaths (hypothetical) | Faint, ~10^4 K breakout then a year-long **red** transient (UV deficit) | Breakout *u−g* ≈ +0.2 (est., 10^4 K); later *u−g* ≳ +1 (est., cool) | Breakout 3–10 d; red phase about 1 yr | Piro 2013; Lovegrove & Woosley 2013 |
| 2 | SN Ia companion interaction / early UV flash | Minority of SNe Ia (est. ≲10–30% show early bumps; rate poorly constrained) | Early *u* (and UVW) excess above the power-law rise; blue bump | Δ(*u−g*) ≈ −0.5 to −1 relative to a normal Ia at t ≲ 3 d (est., from Kasen 2010 and Hosseinzadeh+2017 model/data curves) | ≈1–5 d after explosion (2021aefx: first 2 d; 2017cbv: first 5 d) | Kasen 2010; Cao+2015; Hosseinzadeh+2017, 2022, 2023; Miller+2020 |
| 2b | He-shell double detonation (thick shell) | Rare (SN 2018byg-like) | Extreme **UV/blue deficit**: Fe-group/Ti blanketing below 5000 Å | *g−r* ≈ 2 at peak (De+2019), so *u−g* ≳ 2 (est.) | Persists from about −7 d to peak and beyond (weeks) | Polin+2019; De+2019 |
| 2c | Thin He-shell early red flash / infant reddening | Rare | Early **red** flash, opposite to companion interaction | Few tenths of a mag red excess in bluer bands (est.) | ≈0.5–2 d | Jiang+2017; Ni+2022, 2023 |
| 2d | NUV-red vs NUV-blue SNe Ia | About 1/3 NUV-blue among normals | Systematic NUV–optical colour offset | ≈0.3–0.5 mag in UVOT u−v / uvw1−v (est. from Milne+2013 figs.); smaller in LSST *u* | Whole light curve (weeks) | Milne+2013; Brown+2017 |
| 3 | LFBOTs (AT2018cow-like) | ≲0.1% of CCSN rate (Ho+2023) | Hot and stays hot: *u−g* ≈ −0.4 for weeks while fading fast | Δ(*u−g*) ≈ 1 mag bluer than an SN at the same phase (+2–4 wk) (est.) | Colour persists ≳ weeks; rise ≲ 3 d | Prentice+2018; Perley+2019; Margutti+2019; Ho+2020, 2023 |
| 3b | LFBOT late UV plateau | Few objects | UV-bright point source years later | Rayleigh–Jeans *u−g* ≈ −0.5; f_λ ∝ λ^−4.1 (Sun+2022) | Years (714–1474 d, slow fading) | Sun+2022; Inkenhaag+2023 |
| 3c | Minute flares after an LFBOT (AT2022tsd) | One object | Repeated luminous minute-scale flares | Large (supernova-luminosity flares); colour poorly constrained | Minutes, recurring over months | Ho+2023 (Nature) |
| 3d | Fast blue / rapid transients (PS1, DES), Ibn/Icn | Few % of CCSNe (Ibn/Icn rarer) | Blue (T ≈ 1–3×10^4 K), fast cooling | *u−g* ≈ −0.1 to −0.4 at peak (est., BB) | Days | Drout+2014; Pursiainen+2018; Hosseinzadeh+2017b; Gal-Yam+2022; Perley+2022 |
| 4 | Optical TDEs | ≈3×10^−7 Mpc^−3 yr^−1 (Yao+2023); LSST 35,000–80,000 in 10 yr (Bricman & Gomboc 2020) | Constant T ≈ 2–4×10^4 K: persistent *u−g* ≈ −0.3 to −0.45 | Δ(*u−g*) ≳ 1 mag bluer than SNe at +30 d (est.) | Months (no cooling) | van Velzen+2011, 2021; Gezari 2021; Zabludoff+2021 |
| 4b | TDE late-time UV plateau | Most low-M_BH TDEs | UV flattening while the optical fades into the host | Nuclear *u* excess of ~0.1–0.5 mag over host (est.; host-dependent) | Years to decades | van Velzen+2019; Mummery+2024 |
| 4c | Repeating partial TDEs | 10^−6–10^−5 yr^−1 gal^−1 (Somalwar+2025) | Repeat blue nuclear flares | Each ≈1–2 mag (est.) | Recurrence ≈114 d (ASASSN-14ko) to ≈2.6 yr (AT2020vdq) | Payne+2021; Wevers+2023; Somalwar+2025 |
| 4d | Off-nuclear / IMBH TDE; WD–IMBH TDE | Very rare (AT2024tvd); WD–IMBH hypothetical | Blue TDE colours away from the nucleus; WD case fast and UV/X-ray bright | As 4 | Days (WD) to months | Yao+2025; Rosswog+2009; MacLeod+2016 |
| 5 | Extreme nuclear transients / AT2021lwx | ≥10^−3 Gpc^−3 yr^−1 (Hinkle+2025) | Smooth year-long flare; at *z*~1, *u* samples rest FUV | Factor >100 brightening (AT2021lwx); T ≈ 1.2×10^4 K | ≳150 d to years | Hinkle+2025; Wiseman+2023 |
| 5b | Bowen fluorescence flares / ANTs | Rare | UV-bright nuclear flare in an AGN, slow decline | ≈1 mag (est.) | Months to 1 yr | Trakhtenbrot+2019 |
| 5c | Changing-look AGN | >15% of strongly variable luminous quasars on 8–10 yr rest timescales (MacLeod+2016) | Blue continuum appears or disappears; largest amplitude in UV | \|Δ*g*\| > 1 (selection); Δ*u* > Δ*g* (bluer-when-brighter) | Months to years | LaMassa+2015; MacLeod+2016; Ricci & Trakhtenbrot 2023 |
| 5d | Quasar rest-FUV variability (*z*≈1–3 in *u*) | Ubiquitous | Larger amplitude than redder bands | ≈2× amplitude at 1000 Å vs 6000 Å (Vanden Berk+2004); year-scale structure function 5× optical (Gezari+2013) | Days to years | Vanden Berk+2004; MacLeod+2010; Welsh+2011; Hung+2016 |
| 5e | SMBH binary Doppler boost | Candidates only | Periodicity with larger UV amplitude | UV amplitude 2–3× optical (D'Orazio+2015); in *u* about 1.3–2× *g* (est.) | Period (years) | Graham+2015; D'Orazio+2015 |
| 5f | SMBHB self-lensing / quasar microlensing | Rare | Chromatic magnification (smaller UV disc → larger Δ*u*) | Δ*u* > Δ*r* by tens of % up to ×2 (est.) | Days to 1 yr (self-lensing); months to years (microlensing) | D'Orazio & Di Stefano 2018; Blackburne+2011; Morgan+2010 |
| 5g | BBH-merger flares in AGN discs | Candidates only | Constant-colour (constant-T) blue flare in an AGN | Few tenths of a mag on top of the AGN (Graham+2020: ~0.3–0.4 mag, est. from figure) | ≈weeks–months; predicted repeat after ~1.6 yr | McKernan+2019; Graham+2020 |
| 6 | High-*z* GRB / orphan afterglows | Rare (LSST: tens to hundreds/yr, est.) | **u dropout** (Lyman break / forest) on a fading power law | *u−g* ≳ 1.5–3 at *z* ≳ 3 (est.) | Feature present from first detection; afterglow fades in hours–days | Tanvir+2009; Ho+2022; Ghirlanda+2014 |
| 6b | SLSNe at *z*≈1–3 (*u* = rest FUV) | ~10^−4 of CCSNe locally (rarer per volume, but visible to high *z*) | Strong rest-FUV diversity (metallicity line blanketing); *u* dropout at *z*>3 | Rest-FUV spread ~1–2 mag between objects (est., Yan+2017 vs models) | Weeks to months (×(1+z)) | Quimby+2011; Gal-Yam 2019; Yan+2017; Mazzali+2016; Cooke+2012; Villar+2018 |
| 6c | Pair-instability / Pop III SNe | Hypothetical / very rare | UV-faint (Fe-group blanketing) and long; dropout at high *z* | *u−g* > +1 (est.) | ~1 yr × (1+z) | Kasen+2011; Whalen+2013 |
| 7 | M-dwarf flares | 1.3 flares hr^−1 deg^−2 with Δ*u*≥0.7 at *u*<22 (Kowalski+2009) | **Δ*u* ≫ Δ*g***; Balmer continuum plus ~10^4 K blackbody | Δ*u* 0.7 to ≳5 mag (NUV ×100 in giant flares; GALEX \|ΔNUV\| up to 4.6) | Minutes (impulsive) to ~1 h (gradual) | Kowalski+2009, 2013, 2016; Gezari+2013; Brasseur+2019; Jackman+2023 |
| 7b | L-dwarf superflares | Rare | Huge amplitude from a near-invisible quiescent source | ΔV < −11 (ASASSN-16ae); Δ*u* larger (est.) | Minutes to hours | Schmidt+2016 |
| 8 | Micronovae | Few systems | Fast thermonuclear burst on magnetic WD poles | Factor ≈3 (≈1.2 mag) in TESS; larger in *u* (est., hot spot) | Rise < 1 h; duration ~10 h | Scaringi+2022 |
| 8b | Dwarf novae (UV delay) | Common | UV rise lags optical in outside-in outbursts | *u* lags *g* (Δ(*u−g*) evolves ~0.2–0.5 mag, est.) | Lag ≈0.5–1 d | Hassall+1983; Lasota 2001 |
| 8c | Classical / recurrent novae (M31N 2008-12a) | ~1 yr recurrence for 12a | Fast UV rise, Balmer-continuum and emission-line *u* excess | Δ*u* ≈ 6–10 mag over quiescence (est.) | Rise ~1 d; t₂ ~ 2 d (12a) | Darnley+2016; Chomiuk+2021 |
| 8d | Symbiotic flickering / super-active phase (T CrB) | Few | Flickering amplitude largest in *U*; high state brightens *U* far more than *V* | Flickering ~0.1–0.5 mag in U (est., ATel-level reports); high-state *u* ≳ 1 mag (est.) | Minutes (flickering); years (high state since 2015) | Luna+2020; Schaefer 2023; Luna+2026 |
| 9 | ZZ Ceti (DAV) pulsations / outbursts | Common among WDs | Pulsation amplitude rises toward UV; outbursts +15% flux | *u* amplitude ≈1.3–1.5× *g* (est., from Robinson+1995 UV/optical ratio trend); outburst ~0.15–0.3 mag (est.) | Periods 100–1500 s; outbursts last hours, recur over days | Robinson+1995; Bell+2016 |
| 9b | BLAPs / high-gravity BLAPs | Rare (~tens known) | Large-amplitude, minutes-period hot pulsator | 0.2–0.4 mag (optical); slightly larger in *u* (est.) | 200–475 s (high-g) to ~3–75 min | Pietrukowicz+2017; Kupfer+2019 |
| 9c | Ultracompact eclipsing WD binaries | Rare | Eclipse depth strongly chromatic (hot WD dominates *u*) | Eclipse depth in *u* > *g* (system-dependent) | Minutes (P = 7 min for ZTF J1539) | Burdge+2019 |
| 9d | Reflection-effect sdB binaries | Common among sdBs | **Smaller** amplitude in *u* (irradiated cool companion) | Δ*u*/Δ*r* < 1 | Hours (orbit) | Heber 2016 |
| 10 | LBV S Dor phases | Rare (handful per galaxy) | Visual brightening at ~constant L_bol; *u* muted | Δ(*u−V*) ≈ +0.6–0.9 mag relative to ΔV of 1.5–2.4 (est., constant-L BB 2–3×10^4 K → 0.8–1×10^4 K) | Years to decades | Humphreys & Davidson 1994; Groh+2009 |
| 10b | SN impostors / precursors | Rare | Pre-SN outbursts; colour diagnostic of eruption temperature | Unknown in *u* (est. ±1 mag) | Months | Smith+2011; Pastorello+2013; Strotjohann+2021 |
| 10c | Luminous red novae (stellar mergers) | ~0.1–0.5 yr^−1 in the Galaxy (est.) | Brief blue first peak, then strong *u* deficit | Δ(*u−g*) ≳ +1.5–2 reddening (est.) | First peak days–weeks | Tylenda+2011; Pastorello+2019; Matsumoto & Metzger 2022 |
| 11 | YSO accretion bursts / variability | Common in SFRs | UV excess 0.1–3 mag; *u* variability ≫ *r* in accretors | Δ*u* ~0.2–1+ mag (days); EXor/FUor several mag | Hours to days (accretion/rotation); months–yr (bursts) | Gullbring+1998, 2000; Venuti+2014, 2015; Hartmann+2016 |
| 11b | Dust occultations (dippers, R CrB, Boyajian-type) | Common (dippers) / rare (R CrB) | Δ*u*/Δ*g* ≈ 1.28 for ISM-like dust; grey dips → large grains | Δ*u* − Δ*g* ≈ 0.3 per 1 mag in *g* (est., Schlafly & Finkbeiner 2011 coefficients) | Hours to days (dippers); weeks–months (R CrB) | Cody+2014; Clayton 1996 |
| 12 | AIC / WD–NS merger transients | Hypothetical | Fast, faint; Fe/Ni-rich outflows → UV deficit (est.) | *u−g* > +1 (est.) | ~1 d to days | Metzger+2009, 2012 |
| 13 | PBH / free-floating-lens microlensing chromaticity | Hypothetical (PBH) | Limb-darkening chromaticity during finite-source crossings (stronger in *u*) | Few % differential magnification (est.) | Minutes to hours | Niikura+2019 |

---

## 3. Practical LSST *u*-band considerations (read first)

**System and depth.** The design single-visit 5σ depth is *u* ≈ 23.9 (Ivezić et al. 2019). Triple-silver mirror coatings raise throughput in *grizy* but lower *u* throughput by ≲30% (PSTN-056). The SCOC therefore recommended **1×38 s *u* visits, +10% *u* visits relative to baseline_v3.0, and ~0.8 s shorter visits in the other bands**. This is implemented from OpSim v3.5 onward. *u* is a single snap because read noise matters most in the dark *u* sky (PSTN-053). Net single-visit depth is ≈23.5–23.8 (est.).

**Visit budget and cadence.** *u* gets ≈7% of observing time (56/825 visits nominal, PSTN-053). PSTN-056 gives a median of **54 *u* visits per pointing over 10 yr** in the low-dust WFD, versus 66 in *g* and ≈175 in *r*/*i*. That is about 5 *u* visits per field per year, or a typical *u* gap of weeks to a month or more within a season. Rolling cadence concentrates visits in active years. *u* is also scheduled preferentially in dark time, which correlates its gaps with the lunar cycle. The Galactic-plane "dusty" region gets fewer *u* visits; the LMC/SMC region gets more *u* and *g*. DDFs have far denser *u* coverage and are where most early-time UV cases (shock cooling, SN Ia bumps) will be caught.

**Consequences.**
- Features lasting ≲3 d (SN Ia companion bumps, shock cooling, micronovae, nova rise) will be caught in *u* by chance in a small fraction of WFD events (est. ≲5–10% for a 3-d feature with ~1 *u* visit per 2–4 weeks per field in an active season). They need DDFs or rapid follow-up triggered from *g*/*r*.
- Features lasting weeks to years (TDE/LFBOT colour persistence, UV plateaus, CL-AGN, LBVs, quasar FUV variability, dropouts) are well matched to the *u* cadence. Most robust LSST *u* science lives here.
- Minute-scale *u*-only events (flares) are caught as single-epoch *u* detections with no *g* counterpart in the same night. Their main role is as contaminants; their rates are well constrained (Kowalski et al. 2009; Berger et al. 2013).

**Extinction.** For SDSS-like bands (R_V=3.1) A_u/E(B−V) = 4.24 and A_g/E(B−V) = 3.30 (Schlafly & Finkbeiner 2011), so E(*u−g*) ≈ 0.94 E(B−V). A modestly reddened hot transient (E(B−V)=0.3) loses ≈0.3 mag of *u−g* "blueness". A 3×10^4 K TDE then looks like a ~10^4 K SN, which degrades blue-colour classifiers. Conversely, dust-occultation events have a predictable Δ*u*/Δ*g* ≈ 1.28, and departures flag non-ISM grain sizes or line emission.

**Lyman break.** The Lyman limit (912 Å) and Lyα forest enter the *u* band at *z* ≳ 2.5–3. Crenshaw et al. (2025) predict 110 deg^−2 (yr 1) to 3200 deg^−2 (yr 10) *u*-dropout galaxies under the SCOC *u* strategy. The dropout count is very sensitive to *u* depth (up to 500% variation across strategies). For transients, a *u* non-detection with bright *g* is the high-*z* signature, but it is degenerate with heavy reddening and intrinsically red (line-blanketed) transients.

**Classification context.** PLAsTiCC (Kessler et al. 2019) included *u*, but many classifiers gain little from *u* because of sparse sampling. The TVS roadmap (Hambleton et al. 2023) and the cadence-optimisation paper (Bianco et al. 2022) document the *u*-related trade-offs. Holwerda et al. (2018) argued for matched-depth *U* in DDFs. Zabludoff et al. (2021) and Gomez et al. (2023) show colour (and its lack of evolution) is among the strongest TDE discriminants.

---

## 4. Shock breakout and shock cooling of core-collapse SNe

**Physics.** The radiation-mediated shock breaks out with an X-ray/EUV flash lasting minutes to hours for RSGs. Then the expanding envelope cools, with T falling roughly as t^−0.5. The SED peak sweeps through the FUV and NUV, then the optical, over ~1–5 days. UV luminosity and colour constrain progenitor radius, E/M and composition (Nakar & Sari 2010; Rabinak & Waxman 2011; Sapir & Waxman 2017; Waxman & Katz 2017). Dense CSM extends breakout and can produce **heating** (UV rising) rather than cooling. SN 2023ixf showed this: HST UV spectroscopy resolved several days of CSM-dominated evolution (Zimmerman et al. 2024; Jacobson-Galán et al. 2023; Hiramatsu et al. 2023).

**Examples.** SNLS-04D2dc and other GALEX detections (Schawinski et al. 2008; Gezari et al. 2008); the X-ray breakout of SN 2008D (Soderberg et al. 2008); the optical breakout rise of SN 2016gkg (Bersten et al. 2018); the GALEX/PTF early-UV survey (Ganot et al. 2016); and SN 2023ixf. Swift/UVOT SN light curves are in Brown et al. (2009) and the SOUSA archive (Brown et al. 2014).

**LSST *u* signature.** A very blue (*u−g* ≈ −0.3 to −0.4) young source that reddens by ≈0.5 mag in *u−g* within 2–5 d (est., BB grid), with *u* peaking before *g*. CSM heating would show *u−g* getting **bluer** over the first day or two. That is a distinctive anomaly, since almost all SNe redden monotonically.

**Caveats.** The phase is short, so WFD catches are rare and DDF/ToO follow-up is needed. Line blanketing makes real SEDs fainter in the UV than blackbodies after ~1 d.

**Failed SNe (speculative).** Neutrino mass loss can drive a weak shock: a ~10^4 K, 10^40–10^41 erg s^−1 breakout for 3–10 d (Piro 2013), then a ~10^39 erg s^−1, very red, year-long transient (Lovegrove & Woosley 2013). The *u* signature is a UV deficit relative to *g*/*r* over months, plus eventual disappearance of a red supergiant in *u* and *g*.

## 5. Type Ia SNe: early UV excess versus UV suppression

**Physics.**
- **Companion interaction** (Kasen 2010): ejecta striking a non-degenerate companion produce a viewing-angle-dependent UV/blue excess during the first days. It scales with separation, so a red giant gives the largest effect.
- **Alternatives** that also give early excesses: CSM, outer ⁵⁶Ni clumps, and thin He-shell detonations.
- **Thick He shells** (Polin et al. 2019) make Fe-group/Ti/Cr ash in the outer ejecta. This blankets the UV/blue and gives early **red** colours.

**Examples.**
- iPTF14atg: a strong but declining UV pulse within 4 d of explosion (Cao et al. 2015).
- SN 2017cbv: blue bump in *U*, *B* and *g* for the first 5 d. The companion model over-predicts the UV, hinting at line blanketing (Hosseinzadeh et al. 2017).
- SN 2019yvq: UV flash in a peculiar, underluminous, high-velocity Ia (Miller et al. 2020).
- SN 2021aefx: bump in the first 2 d (Hosseinzadeh et al. 2022), but early red excess and high-velocity ejecta in Ni et al. (2023).
- SN 2023bee: *U*/UVW1 excess for several days, matched by a main-sequence-companion Kasen model (Hosseinzadeh et al. 2023).
- Opposite cases: MUSSES1604D red early flash (Jiang et al. 2017); SN 2018aoz infant-phase reddening from surface Fe-peak elements (Ni et al. 2022, 2023); SN 2018byg with *g−r* ≈ 2 at peak from near-complete blanketing below 5000 Å (De et al. 2019).
- Population diversity: NUV-blue versus NUV-red normal SNe Ia (Milne et al. 2013), with NUV-blue tied to unburned carbon and low velocity gradients; Brown et al. (2017) on red NUV colours.

**LSST *u* signature.**
- Early (t ≲ 3 d) *u* excess of several tenths to ~1 mag in *u−g* relative to templates (est.), or the opposite: *u* suppression and red *u−g* in the first days.
- SN 2018byg-like events: *u−g* ≳ 2 near peak (est.). A large UV deficit in an otherwise Ia-like light curve flags thick He-shell detonations.
- NUV-red/blue splits matter for cosmology at *z* ≳ 0.3, where *u* samples rest NUV.

**Caveats.** Early phases need DDF/rolling luck. Host extinction mimics NUV-red. LSST *u* is redder than UVOT uvw1/uvw2, so contrasts shrink (est. by factors of 1.5–2).

## 6. Fast blue optical transients, LFBOTs and interacting SNe

**Physics.** Luminous, rapid (rise ≲ 3–5 d), hot (T ≳ 2–3×10^4 K) transients that stay hot. In AT2018cow-like LFBOTs a central engine (accreting BH or magnetar) is inferred, with X-rays, radio and featureless early spectra (Prentice et al. 2018; Perley et al. 2019; Margutti et al. 2019).
- AT2024wpp ("Whippet"): first pre-peak UV-optical coverage, L_peak ≈ 2×10^45 erg s^−1, R_ph ≈ 10^15 cm, interpreted as a ~0.2c wind from an accreting engine (Perley et al. 2026; Omand et al. 2026).
- AT2018cow late-time HST source at 714–1136 d: f_λ ∝ λ^−4.1, log T > 4.7 (Sun et al. 2022). It was still fading in the UV to 1474 d and could be fit with an IMBH disc (Inkenhaag et al. 2023).
- AT2022tsd: minutes-duration, highly energetic, likely non-thermal flares over months (Ho et al. 2023 Nature).
- Broader FBOT populations (PS1: Drout et al. 2014; DES: Pursiainen et al. 2018, T ≈ 1–3×10^4 K; ZTF: Ho et al. 2023) are dominated by interacting and stripped SNe: Ibn (Hosseinzadeh et al. 2017b), Icn (Gal-Yam et al. 2022; Perley et al. 2022).

**LSST *u* signature.** *u−g* ≈ −0.3 to −0.5 lasting weeks while flux fades by >1–2 mag. Ordinary SNe at +2–4 weeks have *u−g* ≳ +0.5–1 (est.). Very late *u*-bright nuclear-like point sources at the positions of old LFBOTs. Single-epoch *u* spikes after an LFBOT (AT2022tsd analogues), which are confusable with foreground M-dwarf flares.

**Caveats.** LFBOT rate ≲0.1% of CCSNe (Ho et al. 2023). Fast decline plus sparse *u* means colour is often measured only once or twice.

## 7. Tidal disruption events and related nuclear transients

**Physics.** Optical TDEs show nearly constant blackbody temperatures of 2–4×10^4 K for months (van Velzen et al. 2011 used SDSS Stripe 82 *ugriz*, T ≈ 2×10^4 K, "strong late-time UV emission particularly distinctive"; van Velzen et al. 2021; Gezari 2021; Hammerstein et al. 2023). Late-time FUV plateaus from compact, unobscured discs appear in low-M_BH TDEs (van Velzen et al. 2019). Plateau luminosity scales with M_BH (Mummery et al. 2024).

**Examples and subclasses.**
- Repeating partial TDEs: ASASSN-14ko (~114 d period; Payne et al. 2021); AT2018fyk (Wevers et al. 2023); AT2020vdq (Somalwar et al. 2025; rate 10^−6–10^−5 yr^−1 per galaxy).
- Offset/IMBH TDE: AT2024tvd, 0.8 kpc from the nucleus (Yao et al. 2025).
- Jetted TDE: AT2022cmc (Andreoni et al. 2022).
- He-rich TDE: PS1-10jh (Gezari et al. 2012).
- Spectral continuum H → He (Arcavi et al. 2014).

**LSST predictions.** 35,000–80,000 TDEs in 10 yr (Bricman & Gomboc 2020; older cadence). Volumetric rate ≈3×10^−7 Mpc^−3 yr^−1 (Yao et al. 2023). Colour and its constancy are key discriminants against SNe and AGN (Zabludoff et al. 2021; Gomez et al. 2023).

**LSST *u* signature.**
- Nuclear transient with *u−g* ≈ −0.3 to −0.45 (est.) that does not redden over ≥2 months.
- Years later, a nuclear *u* excess over the host (UV plateau) with little *r* excess.
- Repeating partial TDEs: periodic blue flares.

**Caveats.** Host light dilutes nuclear colours, so difference-image colours are needed. Host dust can make a TDE look SN-like. At *z* ≳ 0.5, BB *u−g* shifts redder (grid above).

## 8. Other AGN and nuclear weirdness

**ENTs and AT2021lwx.** Smooth (<10% excess variability), 2–7×10^45 erg s^−1 flares lasting >150 d with 0.5–2.5×10^53 erg, interpreted as disruptions of ≳3 M☉ stars by ≳10^8 M☉ BHs; rate ≥10^−3 Gpc^−3 yr^−1, visible to *z* ~4–6 (Hinkle et al. 2025). AT2021lwx (*z* ≈ 1): factor >100 brightening, T ≈ 1.2×10^4 K, 1.5×10^53 erg (Wiseman et al. 2023). In LSST, *u* samples rest ≈1800–2000 Å at *z* ~1. These are year-long, monotonic *u* flares from previously quiet nuclei, and *u* dropouts at *z* ≳ 3.

**Bowen fluorescence flares / ANTs.** UV-bright flares in AGN with strong Bowen He II/N III lines and slow declines (Trakhtenbrot et al. 2019, Nature Astronomy). The *u* signature is an AGN brightening with a disproportionately large *u* response. The related changing-look AGN 1ES 1927+654 is in Trakhtenbrot et al. (2019, ApJ).

**Changing-look AGN.** Appearance or disappearance of the blue continuum and broad lines (LaMassa et al. 2015). |Δ*g*| > 1 mag selection finds >15% CL fraction among strongly variable quasars on 8–10 yr rest timescales (MacLeod et al. 2016). Review: Ricci & Trakhtenbrot (2023). UV is most variable ("bluer when brighter"), so Δ*u* > Δ*g* and *u−g* tracks state.

**Wavelength-dependent quasar variability.** Quasars are about twice as variable at 1000 Å as at 6000 Å (Vanden Berk et al. 2004). GALEX FUV/NUV amplitudes are far above optical (Welsh et al. 2011). The GALEX TDS year-timescale structure function is 5× optical (Gezari et al. 2013). Difference-flux SEDs follow α_λ ≈ 2.1, consistent with a variable-accretion-rate disc (Hung et al. 2016). DRW modelling: MacLeod et al. (2010). For *z* ≈ 1.5–3 quasars, LSST *u* is the rest-FUV, highest-amplitude band, and Lyα forest absorption adds no variability (it lowers flux only). A quasar whose *u* amplitude is *smaller* than *r* is anomalous: possibly dust, lensing, or a mis-assigned redshift.

**SMBH binaries.** PG 1302−102 periodicity (Graham et al. 2015). If it is due to relativistic Doppler boosting, UV variations should track optical with **2–3× larger amplitude** (D'Orazio et al. 2015). This is a direct test with LSST *u* versus *r* phase-folded light curves (est. *u*/*g* amplitude ratio ~1.3–2 at *z* ≈ 0.3). Self-lensing flares last days to a year (D'Orazio & Di Stefano 2018). For separations ≳100 R_s, finite-source effects make them chromatic: the smaller UV-emitting region gives larger magnification in *u* (est.).

**Chromatic quasar microlensing.** Microlensing amplitude rises toward the blue because the UV disc is smaller. This is used to measure disc size and temperature profiles (Blackburne et al. 2011; Morgan et al. 2010). In lensed quasars, *u* is the most strongly microlensed band.

**Transients in AGN discs (merger-related, kept).** Kicked BBH mergers in AGN discs are predicted to produce UV/optical flares via ram-pressure stripping of the Hill sphere (McKernan et al. 2019). ZTF19abanrhr, a candidate counterpart to S190521g, showed no colour evolution, implying a constant-temperature shock, with a predicted repeat after ~1.6 yr (Graham et al. 2020). In *u*: an AGN flare with constant *u−g* (unlike SNe in AGN, which redden, or normal AGN variability, which follows bluer-when-brighter).

## 9. High-redshift and redshifted UV: SLSNe, PISNe, GRB afterglows

**SLSNe.** Hydrogen-poor SLSNe (Quimby et al. 2011; review Gal-Yam 2019) are UV-bright at early times. The rest-FUV is shaped by metal line blanketing, sensitive to metallicity and temperature (Mazzali et al. 2016). Gaia16apd showed a very UV-bright FUV spectrum (Yan et al. 2017). At *z* ≈ 2–4 (Cooke et al. 2012), *u* samples ≈800–1200 Å, giving dropouts at *z* ≳ 3. LSST expects ~10^4 SLSNe over 10 yr (Villar et al. 2018 discuss rates and metrics; I took this number from memory, so check the paper before quoting it). In *u*: for *z* ~1–2 SLSNe, large object-to-object scatter in *u−g* (est. ~1 mag) encodes metallicity. A UV-weak, long-lived SLSN could be a PISN candidate.

**PISNe / Pop III.** Kasen et al. (2011): PISN light curves last hundreds of days (×(1+z)), and Fe-group-rich ejecta make the UV faint. Shock breakouts reach 10^45–10^46 erg s^−1 for hours, peaking at 30–170 Å. Detection strategies for Pop III PISNe and CCSNe: Whalen et al. (2013a, b). In *u*: persistent red *u−g* or *u* dropout on a year-scale transient. Breakout is unobservable in *u* except via its far-redshifted tail (speculative).

**GRB afterglows and orphan afterglows.** GRB 090423 at *z* ≈ 8.2 shows that afterglows are bright beacons to high *z* (Tanvir et al. 2009). Optical surveys find "dirty fireball" and orphan candidates (Ho et al. 2022, ZTF). Radio orphan prospects: Ghirlanda et al. (2014). In *u*: a fast-fading power-law transient with *u−g* ≳ 1.5–3 (est.) at *z* ≳ 3, against blue *u−g* ≈ 0 to +0.3 for a low-*z* afterglow (est., β ≈ 0.7–1 spectrum). A single *u* non-detection simultaneous with *g* gives a photometric redshift for free.

## 10. Stellar flares (science case and dominant contaminant)

**Physics.** M-dwarf white-light flares are a hot (T_BB ≈ 9000–14,000 K) continuum plus Balmer continuum emission (Kowalski et al. 2013). NUV/blue ratios measure the Balmer jump on ~1 s timescales (Kowalski et al. 2016). Against a cool (*u−g* ≈ 2.5–3) photosphere, this gives Δ*u* ≫ Δ*g*. The canonical 9000 K blackbody under-predicts GALEX NUV flare energies by up to ×6.5, and FUV by ×30 for fully convective stars (Jackman et al. 2023). Effective NUV+optical temperature ≈10,700 K.

**Examples.**
- SDSS Stripe 82: 271 flares in *u*/*g* among 50,130 M dwarfs; rate ≥1.3 flares hr^−1 deg^−2 for Δ*u* ≥ 0.7 mag at *u*<22, strongly concentrated within 300 pc of the plane (Kowalski et al. 2009).
- GALEX TDS: M-dwarf flares up to |Δm| = 4.6 mag (Gezari et al. 2013).
- GALEX dMe flares: Welsh et al. (2006, 2007); energetic flare on GJ 3685A (Robinson et al. 2005).
- 1904 short (<5 min) NUV flares on Kepler stars, flux enhancements 1.5–1700× (Brasseur et al. 2019).
- Giant YZ CMi flare: NUV ×100 (Kowalski et al. 2016).
- ASASSN-16ae on an L0 dwarf: ΔV < −11 (Schmidt et al. 2016).

**LSST *u* signature.** A single *u* epoch brighter by 1–5 mag with a modest *g* counterpart, or none if *g* is taken at another time. A faint red quiescent counterpart is usually present in deep templates. Flares on stars below template depth (L dwarfs, distant halo M dwarfs) appear as "hostless" fast *u* transients. These are the main false positives for fast extragalactic searches (Kulkarni & Rau 2006; Berger et al. 2013, who also discuss implications for LSST).

**Caveats.** Minute-scale durations mean amplitudes are diluted within 38 s exposures only for the shortest flares. Flares are recognisable through deep-template counterparts and Galactic-latitude dependence.

## 11. Accreting white dwarfs

- **Micronovae** (Scaringi et al. 2022): localised thermonuclear bursts on magnetic accreting WDs, brightening by about ×3 in TESS within <1 h and lasting ~10 h. Expected to be bluer than the quiescent disc (est.), so Δ*u* > Δ*g*.
- **Dwarf novae and the UV delay.** In outside-in outbursts the UV rises ~0.5–1 d after the optical, because the inner disc heats last (Hassall et al. 1983; Lasota 2001 review of the disc instability model). In *u*: *u* lags *g* on the rise, so *u−g* first reddens and then turns blue. AM CVn systems (Solheim 2010) show helium-disc analogues with shorter timescales.
- **Novae.** UV evolution follows the shrinking photosphere and the shift of the SED from optical to UV/X-ray. Review: Chomiuk et al. (2021). M31N 2008-12a: about yearly recurrence, very fast evolution, Swift UV coverage (Darnley et al. 2016). In *u*: Balmer-continuum and emission-line-dominated excess. *u* declines more slowly than *g*/*r* in the nebular phase (est.).
- **Symbiotics and T CrB.** T CrB entered a high (super-active) state in 2015, with an ~20× accretion rate, mirroring the 1936–46 pre-eruption high state (Luna et al. 2020; Schaefer 2023). There is a pre-eruption dip (Pei et al. 2026) and HST/Swift monitoring of the high state (Luna et al. 2026). As of mid-2026 the predicted eruption had not been reported (e.g. Pei et al. 2026, MNRAS, "When will T CrB next erupt"). Flickering from the accretion disc dominates in *U*; the red giant dominates *V* and redder bands. So *U* flickering amplitudes (minutes) and high-state brightening are much larger than in *V* (UBV flickering reports are mostly ATels, e.g. Zamanov et al., and are not peer-reviewed). For LSST, *u* is where symbiotic accretion variability is visible above the giant.

## 12. Hot compact pulsators and binaries

- **ZZ Cetis.** Amplitude increases toward the UV because flux perturbations are steeper on the Wien side. HST UV versus optical amplitudes were used to identify modes and constrain T_eff (Robinson et al. 1995). Outbursting DAVs show flux increases up to ~15% for hours, recurring over days (Bell et al. 2016). The *u* amplitude should exceed *g* (est. 1.3–1.5×), so *u* helps mode identification. But 100–1500 s periods are only sampled randomly by LSST visits (useful for variability detection, not period finding without many epochs).
- **BLAPs** (Pietrukowicz et al. 2017; amplitudes 0.2–0.4 mag, periods of tens of minutes) and **high-gravity BLAPs** (Kupfer et al. 2019; 200–475 s, *g−r* ≤ −0.1, amplitudes >5%): hot, so the *u* amplitude is similar to or slightly larger than *g*. Their blue *u−g* plus large single-epoch scatter makes them selectable.
- **Ultracompact WD binaries.** ZTF J1539+5027, P ≈ 7 min (Burdge et al. 2019). Eclipse depths are chromatic.
- **sdB stars and reflection-effect binaries** (Heber 2016). The irradiated companion's light rises to the red, so amplitude is *smallest* in *u*, a useful negative chromatic signature.

## 13. Massive stars

- **LBVs in S Dor phases** move between hot (≈2×10^4 K) and cool (≈8×10^3 K) states at roughly constant L_bol, with ΔV ~1–2.5 mag over years (Humphreys & Davidson 1994; AG Car in Groh et al. 2009). For a constant-L blackbody, *u* changes 0.6–0.9 mag less than *V* (est.). The cool phase's Balmer jump suppresses *u* further, so Δ*u* can be near zero while *V* brightens by 2 mag. This decoupling distinguishes S Dor variation from giant eruptions, where L_bol rises.
- **SN impostors and precursors.** Diverse giant eruptions (Smith et al. 2011); SN 2009ip (Pastorello et al. 2013); months-long precursors before interacting SNe (Strotjohann et al. 2021). The *u* colour constrains eruption temperature; no systematic *u* data exist yet.
- **Be stars.** Disc build-up and dissipation (Rivinius et al. 2013). The disc adds free-free and bound-free emission, with the Balmer continuum in emission or absorption depending on inclination. Chromatic, but small amplitude (~0.1–0.3 mag, est.).
- **Luminous red novae (stellar mergers; merger-related, kept).** V1309 Sco (Tylenda et al. 2011); extragalactic LRNe (Pastorello et al. 2019); light-curve model (Matsumoto & Metzger 2022). A short blue first peak is followed by a very red plateau, so *u* collapses relative to *r*.

## 14. Young stellar objects

**Physics.** Magnetospheric accretion shocks produce Balmer continuum and a hot (≈10^4 K) UV excess (Gullbring et al. 1998, 2000; Herczeg & Hillenbrand 2008; Hartmann, Herczeg & Calvet 2016). **Bursters** (accretion-dominated) brighten most in *u*. **Dippers** (dust occultation) fade with ISM-like or greyer chromaticity (Cody et al. 2014). Episodic accretion (EXor/FUor; Audard et al. 2014; Fischer et al. 2023): FUors show cool, supergiant-like disc spectra (Hartmann & Kenyon 1996), so an FUor brightening comes with a *relative* UV deficit compared with magnetospheric accretion.

**Observations.** CFHT/MegaCam *u*+*r* monitoring of NGC 2264 (Venuti et al. 2014, 2015). UV excess spans a few 0.1 to ~3 mag. Accretors are significantly more variable than non-accretors, especially in *u*, and *u* variability correlates with UV excess.

**LSST *u* signature.** Δ*u* ≫ Δ*r* bursts over hours to days; *u−r* correlated with brightness. Burster/dipper classification uses the sign and slope of the *u*-versus-*r* relation. Caveat: star-forming regions are often in the low-*u* Galactic-plane region and heavily extincted (A_u ≈ 1.6 A_V).

## 15. Hypothetical and exotic items (speculative)

- **WD tidal disruption or compression by IMBHs.** Thermonuclear ignition gives fast, Ia-like, possibly UV/X-ray-bright transients (Rosswog et al. 2009; MacLeod et al. 2016). In *u*: a fast, off-nuclear transient with an early UV flash, then rapid blanketing (speculative).
- **AIC and WD–NS/BH mergers.** Ni-rich, rapid, faint outflows (Metzger et al. 2009, 2012). Likely red (UV deficit) because of Fe-group lines (est.).
- **Failed-SN unnovae** (Section 4) and **Pop III PISN breakout** (Section 9).
- **PBH microlensing chromaticity.** HSC M31 constraints (Niikura et al. 2019). During finite-source or limb crossings, limb darkening is stronger at short wavelengths, so microlensing becomes chromatic at the few-% level in *u* (est.). Point-lens events are otherwise achromatic, so a chromatic event flags finite-source or blending effects.
- **Magnetar-boosted merger-novae** (Yu et al. 2013) are a kilonova variant and are excluded per scope except as a pointer.
- **Fast UV flares from LFBOT engines** (AT2022tsd) and **AGN-disc BBH mergers** sit between established and speculative (Sections 6 and 8).

---

## 16. UV-mission reviews and white papers used

| Source | What it contributes |
|---|---|
| Sagiv et al. 2014 (ULTRASAT concept) | Original wide-field UV transient case: SN shock breakout/cooling, TDEs, flares, AGN |
| Shvartzvald et al. 2024 (ULTRASAT, ApJ 964, 74) | 204 deg², 230–290 nm, 22.5 mag in 900 s; minutes-cadence, months-long light curves; volume comparable to LSST; launch planned 2027. Main SN/merger cases |
| Ganot et al. 2016 | GALEX/PTF pilot; early-UV SN rates for PTF/ZTF/LSST/ULTRASAT |
| Kulkarni et al. 2021 (UVEX) | FUV+NUV synoptic all-sky survey 50/100× deeper than GALEX; cadenced LMC/SMC; dynamic-universe pillar (SN, TDE, flares, hot stars) |
| Werner et al. 2024; Krtička et al. 2024; Zajaček et al. 2024 (QUVIK I–III) | Two-band UV smallsat: stellar transients, novae, hot stars, pulsators (I, II); AGN and nuclear transients (III) |
| Côté et al. 2025 (CASTOR, JATIS) | Wide-field UV/blue imaging mission concept (no arXiv found; DOI verified) |
| Dorsman et al. 2023 (Dorado case study) | Wide-field UV GW follow-up prospects; general UV transient yields |
| Gezari et al. 2013; Hung et al. 2016 (GALEX TDS I, II) | UV variable census (62% AGN, 10% stars); flares to 4.6 mag; quasar UV structure function 5× optical; wavelength-dependent AGN variability |
| Welsh et al. 2006, 2007; Robinson et al. 2005; Brasseur et al. 2019; Jackman et al. 2023 | GALEX flare studies; NUV flare energetics and model corrections |
| Roming et al. 2005; Brown et al. 2009, 2014 (Swift/UVOT, SOUSA) | UVOT instrument and SN UV light-curve archive underlying the Ia NUV studies (Milne et al. 2013) |
| Tandon et al. 2017 (AstroSat/UVIT) | UVIT performance; UV imaging used in cluster/hot-star variability work |
| LUVOIR Team 2019; Gaudi et al. 2020 (HabEx) | Flagship UV cases (stellar activity, accretion, hot stars) relevant to the HWO era; few cadence-specific predictions |
| Brown 2019 (Astro2020 BAAS, "Keeping an Ultraviolet Eye on Supernovae") | Astro2020 white paper making the UV SN case (title verified on ADS; content not read) |
| LSST Science Collaboration 2009; Ivezić et al. 2019 | LSST design, *u* depth, science drivers |
| Bianco et al. 2022; PSTN-053/055/056 (SCOC); Hambleton et al. 2023 | Cadence process; *u* exposure (1×30 s → 1×38 s), *u* visit fraction, filter balance; TVS roadmap |
| Crenshaw et al. 2025; Holwerda et al. 2018 | *u* strategy versus photo-z and *u*-dropout counts; matched *U* in DDFs |

---

## 17. References

All entries below were checked against NASA ADS and/or arXiv (author, year, title, ID/DOI). Rubin technical notes were checked by downloading the documents.

- Andreoni, I., et al. 2022, *A very luminous jet from the disruption of a star by a massive black hole*, Nature 612, 430. arXiv:2211.16530
- Arcavi, I., et al. 2014, *A Continuum of H- to He-Rich Tidal Disruption Candidates With a Preference for E+A Galaxies*, ApJ 793, 38. arXiv:1405.1415
- Audard, M., et al. 2014, *Episodic Accretion in Young Stars*, PPVI. arXiv:1401.3368
- Bell, K. J., et al. 2016/2017, *The First Six Outbursting Cool DA White Dwarf Pulsators*, ASPC 509, 303. arXiv:1609.09097
- Berger, E., et al. 2013, *A Search for Fast Optical Transients in the Pan-STARRS1 Medium-Deep Survey…Implications for LSST*, ApJ 779, 18. arXiv:1307.5324
- Bersten, M. C., et al. 2018, *A surge of light at the birth of a supernova*, Nature 554, 497. arXiv:1802.09360
- Bianco, F. B., et al. 2022, *Optimization of the Observing Cadence for the Rubin Observatory LSST*, ApJS 258, 1. arXiv:2108.01683
- Blackburne, J. A., et al. 2011, *Sizes and Temperature Profiles of Quasar Accretion Disks from Chromatic Microlensing*, ApJ 729, 34. arXiv:1007.1665
- Brasseur, C. E., et al. 2019, *Short-duration Stellar Flares in GALEX Data*, ApJ 883, 88. arXiv:1908.08377. DOI:10.3847/1538-4357/ab3df8
- Bricman, K., & Gomboc, A. 2020, *The Prospects of Observing TDEs with LSST*, ApJ 890, 73. arXiv:1906.08235
- Brown, P. J., et al. 2009, *Ultraviolet Light Curves of Supernovae with the Swift UVOT*, AJ 137, 4517. arXiv:0803.1265
- Brown, P. J., et al. 2014, *SOUSA: the Swift Optical/Ultraviolet Supernova Archive*, Ap&SS 354, 89. arXiv:1407.3808
- Brown, P. J., et al. 2017, *Reddened, Redshifted, or Intrinsically Red? Understanding NUV Colors of Type Ia Supernovae*, ApJ 836, 232. arXiv:1706.04439
- Brown, P. 2019, *Keeping an Ultraviolet Eye on Supernovae*, BAAS 51(3), 457 (Astro2020 white paper; bibcode 2019BAAS...51c.457B)
- Burdge, K. B., et al. 2019, *General relativistic orbital decay in a seven-minute-orbital-period eclipsing binary system*, Nature 571, 528. arXiv:1907.11291
- Cao, Y., et al. 2015, *A strong ultraviolet pulse from a newborn type Ia supernova*, Nature 521, 328. arXiv:1505.05158
- Chomiuk, L., Metzger, B. D., & Shen, K. J. 2021, *New Insights into Classical Novae*, ARA&A 59, 391. arXiv:2011.08751
- Clayton, G. C. 1996, *The R Coronae Borealis Stars*, PASP 108, 225. DOI:10.1086/133715
- Cody, A. M., et al. 2014, *CSI 2264: Simultaneous optical and infrared light curves of young disk-bearing stars in NGC 2264*, AJ 147, 82. arXiv:1401.6582
- Cooke, J., et al. 2012, *Superluminous supernovae at redshifts of 2.05 and 3.90*, Nature 491, 228. arXiv:1211.2003
- Coppejans, D. L., et al. 2020, *A mildly relativistic outflow from the energetic FBOT CSS161010*, ApJL 895, L23. arXiv:2003.10503
- Côté, P., et al. 2025, *The CASTOR mission*, JATIS 11(4), 042202. DOI:10.1117/1.JATIS.11.4.042202
- Crenshaw, J. F., et al. 2025, *Quantifying the Impact of LSST u-band Survey Strategy on Photometric Redshift Estimation and the Detection of Lyman-break Galaxies*, ApJS 281, 54. arXiv:2503.06016
- Darnley, M. J., et al. 2016, *M31N 2008-12a – the remarkable recurrent nova in M31: Pan-chromatic observations of the 2015 eruption*, ApJ 833, 149. arXiv:1607.08082
- De, K., et al. 2019, *ZTF 18aaqeasu (SN 2018byg): A Massive Helium-shell Double Detonation on a Sub-Chandrasekhar-mass White Dwarf*, ApJL 873, L18. arXiv:1901.00874
- D'Orazio, D. J., Haiman, Z., & Schiminovich, D. 2015, *Relativistic boost as the cause of periodicity in a massive black-hole binary candidate*, Nature 525, 351. arXiv:1509.04301
- D'Orazio, D. J., & Di Stefano, R. 2018, *Periodic self-lensing from accreting massive black hole binaries*, MNRAS 474, 2975. arXiv:1707.02335
- Dorsman, B., et al. 2023, *Prospects of Gravitational-wave Follow-up through a Wide-field Ultraviolet Satellite: A Dorado Case Study*, ApJ 944, 126. arXiv:2206.09696
- Drout, M. R., et al. 2014, *Rapidly-Evolving and Luminous Transients from Pan-STARRS1*, ApJ 794, 23. arXiv:1405.3668
- Fischer, W. J., et al. 2023, *Accretion Variability as a Guide to Stellar Mass Assembly*, PPVII. arXiv:2203.11257
- Gal-Yam, A. 2019, *The Most Luminous Supernovae*, ARA&A 57, 305. arXiv:1812.01428
- Gal-Yam, A., et al. 2022, *A WC/WO star exploding within an expanding carbon–oxygen–neon nebula*, Nature 601, 201. arXiv:2111.12435
- Ganot, N., et al. 2016, *The Detection Rate of Early UV Emission from Supernovae: A Dedicated GALEX/PTF Survey and Calibrated Theoretical Estimates*, ApJ 820, 57. arXiv:1412.4063
- Gaudi, B. S., et al. 2020, *The Habitable Exoplanet Observatory (HabEx) Mission Concept Study Final Report*. arXiv:2001.06683
- Gezari, S., et al. 2008, *Probing Shock Breakout with Serendipitous GALEX Detections of Two SNLS Type II-P Supernovae*, ApJL 683, L131. arXiv:0804.1123
- Gezari, S., et al. 2012, *An ultraviolet–optical flare from the tidal disruption of a helium-rich stellar core*, Nature 485, 217. arXiv:1205.0252
- Gezari, S., et al. 2013, *The GALEX Time Domain Survey I. Selection and Classification of Over a Thousand UV Variable Sources*, ApJ 766, 60. arXiv:1302.1581
- Gezari, S. 2021, *Tidal Disruption Events*, ARA&A 59, 21. arXiv:2104.14580
- Ghirlanda, G., et al. 2014, *GRB Orphan Afterglows in Present and Future Radio Transient Surveys*, PASA 31, e022. arXiv:1402.6338
- Gomez, S., et al. 2023, *Identifying Tidal Disruption Events with an Expansion of the FLEET Machine-learning Algorithm*, ApJ 949, 113. arXiv:2210.10810
- Graham, M. J., et al. 2015, *A possible close supermassive black-hole binary in a quasar with optical periodicity*, Nature 518, 74. arXiv:1501.01375
- Graham, M. J., et al. 2020, *Candidate Electromagnetic Counterpart to the Binary Black Hole Merger GW Event S190521g*, PRL 124, 251102. arXiv:2006.14122
- Groh, J. H., et al. 2009, *On the Nature of the Prototype LBV AG Carinae. I.*, ApJ 698, 1698. arXiv:0904.2363
- Gullbring, E., et al. 1998, *Disk Accretion Rates for T Tauri Stars*, ApJ 492, 323. DOI:10.1086/305032
- Gullbring, E., et al. 2000, *The Structure and Emission of the Accretion Shock in T Tauri Stars II: the Ultraviolet Continuum Emission*, ApJ 544, 927. arXiv:astro-ph/0008203
- Hambleton, K. M., et al. 2023, *Rubin Observatory LSST Transients and Variable Stars Roadmap*, PASP 135, 105002. arXiv:2208.04499
- Hammerstein, E., et al. 2023, *The Final Season Reimagined: 30 Tidal Disruption Events from the ZTF-I Survey*, ApJ 942, 9. arXiv:2203.01461
- Hartmann, L., & Kenyon, S. J. 1996, *The FU Orionis Phenomenon*, ARA&A 34, 207. DOI:10.1146/annurev.astro.34.1.207
- Hartmann, L., Herczeg, G., & Calvet, N. 2016, *Accretion onto Pre-Main-Sequence Stars*, ARA&A 54, 135. DOI:10.1146/annurev-astro-081915-023347
- Hassall, B. J. M., et al. 1983, *Ultraviolet and optical observations of the dwarf novae VW and WX Hydri during outburst*, MNRAS 203, 865. DOI:10.1093/mnras/203.3.865
- Heber, U. 2016, *Hot Subluminous Stars*, PASP 128, 082001. arXiv:1604.07749
- Herczeg, G. J., & Hillenbrand, L. A. 2008, *UV Excess Measures of Accretion onto Young Very Low-Mass Stars and Brown Dwarfs*, ApJ 681, 594. arXiv:0801.3525
- Hinkle, J. T., et al. 2025, *The most energetic transients: Tidal disruptions of high-mass stars*, Sci. Adv. 11, eadt0074. arXiv:2405.08855. DOI:10.1126/sciadv.adt0074
- Hiramatsu, D., et al. 2023, *From Discovery to the First Month of the Type II Supernova 2023ixf*, ApJL 955, L8. arXiv:2307.03165
- Ho, A. Y. Q., et al. 2020, *The Koala: A Fast Blue Optical Transient with Luminous Radio Emission from a Starburst Dwarf Galaxy at z=0.27*, ApJ 895, 49. arXiv:2003.01222
- Ho, A. Y. Q., et al. 2022, *Cosmological Fast Optical Transients with ZTF: A Search for Dirty Fireballs*, ApJ 938, 85. arXiv:2201.12366
- Ho, A. Y. Q., et al. 2023a, *A Search for Extragalactic Fast Blue Optical Transients in ZTF and the Rate of AT2018cow-like Transients*, ApJ 949, 120. arXiv:2105.08811
- Ho, A. Y. Q., et al. 2023b, *Minutes-duration optical flares with supernova luminosities*, Nature 623, 927. arXiv:2311.10195
- Holwerda, B. W., et al. 2018, *LSST White Paper: The Case for Matching U-band on Deep Drilling Fields*. arXiv:1812.03144
- Hosseinzadeh, G., et al. 2017a, *Early Blue Excess from the Type Ia Supernova 2017cbv*, ApJL 845, L11. arXiv:1706.08990
- Hosseinzadeh, G., et al. 2017b, *Type Ibn Supernovae Show Photometric Homogeneity and Spectral Diversity at Maximum Light*, ApJ 836, 158. arXiv:1608.01998
- Hosseinzadeh, G., et al. 2022, *Constraining the Progenitor System of the Type Ia Supernova 2021aefx*, ApJL 933, L45. arXiv:2205.02236
- Hosseinzadeh, G., et al. 2023, *The Early Light Curve of SN 2023bee*, ApJL 953, L15. arXiv:2305.03071
- Humphreys, R. M., & Davidson, K. 1994, *The Luminous Blue Variables: Astrophysical Geysers*, PASP 106, 1025. DOI:10.1086/133478
- Hung, T., et al. 2016, *The GALEX Time Domain Survey. II. Wavelength-Dependent Variability of AGN in the PS1 MDS*, ApJ 833, 226. arXiv:1609.06307
- Inkenhaag, A., et al. 2023, *Late time HST UV and optical observations of AT 2018cow*, MNRAS 525, 4042. arXiv:2308.07381
- Ivezić, Ž., et al. 2019, *LSST: From Science Drivers to Reference Design and Anticipated Data Products*, ApJ 873, 111. arXiv:0805.2366
- Jackman, J. A. G., et al. 2023, *Extending optical flare models to the UV: results from comparing TESS and GALEX flare observations for M dwarfs*, MNRAS 519, 3564. arXiv:2210.15688
- Jacobson-Galán, W. V., et al. 2023, *SN 2023ixf in Messier 101: Photo-ionization of Dense, Close-in Circumstellar Material*, ApJL 954, L42. arXiv:2306.04721
- Jiang, J.-A., et al. 2017, *A hybrid type Ia supernova with an early flash triggered by helium-shell detonation*, Nature 550, 80. arXiv:1710.01824
- Kasen, D. 2010, *Seeing the Collision of a Supernova with its Companion Star*, ApJ 708, 1025. arXiv:0909.0275
- Kasen, D., Woosley, S. E., & Heger, A. 2011, *Pair Instability Supernovae: Light Curves, Spectra, and Shock Breakout*, ApJ 734, 102. arXiv:1101.3336
- Kessler, R., et al. 2019, *Models and Simulations for PLAsTiCC*, PASP 131, 094501. arXiv:1903.11756
- Kowalski, A. F., et al. 2009, *M Dwarfs in SDSS Stripe 82: Photometric Light Curves and Flare Rate Analysis*, AJ 138, 633. arXiv:0906.2030
- Kowalski, A. F., et al. 2013, *Time-Resolved Properties and Global Trends in dMe Flares from Simultaneous Photometry and Spectra*, ApJS 207, 15. arXiv:1307.2099
- Kowalski, A. F., et al. 2016, *M Dwarf Flare Continuum Variations on One-second Timescales*, ApJ 820, 95. arXiv:1602.04879
- Krtička, J., et al. 2024, *Science with a small two-band UV-photometry mission II: Observations of stars and stellar systems*, SSRv. arXiv:2306.15081
- Kulkarni, S. R., & Rau, A. 2006, *The Nature of the Deep Lens Survey Fast Transients*, ApJL 644, L63. arXiv:astro-ph/0604343
- Kulkarni, S. R., et al. 2021, *Science with the Ultraviolet Explorer (UVEX)*. arXiv:2111.15608
- Kupfer, T., et al. 2019, *A New Class of Large-amplitude Radial-mode Hot Subdwarf Pulsators*, ApJL 878, L35. arXiv:1906.00979
- LaMassa, S. M., et al. 2015, *The Discovery of the First "Changing Look" Quasar*, ApJ 800, 144. arXiv:1412.2136
- Lasota, J.-P. 2001, *The disc instability model of dwarf novae and low-mass X-ray binary transients*, New Astron. Rev. 45, 449. arXiv:astro-ph/0102072
- Lovegrove, E., & Woosley, S. E. 2013, *Very Low Energy Supernovae from Neutrino Mass Loss*, ApJ 769, 109. arXiv:1303.5055
- LSST Science Collaboration 2009, *LSST Science Book, Version 2.0*. arXiv:0912.0201
- Luna, G. J. M., et al. 2020, *Increasing Activity in T CrB Suggests Nova Eruption Is Impending*, ApJL 902, L14. arXiv:2009.11902
- Luna, G. J. M., et al. 2026, *Evolution of the recent high-accretion state of the recurrent nova T CrB: HST, Swift, NuSTAR, and XMM-Newton observations*, A&A 707, A102. arXiv:2601.16190
- LUVOIR Team 2019, *The LUVOIR Mission Concept Study Final Report*. arXiv:1912.06219
- MacLeod, C. L., et al. 2010, *Modeling the Time Variability of SDSS Stripe 82 Quasars as a Damped Random Walk*, ApJ 721, 1014. arXiv:1004.0276
- MacLeod, C. L., et al. 2016, *A systematic search for changing-look quasars in SDSS*, MNRAS 457, 389. arXiv:1509.08393
- MacLeod, M., et al. 2016, *Optical Thermonuclear Transients from Tidal Compression of White Dwarfs as Tracers of the Low End of the Massive Black Hole Mass Function*, ApJ 819, 3. arXiv:1508.02399
- Margutti, R., et al. 2019, *An Embedded X-Ray Source Shines through the Aspherical AT 2018cow*, ApJ 872, 18. arXiv:1810.10720
- Matsumoto, T., & Metzger, B. D. 2022, *Light-curve Model for Luminous Red Novae*, ApJ 938, 5. arXiv:2202.10478
- Mazzali, P. A., et al. 2016, *Spectrum formation in superluminous supernovae (Type I)*, MNRAS 458, 3455. arXiv:1603.00388
- McKernan, B., et al. 2019, *Ram-pressure Stripping of a Kicked Hill Sphere: Prompt EM Emission from the Merger of Stellar-mass Black Holes in an AGN Accretion Disk*, ApJL 884, L50. arXiv:1907.03746
- Metzger, B. D., Piro, A. L., & Quataert, E. 2009, *Nickel-rich outflows from accretion discs formed by the accretion-induced collapse of white dwarfs*, MNRAS 396, 1659. arXiv:0812.3656
- Metzger, B. D. 2012, *Nuclear-dominated accretion and subluminous supernovae from the merger of a white dwarf with a neutron star or black hole*, MNRAS 419, 827. arXiv:1105.6096
- Miller, A. A., et al. 2020, *The Spectacular Ultraviolet Flash from the Peculiar Type Ia Supernova 2019yvq*, ApJ 898, 56. arXiv:2005.05972
- Milne, P. A., et al. 2013, *Grouping Normal Type Ia Supernovae by UV to Optical Color Differences*, ApJ 779, 23. arXiv:1308.2703
- Morgan, C. W., et al. 2010, *The Quasar Accretion Disk Size–Black Hole Mass Relation*, ApJ 712, 1129. arXiv:1002.4160
- Mummery, A., et al. 2024, *Fundamental scaling relationships revealed in the optical light curves of tidal disruption events*, MNRAS 527, 2452. arXiv:2308.08255
- Nakar, E., & Sari, R. 2010, *Early Supernovae Light Curves Following the Shock Breakout*, ApJ 725, 904. arXiv:1004.2496
- Ni, Y. Q., et al. 2022, *Infant-phase reddening by surface Fe-peak elements in a normal type Ia supernova*, Nat. Astron. 6, 568. arXiv:2202.08889
- Ni, Y. Q., et al. 2023, *The Origin and Evolution of the Normal Type Ia SN 2018aoz with Infant-phase Reddening and Excess Emission*, ApJ 946, 7. arXiv:2206.12437
- Ni, Y. Q., et al. 2023, *Origin of high-velocity ejecta and early red excess emission in the infant Type Ia supernova 2021aefx*, ApJ 959, 132 (journal ref. from memory; arXiv ID verified). arXiv:2304.00625
- Niikura, H., et al. 2019, *Microlensing constraints on primordial black holes with Subaru/HSC Andromeda observations*, Nat. Astron. 3, 524. arXiv:1701.02151
- Omand, C. M. B., et al. 2026, *Multiwavelength Modeling of the Luminous Fast Blue Optical Transient AT2024wpp*. arXiv:2601.03372
- Pastorello, A., et al. 2013, *Interacting Supernovae and Supernova Impostors: SN 2009ip, is this the End?*, ApJ 767, 1. arXiv:1210.3568
- Pastorello, A., et al. 2019, *Luminous red novae: Stellar mergers or giant eruptions?*, A&A 630, A75. arXiv:1906.00812
- Payne, A. V., et al. 2021, *ASASSN-14ko is a Periodic Nuclear Transient in ESO 253-G003*, ApJ 910, 125. arXiv:2009.03321
- Pei, S., et al. 2026, *Multiwavelength study of the pre-eruption dip in the recurrent nova T Coronae Borealis*, A&A 706, A94. arXiv:2512.19218
- Pei, S., et al. 2026, *When will T Coronae Borealis next erupt as a nova?*, MNRAS 550. arXiv:2607.15245
- Perley, D. A., et al. 2019, *The fast, luminous ultraviolet transient AT2018cow*, MNRAS 484, 1031. arXiv:1808.00969
- Perley, D. A., et al. 2021, *Real-time discovery of AT2020xnd: a fast, luminous ultraviolet transient with minimal radioactive ejecta*, MNRAS 508, 5138. arXiv:2103.01968
- Perley, D. A., et al. 2022, *The Type Icn SN 2021csp*, ApJ 927, 180. arXiv:2111.12110
- Perley, D. A., et al. 2026, *AT 2024wpp: an extremely luminous fast ultraviolet transient powered by accretion onto a black hole*, MNRAS. arXiv:2601.03337. DOI:10.1093/mnras/stag678
- Pietrukowicz, P., et al. 2017, *Blue large-amplitude pulsators as a new class of variable stars*, Nat. Astron. 1, 0166. arXiv:1706.07802
- Piro, A. L. 2013, *Taking the "Un" out of "Unnovae"*, ApJL 768, L14. arXiv:1304.1539
- Polin, A., Nugent, P., & Kasen, D. 2019, *Observational Predictions for Sub-Chandrasekhar Mass Explosions*, ApJ 873, 84. arXiv:1811.07127
- Prentice, S. J., et al. 2018, *The Cow: discovery of a luminous, hot and rapidly evolving transient*, ApJL 865, L3. arXiv:1807.05965
- PSTN-053: Survey Cadence Optimization Committee, *Phase 1 Recommendation* (Rubin Project Science Technical Note), https://pstn-053.lsst.io
- PSTN-055: SCOC, *Phase 2 Recommendations* (2023), https://pstn-055.lsst.io
- PSTN-056: SCOC, *Phase 3 Recommendations* (rev. 2025-01-06), https://pstn-056.lsst.io
- Pursiainen, M., et al. 2018, *Rapidly evolving transients in the Dark Energy Survey*, MNRAS 481, 894. arXiv:1803.04869
- Quimby, R. M., et al. 2011, *Hydrogen-poor superluminous stellar explosions*, Nature 474, 487. arXiv:0910.0059
- Rabinak, I., & Waxman, E. 2011, *The Early UV/Optical Emission from Core-collapse Supernovae*, ApJ 728, 63. arXiv:1002.3414
- Ricci, C., & Trakhtenbrot, B. 2023, *Changing-look active galactic nuclei*, Nat. Astron. 7, 1282. arXiv:2211.05132
- Rivinius, Th., Carciofi, A. C., & Martayan, C. 2013, *Classical Be stars*, A&ARv 21, 69. arXiv:1310.3962
- Robinson, E. L., et al. 1995, *The Pulsation Index, Effective Temperature, and Thickness of the Hydrogen Layer in the Pulsating DA White Dwarf G117-B15A*, ApJ 438, 908. DOI:10.1086/175132
- Robinson, R. D., et al. 2005, *GALEX Observations of an Energetic Ultraviolet Flare on the dM4e Star GJ 3685A*, ApJ 633, 447. arXiv:astro-ph/0507396
- Roming, P. W. A., et al. 2005, *The Swift Ultra-Violet/Optical Telescope*, SSRv 120, 95. arXiv:astro-ph/0507413
- Sagiv, I., et al. 2014, *Science with a Wide-field UV Transient Explorer*, AJ 147, 79. arXiv:1303.6194
- Sapir, N., & Waxman, E. 2017, *UV/Optical Emission from the Expanding Envelopes of Type II Supernovae*, ApJ 838, 130. arXiv:1607.03700
- Scaringi, S., et al. 2022, *Localized thermonuclear bursts from accreting magnetic white dwarfs*, Nature 604, 447. arXiv:2204.09070
- Schaefer, B. E. 2023, *The B & V light curves for recurrent nova T CrB from 1842–2022…*, MNRAS 524, 3146. arXiv:2303.04933
- Schawinski, K., et al. 2008, *Supernova Shock Breakout from a Red Supergiant*, Science 321, 223. arXiv:0803.3596
- Schlafly, E. F., & Finkbeiner, D. P. 2011, *Measuring Reddening with SDSS Stellar Spectra and Recalibrating SFD*, ApJ 737, 103. arXiv:1012.4804
- Schmidt, S. J., et al. 2016, *ASASSN-16ae: A Powerful White-light Flare on an Early-L Dwarf*, ApJL 828, L22. arXiv:1605.04313
- Shvartzvald, Y., et al. 2024, *ULTRASAT: A Wide-field Time-domain UV Space Telescope*, ApJ 964, 74. arXiv:2304.14482
- Smith, N., et al. 2011, *Luminous blue variable eruptions and related transients: diversity of progenitors and outburst properties*, MNRAS 415, 773. arXiv:1010.3718
- Soderberg, A. M., et al. 2008, *An extremely luminous X-ray outburst at the birth of a supernova*, Nature 453, 469. arXiv:0802.1712
- Solheim, J.-E. 2010, *AM CVn Stars: Status and Challenges*, PASP 122, 1133. DOI:10.1086/656680
- Somalwar, J. J., et al. 2025, *The First Systematically Identified Repeating Partial Tidal Disruption Event*, ApJ 985, 175. arXiv:2310.03782
- Steidel, C. C., et al. 1996, *Spectroscopic Confirmation of a Population of Normal Star-forming Galaxies at Redshifts z>3*, ApJL 462, L17. arXiv:astro-ph/9602024
- Strotjohann, N. L., et al. 2021, *Bright, Months-long Stellar Outbursts Announce the Explosion of Interaction-powered Supernovae*, ApJ 907, 99. arXiv:2010.11196
- Sun, N.-C., Maund, J. R., & Crowther, P. A. 2022, *A hot and luminous source at the site of the fast transient AT2018cow at 2–3 yr after its explosion*, MNRAS 512, L66. arXiv:2203.01960
- Tandon, S. N., et al. 2017, *In-orbit Performance of UVIT and First Results*, JApA 38, 28. arXiv:1612.00612
- Tanvir, N. R., et al. 2009, *A γ-ray burst at a redshift of z≈8.2*, Nature 461, 1254. arXiv:0906.1577
- Trakhtenbrot, B., et al. 2019a, *A new class of flares from accreting supermassive black holes*, Nat. Astron. 3, 242. arXiv:1901.03731
- Trakhtenbrot, B., et al. 2019b, *1ES 1927+654: An AGN Caught Changing Look on a Timescale of Months*, ApJ 883, 94. arXiv:1903.11084
- Tylenda, R., et al. 2011, *V1309 Scorpii: merger of a contact binary*, A&A 528, A114. arXiv:1012.0163
- Vanden Berk, D. E., et al. 2004, *The Ensemble Photometric Variability of ~25,000 Quasars in SDSS*, ApJ 601, 692. arXiv:astro-ph/0310336
- van Velzen, S., et al. 2011, *Optical Discovery of Probable Stellar Tidal Disruption Flares*, ApJ 741, 73. arXiv:1009.1627
- van Velzen, S., et al. 2019, *Late-time UV Observations of Tidal Disruption Flares Reveal Unobscured, Compact Accretion Disks*, ApJ 878, 82. arXiv:1809.00003
- van Velzen, S., et al. 2021, *Seventeen Tidal Disruption Events from the First Half of ZTF Survey Observations*, ApJ 908, 4. arXiv:2001.01409
- Venuti, L., et al. 2014, *Mapping accretion and its variability in the young open cluster NGC 2264: a study based on u-band photometry*, A&A 570, A82. arXiv:1408.0432
- Venuti, L., et al. 2015, *UV variability and accretion dynamics in the young open cluster NGC 2264*, A&A 581, A66. arXiv:1506.06858
- Villar, V. A., et al. 2018, *Superluminous Supernovae in LSST: Rates, Detection Metrics, and Light-curve Modeling*, ApJ 869, 166. arXiv:1809.07343
- Waxman, E., & Katz, B. 2017, *Shock Breakout Theory*, in Handbook of Supernovae. arXiv:1607.01293
- Welsh, B. Y., et al. 2006, *GALEX high time-resolution ultraviolet observations of dMe flare events*, A&A 458, 921. arXiv:astro-ph/0608254
- Welsh, B. Y., et al. 2007, *The Detection of M Dwarf UV Flare Events in the GALEX Data Archives*, ApJS 173, 673. arXiv:astro-ph/0605328
- Welsh, B. Y., Wheatley, J. M., & Neil, J. D. 2011, *GALEX observations of quasar variability in the ultraviolet*, A&A 527, A15. arXiv:1101.2191
- Werner, N., et al. 2024, *Science with a Small Two-Band UV-Photometry Mission I: Mission Description and Follow-up Observations of Stellar Transients*, SSRv 220, 11. arXiv:2306.15080
- Wevers, T., et al. 2023, *Live to Die Another Day: The Rebrightening of AT 2018fyk as a Repeating Partial Tidal Disruption Event*, ApJL 942, L33. arXiv:2209.07538
- Whalen, D. J., et al. 2013a, *Finding the First Cosmic Explosions. I. Pair-instability Supernovae*, ApJ 777, 110. arXiv:1211.4979
- Whalen, D. J., et al. 2013b, *Finding the First Cosmic Explosions. II. Core-collapse Supernovae*, ApJ 768, 95. arXiv:1209.5459
- Wiseman, P., et al. 2023, *Multiwavelength observations of the extraordinary accretion event AT2021lwx*, MNRAS 522, 3992. arXiv:2303.04412
- Yan, L., et al. 2017, *Far-ultraviolet to Near-infrared Spectroscopy of a Nearby Hydrogen-poor Superluminous Supernova Gaia16apd*, ApJ 840, 57. arXiv:1611.02782
- Yao, Y., et al. 2023, *Tidal Disruption Event Demographics with ZTF*, ApJL 955, L6. arXiv:2303.06523
- Yao, Y., et al. 2025, *A Massive Black Hole 0.8 kpc from the Host Nucleus Revealed by the Offset TDE AT2024tvd*. arXiv:2502.17661
- Yu, Y.-W., Zhang, B., & Gao, H. 2013, *Bright "Merger-nova" from the Remnant of a Neutron Star Binary Merger*, ApJL 776, L40. arXiv:1308.0876
- Zabludoff, A., et al. 2021, *Distinguishing Tidal Disruption Events from Impostors*, SSRv 217, 54. arXiv:2103.12150
- Zajaček, M., et al. 2024, *Science with a small two-band UV-photometry mission III: Active Galactic Nuclei and nuclear transients*, SSRv. arXiv:2306.15082
- Zimmerman, E. A., et al. 2024, *The complex circumstellar environment of supernova 2023ixf*, Nature 627, 759. arXiv:2310.10727

### Notes on verification

- **Verified via ADS/arXiv:** every entry above has its author, year and title checked against the ID or DOI shown. Volume and page numbers are partly from memory, and a few may be off by a page or volume. The arXiv/DOI identifiers are the authoritative ones.
- **Statements not tied to a verified reference (marked in the text):**
  - The LFBOT rate "≲0.1% of CCSN" is attributed to Ho et al. (2023a), but the ADS abstract I retrieved was truncated before the rate statement.
  - The SLSN yield for LSST (~10^4) is from memory of Villar et al. (2018).
  - T CrB *U*-band flickering amplitudes come from ATel-level reports (Zamanov et al.) and were not verified in refereed form.
  - The early-excess fraction among SNe Ia ("≲10–30%") is an estimate. I did not verify a specific rate paper (e.g. Deckers et al. 2022; Burke et al. 2022) and so do not cite one.
  - Graham et al. (2020) flare amplitude (~0.3–0.4 mag) is an estimate from memory of the figure.
- **Dropped:** a planned limb-darkening microlensing reference (Witt 1995) could not be located on ADS, and the Ien SN 2021yfj discovery paper (Schulze et al. 2025) could not be found in the arXiv/ADS searches I ran. Both were omitted.

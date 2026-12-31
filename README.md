# MMS Turbulence Lab

Load field and particle data from NASA's Magnetospheric Multiscale (MMS) mission on one or all four spacecraft and study them in the browser: event overviews, the upstream solar wind and the region of the interval, plasma parameters, power and wavelet spectra with spectral ranges classified by plasma scale, PDFs, turbulence intensity, structure functions, scale-dependent kurtosis, phase coherence, the energy cascade rate and PVI.

Live app: https://mms-turbulence-lab.streamlit.app

## What it does

**Data**

- **Loads MMS level 2 data** (FSM: level 3) from the MMS Science Data Center (SDC) at LASP and NASA CDAWeb. Burst data and positions come from the SDC, survey data from CDAWeb, which cuts out the interval; where both hold the data, each replaces the other if it cannot be reached. The newest public data date is read from the SDC, so the date range is always current.
- **Instruments:** FGM, SCM, FSM, EDP, EDI, FPI, HPCA, FEEPS, EIS and MEC, on one or all four spacecraft. Data rates, datatypes and variables follow the PySPEDAS MMS load routines, restricted to what the SDC publishes (see `catalog.py`).
- **Several products at once:** build a load list (for example FGM, FPI ions and FEEPS) for one interval.
- **Data availability:** a day timeline of the chosen instrument's files at every data rate, the burst intervals with the scientist-in-the-loop comments, and the survey modes. Pick a burst interval to fill it in.
- **Download estimate:** the size of the files a request needs, how much is already cached and the expected time as a range, from the measured download rate, with a warning before long first loads (FEEPS survey files are 90 to 250 MB per day).
- **Stepping and history:** load the window just before or after the current one, or go back to a recent request, from the sidebar.

**Interval**

- **Event overview:** B, E, density, ion and electron velocity, temperature and ion and electron energy spectrograms on a shared time axis, the standard MMS event plot.
- **Time series** drawn with a min/max envelope so short spikes survive display subsampling; lines break at data gaps. Several datasets are stacked on one time axis, and four-spacecraft data are overlaid per component in the usual MMS colors.
- **Formation:** separations, quality factor, elongation and planarity of the tetrahedron from MEC positions.
- **Location and solar wind:** upstream solar wind and SYM-H from 1-min OMNI, the positions of all loaded spacecraft in the X–Y or X–Z plane against the Shue et al. (1998) magnetopause and the Fairfield (1971) bow shock scaled to the OMNI shock nose, and a label for the interval (solar wind, magnetosheath or magnetosphere, and whether it is near a boundary). The measured field is compared with IGRF plus the Tsyganenko T96 model.
- **Data quality and statistics:** coverage and gaps of every dataset; mean field, fluctuation amplitude δ/|⟨x⟩|, variance anisotropy, correlation time, number of correlation times and stationarity for vector fields; statistics of every variable. All tables can be downloaded, one by one or as one file.

**Plasma environment**

- **Plasma parameters** from FGM and FPI: β, Alfvén speed and Mach number, gyro, lower hybrid and plasma frequencies, inertial lengths and gyroradii, their Taylor-shifted frequencies, and the spacecraft separation in plasma scales. Click a parameter to plot it against time, from fast survey or burst moments.

**Spectra**

- **Power spectral density** (Welch) of any variable or of the trace of a vector, split into non-overlapping power-law ranges found automatically (piecewise fit weighted by the points in each frequency bin, number of ranges by the Bayesian information criterion), set by hand, or found from a slope (the widest range whose fitted index matches it). The automatic fit leaves out the lowest two frequency steps, narrow lines such as the spin tone, and everything near the instrument noise, which is drawn for FGM, SCM and FSM. Ranges are named (energy-containing, inertial, ion transition, sub-ion, sub-electron) from where they sit against the correlation frequency and the ion and electron scales, which can be marked on the spectrum; the slope only confirms the name. In flows slower than twice the Alfvén speed the ion break is expected at the ion gyrofrequency and no electron break is placed, because Taylor's hypothesis fails. Below the spectrum, on request: variance anisotropy, magnetic compressibility and θ_BV, the angle between the mean field and the flow that sets which spectrum (k⊥ or k∥) the spacecraft samples, and the anisotropy spectrum P⊥/P∥.
- **Wavelet spectrogram** (Morlet) of B, E or V, scaled to PSD units, with the cone of influence and the ion gyro, lower hybrid and electron gyro frequencies.

**Intermittency and cascade**

- **PDFs** of values or increments with histograms, kernel density estimates (six kernels of equal width, adjustable bandwidth) and a Gaussian reference; moments with uncertainties from the number of independent samples, percentiles, robust spread, correlation time and the turbulence intensity of Fuchs et al. (2022).
- **Structure functions** S_p(τ) up to order 6, **scale-dependent kurtosis** and scaling exponents ζ_p, with extended self-similarity and the K41 and She–Lévêque predictions.
- **Phase coherence** index C_φ(τ) against copies of the signal with random phases (Hada et al. 2003; Koga et al. 2007), beside the kurtosis of the increments.
- **Energy cascade rate** from the Politano–Pouquet third-order law, using the FPI ion moments and FGM field: ε, ε⁺ and ε⁻ against lag with the inertial range marked, averaged over a chosen range, with its standard error and a check of five conditions the law needs.
- **Partial variance of increments (PVI)** at any lag, averaged over the interval or a moving window, with the strongest events listed.

**Upload** a CDF file: its scalar and vector variables can be studied on every page that does not need other MMS products.

**Several plots:** every analysis page can put more plots, each with its own dataset, variable and settings, one under another in one figure.

**Figures:** the box under every figure sets axis limits and scales, marks, size (page, square, one or two journal columns), font, ticks, line width, panel letters and one of 16 color palettes, four of them for color vision deficiencies. The camera button saves PNG, JPEG, SVG or PDF; SVG and PDF are vector files, the PDF with embedded fonts. The camera button saves PNG or JPEG at 600 dpi, or SVG.

**Export** data to CSV, text, CDF (ISTP) or netCDF-4, or the original CDF files. **Shareable links:** the address holds the spacecraft, products, interval and page, so a copied link or a reload reopens the same view. A link longer than 3 days fills in the form and waits for you to load it. **Orbit plots** of the four spacecraft in GSE, GSM, SM or GEO.

## Run locally

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run main.py
```

Python 3.14 needs numpy 2.3 or newer (pinned in `requirements.txt`).

## Notes on the data

- Products that could not be loaded, or hold no valid values, are listed in the sidebar with the reason.
- With data gaps, the spectra of the blocks between them are averaged with the number of Welch windows as weights.
- Burst data exist only for selected intervals. The form lists the burst segments that cover the chosen window before you load.
- Increments, PVI and wavelets are computed on a uniform time grid, so an increment never spans a data gap.
- Taylor-shifted frequencies assume the flow is much faster than the Alfvén speed; the app warns when V/V_A < 2.
- FEEPS and EIS omnidirectional spectra are the mean over the working telescopes. Dead and hot telescopes are found from their counts and left out, as are the FEEPS spin sectors marked as sunlit in the files, the FEEPS integral channel, and the lowest FEEPS channel (noise or sunlight) except for the electrons of MMS 1. Flat-field corrections are not applied, so use PySPEDAS for publication-grade energetic particle spectra.
- FEEPS survey files are large (90 to 250 MB per day); the first load of a day takes a while, later loads use the local file cache.
- LMN coordinates for FGM come from minimum variance analysis of the loaded interval.
- The region label comes from empirical boundary models, which scatter by about 1 R_E (magnetopause) and 1.5 R_E (bow shock); near a boundary, confirm it in the data. T96 describes the field inside the magnetopause only, and SYM-H stands in for Dst.

## Files

| File | Purpose |
| --- | --- |
| `main.py` | Streamlit app: data form, analysis pages, export |
| `mms_data_slicer.py` | Start file on Streamlit Cloud: runs `main.py` |
| `catalog.py` | Instruments, data rates, datatypes, variables and units |
| `downloader.py` | SDC and CDAWeb download, OMNI solar wind, CDF reading, disk cache, data availability |
| `physics.py` | PSD, spectral ranges, wavelets, statistics, structure functions, phase coherence, cascade rate, anisotropy, PVI, plasma parameters, formation, magnetopause and bow shock models, region, Tsyganenko field |
| `figure_settings.py` | Axis limits and settings under every figure |
| `palettes.py` | Color palettes |
| `export.py` | Files for download: CSV, text, CDF, netCDF |
| `plots.py` | Plotly figures and spectrograms |
| `styles.py` | Theme |
| `mission_svg.py` | Diagrams in the mission dialog |
| `static/pdf/` | Saves figures as PDF in the browser: script, jsPDF, svg2pdf.js and fonts (`LICENSES.txt`) |
| `docs/project_summary.md` | Methods, data sources and references in detail |

## How to cite

See `CITATION.cff`, or "How to Cite This App" at the bottom of the first page.

## Author

Dariusz A. Wójcik, https://dwojcik1.github.io

## License

Open source under the [Apache License 2.0](LICENSE). The files of other projects in `static/pdf/` keep their own licenses.

## Acknowledgements

I thank Dr. David G. Sibeck and Dr. John C. Dorelli for sponsoring my research at NASA Goddard Space Flight Center (GSFC). This work was supported by the THEMIS mission under WBS 960804.01.01.01.

This work relies on the efforts of the whole MMS team, including instrument development, science operations and the Science Data Center at the University of Colorado. Mission overview: Burch et al. (2016), Space Sci. Rev., doi:10.1007/s11214-015-0164-9.

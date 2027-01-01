# MMS Turbulence Lab

A web app for studying plasma turbulence with data of NASA's Magnetospheric Multiscale (MMS) mission. You choose an instrument and an interval; the app downloads the data and computes spectra, increment statistics, the energy cascade rate and the plasma parameters of the interval. There is nothing to install.

Open it at https://mms-turbulence-lab.streamlit.app. The [THEMIS Turbulence Lab](https://themis-turbulence-lab.streamlit.app) does the same for THEMIS and ARTEMIS.

## Data

The app reads level 2 data (level 3 for FSM) of FGM, SCM, FSM, EDP, EDI, FPI, HPCA, FEEPS, EIS and MEC, from one spacecraft or all four. Burst data and positions come from the MMS Science Data Center (SDC) at LASP, survey data and the 1-min OMNI solar wind from NASA CDAWeb. Several products can be loaded for one interval. You can also plot the orbits or upload a CDF file of your own.

Burst data exist only for selected intervals. The form shows which files and burst intervals exist on the chosen day, with the comments of the scientist in the loop, and estimates the size of the download.

## Analysis

The event overview, the time series and a page on data quality show what the interval looks like. The plasma parameters come from FGM and FPI. Another page places the spacecraft against the magnetopause of Shue et al. (1998) and the bow shock of Fairfield (1971), and compares the measured field with IGRF plus the Tsyganenko T96 model.

Power spectra use the Welch method. Their power-law ranges are found automatically, set by hand or searched by slope, and are named from where they sit against the ion and electron scales. There is also a Morlet wavelet spectrogram, and the variance anisotropy and compressibility of the magnetic field.

For intermittency and the cascade there are PDFs with moments and their uncertainties, structure functions up to order 6 with scale-dependent kurtosis and extended self-similarity, the partial variance of increments (PVI), the phase coherence index (Hada et al. 2003; Koga et al. 2007) and the energy cascade rate from the Politano–Pouquet third-order law.

Figures can be sized for a journal column and saved as PNG or JPEG at 600 dpi, or as SVG or PDF. Data can be exported as CSV, text, CDF or netCDF. The address of a page holds the products, the interval and the page, so a copied link reopens the same data.

## Good to know before you use the results

- Taylor-shifted frequencies assume a flow much faster than the Alfvén speed. The app warns when V/V_A is below 2.
- Increments, PVI and wavelets are computed on a uniform time grid, so an increment never spans a data gap.
- The region label comes from boundary models that scatter by about 1 R_E at the magnetopause and 1.5 R_E at the bow shock. Near a boundary, check it in the data. T96 is valid only inside the magnetopause, and SYM-H stands in for Dst.
- LMN coordinates come from minimum variance analysis of the loaded interval.
- FEEPS and EIS spectra are averages over the working telescopes, without flat-field corrections. Use PySPEDAS for energetic particle spectra you want to publish.
- The first load of a day of FEEPS survey data takes a while, because the files are 90 to 250 MB.

## Run it on your computer

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run main.py
```

Python 3.14 needs numpy 2.3 or newer, which `requirements.txt` pins.

The app starts in `main.py`. `views/` has one file per page, `ui/` the controls and forms the pages share, and `session/` the loaded data and the plasma parameters. The analysis is in `physics.py`, the figures in `plots.py` and `figure_settings.py`, and the data access in `downloader.py`, with the list of instruments and products in `catalog.py`. Streamlit Cloud starts the app through `mms_data_slicer.py`.

## Citation

If you use the app in your work, please cite it as given in `CITATION.cff` or under "How to Cite This App" on its first page. Please also cite the instrument papers of the data you use and Burch et al. (2016), Space Sci. Rev., doi:10.1007/s11214-015-0164-9, for the mission.

## Author and license

Dariusz A. Wójcik, https://dwojcik1.github.io

The code is open source under the [Apache License 2.0](LICENSE). The files of other projects in `static/pdf/` keep their own licenses.

## Acknowledgements

I thank Dr. David G. Sibeck and Dr. John C. Dorelli for sponsoring my research at NASA Goddard Space Flight Center (GSFC). This work was supported by the THEMIS mission under WBS 960804.01.01.01.

This work relies on the efforts of the whole MMS team, including instrument development, science operations and the Science Data Center at the University of Colorado.

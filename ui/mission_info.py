"""
The dialog about the MMS mission. Styles live in styles.py, diagrams in mission_svg.py.
"""

import streamlit as st


@st.dialog("MMS Mission", width="large")
def view_mission_modal():
    """MMS mission details. Styles live in styles.py, diagrams in mission_svg.py."""
    from mission_svg import orbit_svg, formation_svg

    st.markdown("""
    <p class="mission-lede">
        NASA's Magnetospheric Multiscale mission studies <strong>magnetic reconnection</strong>, the process
        that converts magnetic energy into particle energy and heat. Four identical spacecraft, launched on
        13 March 2015, fly close enough to resolve the electron diffusion region at its own scale.
    </p>
    """, unsafe_allow_html=True)

    figures = [
        ("4", "", "Identical spacecraft in a tetrahedron"),
        ("7", "km", "Closest spacing flown, 2016"),
        ("30", "ms", "Electron distributions, FPI burst"),
        ("8192", "/s", "Field samples, SCM and EDP burst"),
    ]
    cells = "".join(f'<div class="mission-figure"><div class="value">{value}'
                    + (f'<span class="unit">{unit}</span>' if unit else "")
                    + f'</div><div class="label">{label}</div></div>' for value, unit, label in figures)
    st.markdown(f'<div class="mission-figures">{cells}</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="mission-diagrams">
        <figure class="mission-section">
            <h3>Orbit</h3>
            {orbit_svg()}
            <figcaption>Elliptical orbit at 28° inclination, perigee 1.2 R<sub>E</sub>. Phase 1 crossed the dayside
            magnetopause; phase 2 raised apogee into the magnetotail. Distances to scale.</figcaption>
        </figure>
        <figure class="mission-section">
            <h3>Formation</h3>
            {formation_svg()}
            <figcaption>The tetrahedron is resized for each science phase. Spin-stabilized at 3 rpm,
            so survey particle data come once per spin or faster.</figcaption>
        </figure>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="mission-section">
        <h3>Instruments in This App</h3>
        <table class="mission-table">
            <thead><tr><th>Instrument</th><th>Measures</th><th>Survey</th><th>Burst</th></tr></thead>
            <tbody>
                <tr><td>FGM</td><td>DC magnetic field</td><td>8 to 16 /s</td><td>128 /s</td></tr>
                <tr><td>SCM</td><td>AC magnetic field, waves</td><td>32 /s</td><td>8192 /s</td></tr>
                <tr><td>FSM</td><td>FGM and SCM merged, DC to kHz (L3)</td><td></td><td>8192 /s</td></tr>
                <tr><td>EDP</td><td>Electric field, spacecraft potential</td><td>32 /s</td><td>8192 /s</td></tr>
                <tr><td>EDI</td><td>Electric field and E×B drift from electron beams</td><td>sparse</td><td>sparse</td></tr>
                <tr><td>FPI</td><td>Ion and electron moments and spectra, 10 eV to 30 keV</td><td>4.5 s</td><td>150 / 30 ms</td></tr>
                <tr><td>HPCA</td><td>Ion composition H⁺, He⁺, He⁺⁺, O⁺, 1 eV to 40 keV</td><td>10 s</td><td>10 s</td></tr>
                <tr><td>FEEPS</td><td>Energetic electrons and ions, tens to hundreds of keV</td><td>2.5 s</td><td>0.3 s</td></tr>
                <tr><td>EIS</td><td>Energetic ion composition by time of flight</td><td>2.5 s</td><td>0.6 s</td></tr>
                <tr><td>MEC</td><td>Position, velocity, field-model coordinates</td><td>30 s</td><td></td></tr>
            </tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="mission-section">
        <h3>Science Objectives</h3>
        <ul class="grid-2">
            <li><strong>Reconnection physics</strong> What starts and stops it, and how field lines break and reconnect</li>
            <li><strong>Particle acceleration</strong> How particles are heated and accelerated to high energies</li>
            <li><strong>Turbulence</strong> The role of turbulence in reconnection, and reconnection inside turbulence</li>
            <li><strong>Diffusion region</strong> The structure of the electron diffusion region (EDR)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # Each entry is a peer-reviewed MMS result; links resolve via DOI.
    st.markdown("""
    <div class="mission-section">
        <h3>Selected MMS Results</h3>
        <ul class="grid-2">
            <li><strong>Electron-only reconnection</strong> Reconnection in the turbulent magnetosheath without ion coupling, with super-Alfvénic electron jets.
                <a href="https://doi.org/10.1038/s41586-018-0091-5" target="_blank">Phan et al. 2018, Nature</a></li>
            <li><strong>Turbulence-driven reconnection</strong> 256 reconnection events in 60 magnetosheath turbulence intervals; electron-only events dominate when the correlation length is ≲ 20 d<sub>i</sub>.
                <a href="https://doi.org/10.1063/5.0071106" target="_blank">Stawarz et al. 2022, Phys. Plasmas</a></li>
            <li><strong>Cold ions at the magnetopause</strong> Cold ions of ionospheric origin reduce the Hall current and Hall electric field in magnetopause reconnection.
                <a href="https://doi.org/10.1029/2018GL079051" target="_blank">Toledo-Redondo et al. 2018, GRL</a></li>
            <li><strong>Anomalous electric field in the EDR</strong> In 13 magnetotail EDRs, electromagnetic anomalous viscosity supplies up to ~20% of the reconnection electric field, typically under 5%.
                <a href="https://doi.org/10.1038/s41467-025-65535-z" target="_blank">Zhong et al. 2025, Nat. Commun.</a></li>
            <li><strong>Machine-learning EDR search</strong> A neural network trained on 32 known dayside EDRs found 18 new candidates in phase 1a data.
                <a href="https://doi.org/10.1029/2020EA001530" target="_blank">Lenouvel et al. 2021, Earth Space Sci.</a></li>
            <li><strong>Flux ropes in the magnetotail</strong> Automated survey of 2017 to 2022: 181 ion-scale flux ropes and 263 magnetic loops, sized near the ion gyroradius.
                <a href="https://doi.org/10.1029/2023JA032231" target="_blank">Smith et al. 2024, JGR</a></li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Close", width="stretch"):
        st.rerun()

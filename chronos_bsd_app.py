# -*- coding: utf-8 -*-
# --------------------------------------------------------------
# Chronos-BSD ... an open-source tool for annuality calibration of rockfall block size distributions
# by Mariella Illeditsch
# --------------------------------------------------------------
#
# Code and App Version 2.5
# (c) Mariella Illeditsch, 2026
# mariella.illeditsch@pi-geo.at
# Version 1.0 Mar 2025
# Version 1.1 Mar 2026: line 67: Rounding of volumes removed
# Version 1.2 Jun 2026: adding Rosin-Rammler/Weibull_min
# Version 2.1 Jul 2026: replacing powerlaw by lognorm and adding annuality analysis
# Version 2.2 Oct 2026: adding return periods 500 and 1000
# Version 2.3 Nov 2026: adding KS-Test, sorting parameters and more sample files
# Version 2.4 Nov 2026: adding Poisson-Gamma confindence interval (after Garwood, 1936), removing expon model
# Version 2.5 Nov 2026: determining best-fit, adding figure with confidence band
# 
# --------------------------------------------------------------

import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import base64
import io
from io import BytesIO
from scipy import stats
from PIL import Image
plt.rcParams['mathtext.fontset'] = 'cm'

# --- Konfiguration und Konstanten ---
# Set page configuration
st.set_page_config(
    page_title="Chronos-BSD - Annuality calibration of rockfall block size distributions",
    page_icon="🪨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add this style block to adjust the font size of st.info
st.markdown("""
    <style>
    /* Reduces the font size of the text in st.info boxes */
    div[data-testid="stInfo"] p {
        font-size: smaller;
    }
    /* Style for the annual results */
    .annual_result {
        font-size: 1.1em;
        font-weight: bold;
        color: #004280; /* Streamlit Info-Text-Blau */
        margin-left: 15px;
    }
    .result-label {
        font-weight: normal;
        color: #495057; /* Dunkelgrau */
    }
    </style>
""", unsafe_allow_html=True)

# Path to the logo
LOGO_PATH = "pi-geotechnik-1-RGB-192-30-65.png"

# Example file URLs on GitHub
EXAMPLE_FILES = {
    "Limestone": "https://github.com/pi-geotechnik/BSD/raw/main/blocklist_dachstein_kalk_m3.txt",
    "Paragneiss": "https://github.com/pi-geotechnik/BSD/raw/main/blocklist_langau_paragneis_m3.txt",
    "Rauwacke": "https://github.com/pi-geotechnik/BSD/raw/main/blocklist_mils_rauwacke_m3.txt",
    "Orthogneiss": "https://github.com/pi-geotechnik/BSD/raw/main/blocklist_rossatz_orthogneis_m3.txt",
    "Slate": "https://github.com/pi-geotechnik/BSD/raw/main/blocklist_vals_schiefer_m3.txt",
    "Meta-Sandstone": "https://github.com/pi-geotechnik/BSD/raw/main/blocklist_patergassen_metasandstone_m3.txt"
}

# --- Help functions ---

def calculate_mass_in_tonnes(volume_m3, density_kg_m3):
    """Calculates mass in tonnes from volume in m³ and density in kg/m³."""
    return (volume_m3 * density_kg_m3) / 1000

def calculate_cubic_root(v):
    """Calculates the cubic root of a volume [m³] to get block axis [m]."""
    return (v ** (1/3))

def calculate_and_visualize_percentiles(m_axes):
    """
    Calculates percentiles and visualizes the probability density (PDF)
    and cumulative distribution function (CDF) on normal and log scales.
    """
    steps = np.linspace(0.01, 1.00, num=100)
    percentiles_m_axes = np.quantile(m_axes, steps)

    fig, (ax1, ax2, ax3) = plt.subplots(nrows=1, ncols=3, figsize=(18, 4))

    ax1.hist(m_axes, density=True, bins='auto', histtype='stepfilled', color='tab:blue', alpha=0.3, label='upload pdf')
    ax2.plot(percentiles_m_axes, steps, lw=2.0, color='tab:blue', alpha=0.7, label='upload cdf')
    ax3.plot(percentiles_m_axes, steps, lw=2.0, color='tab:blue', alpha=0.7, label='upload cdf')

    ax1.set_xlim(left=None, right=None)
    ax1.set_xlabel('Block axis a [m]', fontsize=14)
    ax1.set_ylabel('Probability density f(a)', fontsize=14)
    ax2.set_xlim(left=None, right=None)
    ax2.set_xlabel('Block axis a [m]', fontsize=14)
    ax2.set_ylabel('Cumulative probability F(a)', fontsize=14)
    ax3.set_xscale('log')
    from matplotlib.ticker import FuncFormatter
    ax3.xaxis.set_major_formatter(FuncFormatter(lambda y, _: '{:g}'.format(y))) 
    ax3.set_xlabel('Block axis a [m] (log)', fontsize=14)
    ax3.set_ylabel('Cumulative probability F(a)', fontsize=14)
    ax1.legend(loc='best', frameon=False)
    ax2.legend(loc='best', frameon=False)
    ax3.legend(loc='best', frameon=False)
    
    plt.tight_layout()
    return fig
    
def calculate_aic_bic(dist, params, data, k):
    # Log-Likelihood berechnen (unendlich kleine Werte abfangen, um inf zu vermeiden)
    log_p = dist.logpdf(data, *params)
    log_p = np.where(np.isinf(log_p) | np.isnan(log_p), -744.44, log_p) # Schutz vor numerischen Underflows
    log_lik = np.sum(log_p)

    n = len(data)

    # Automatische Anpassung der freien Parameter (k):
    # Wenn der Location-Parameter (normalerweise params[-2] bei SciPy) exakt 0 ist,
    # bedeutet das, dass floc=0 aktiv war und wir einen freien Parameter weniger haben.
    actual_k = k
    if len(params) >= 2 and np.isclose(params[-2], 0.0, atol=1e-9):
        actual_k = max(1, k - 1)

    aic = 2 * actual_k - 2 * log_lik
    bic = actual_k * np.log(n) - 2 * log_lik
    return aic, bic

def fit_distributions_and_visualize(m_axes, selected_distributions):
    """
    Fits selected probability distributions to the data and visualizes their
    PDFs, CDFs, and Log-Survival (CCDF) curves for upper tail diagnostics.
    """
    fig, (ax4, ax5, ax6) = plt.subplots(nrows=1, ncols=3, figsize=(18, 4))

    ax4.hist(m_axes, color='tab:blue', density=True, bins='auto', histtype='stepfilled', alpha=0.3, label='upload pdf')
    steps = np.linspace(0.01, 1.00, num=100)
    percentiles_m_axes = np.quantile(m_axes, steps)
    ax5.plot(percentiles_m_axes, steps, lw=8.0, color='tab:blue', alpha=0.3, label='upload cdf')
    ax6.plot(percentiles_m_axes, 1 - steps, lw=8.0, color='tab:blue', alpha=0.3, label='upload tail')

    if 'genexpon' in selected_distributions:
        a1, b1, c1, loc1, scale1 = stats.genexpon.fit(m_axes)
        if loc1 < 0:
            a1, b1, c1, loc1, scale1 = stats.genexpon.fit(m_axes, floc=0)
        X1 = np.linspace(stats.genexpon.ppf(0.001, a1, b1, c1, loc=loc1, scale=scale1), stats.genexpon.ppf(0.999, a1, b1, c1, loc=loc1, scale=scale1), len(m_axes))
        ax4.plot(X1, stats.genexpon.pdf(X1, a1, b1, c1, loc=loc1, scale=scale1), '#800020', lw=1.0, alpha=0.7, label='genexpon pdf')
        ax5.plot(X1, stats.genexpon.cdf(X1, a1, b1, c1, loc=loc1, scale=scale1), '#800020', lw=1.0, alpha=0.7, label='genexpon cdf')
        ax6.plot(X1, 1 - stats.genexpon.cdf(X1, a1, b1, c1, loc=loc1, scale=scale1), '#800020', lw=1.0, alpha=0.7, label='genexpon tail')
        st.session_state.a1, st.session_state.b1, st.session_state.c1, st.session_state.loc1, st.session_state.scale1 = a1, b1, c1, loc1, scale1

    if 'lognorm' in selected_distributions:
        s4, loc4, scale4 = stats.lognorm.fit(m_axes)
        if loc4 < 0:
            s4, loc4, scale4 = stats.lognorm.fit(m_axes, floc=0)
        elif loc4 >= np.min(m_axes):
            s4, loc4, scale4 = stats.lognorm.fit(m_axes, floc=np.min(m_axes) * 0.95)
        X4 = np.linspace(stats.lognorm.ppf(0.001, s4, loc=loc4, scale=scale4), stats.lognorm.ppf(0.999, s4, loc=loc4, scale=scale4), len(m_axes))
        ax4.plot(X4, stats.lognorm.pdf(X4, s4, loc=loc4, scale=scale4), '#006400', lw=1.0, alpha=0.7, label='lognorm pdf')
        ax5.plot(X4, stats.lognorm.cdf(X4, s4, loc=loc4, scale=scale4), '#006400', lw=1.0, alpha=0.7, label='lognorm cdf')
        ax6.plot(X4, 1 - stats.lognorm.cdf(X4, s4, loc=loc4, scale=scale4), '#006400', lw=1.0, alpha=0.7, label='lognorm tail')
        st.session_state.s4, st.session_state.loc4, st.session_state.scale4 = s4, loc4, scale4

    if 'weibull_min' in selected_distributions:
        c2, loc2, scale2 = stats.weibull_min.fit(m_axes)
        # Wenn loc negativ ist -> floc=0
        if loc2 < 0:
            c2, loc2, scale2 = stats.weibull_min.fit(m_axes, floc=0)
        # Wenn loc über dem kleinsten Messwert liegt -> Schranke knapp unter Minimum
        elif loc2 >= np.min(m_axes):
            c2, loc2, scale2 = stats.weibull_min.fit(m_axes, floc=np.min(m_axes) * 0.95)
        X2 = np.linspace(stats.weibull_min.ppf(0.001, c2, loc=loc2, scale=scale2), stats.weibull_min.ppf(0.999, c2, loc=loc2, scale=scale2), len(m_axes))
        ax4.plot(X2, stats.weibull_min.pdf(X2, c2, loc=loc2, scale=scale2), '#C05A3E', lw=1.0, alpha=0.7, label='weibull_min pdf')
        ax5.plot(X2, stats.weibull_min.cdf(X2, c2, loc=loc2, scale=scale2), '#C05A3E', lw=1.0, alpha=0.7, label='weibull_min cdf')
        ax6.plot(X2, 1 - stats.weibull_min.cdf(X2, c2, loc=loc2, scale=scale2), '#C05A3E', lw=1.0, alpha=0.7, label='weibull_min tail')
        st.session_state.c2, st.session_state.loc2, st.session_state.scale2 = c2, loc2, scale2
    
    counts, bins = np.histogram(m_axes, bins='auto', density=True)
    max_y_value = max(counts)

    ax4.legend(loc='best', frameon=False)
    ax4.set_ylim(0, max_y_value * 1.1)
    ax4.set_xlabel('Block axis a [m]', fontsize=12)
    ax4.set_ylabel('Probability density f(a)', fontsize=12)

    ax5.legend(loc='best', frameon=False)
    ax5.set_xscale('log')
    ax5.set_xlabel('Block axis a [m] (log)', fontsize=12)
    ax5.set_ylabel('Cumulative probability F(a)', fontsize=12)

    ax6.legend(loc='best', frameon=False)
    ax6.set_yscale('log')
    ax6.set_xlabel('Block axis a [m]', fontsize=12)
    ax6.set_ylabel('Exceedance probability 1-F(a) (log)', fontsize=12)

    plt.tight_layout()
    return fig
    
def calculate_distribution_percentiles(distribution, percentiles, *params):
    """Calculates percentiles for a given distribution and its parameters."""
    return [distribution.ppf(p / 100, *params) for p in percentiles]

def process_uploaded_data(file_content, unit_type, density_kg_m3=None):
    """Processes uploaded file content, converts units, and calculates m_achsen."""
    try:
        values_list = [float(val.strip().replace(',', '.')) for val in file_content.splitlines() if val.strip()]
        values = sorted([wert for wert in values_list if wert > 0.000])
        
        if unit_type == "Volume in m³":
            volumes_m3 = values
        elif unit_type == "Mass in t (density required)":
            if not density_kg_m3 or density_kg_m3 <= 0:
                st.error("Density must be a positive number for mass input.")
                return None, None, None
            volumes_m3 = [val * 1000 / density_kg_m3 for val in values]
        
        m_axes = [calculate_cubic_root(val) for val in volumes_m3]
        return m_axes, volumes_m3, len(values)
    except (ValueError, TypeError) as e:
        st.error(f"Error processing data: {e}. Please ensure the file contains only valid numbers and uses a dot '.' as a decimal separator.")
        return None, None, None

def clear_all_data():
    """Clears all data-related session state variables."""
    keys_to_clear = [
        'm_achsen', 'volumes_m3', 'uploaded_file_content', 'uploaded_filename',
        'block_count', 'file_source', 'success_message', 'last_error_message',
        'a1', 'b1', 'c1', 'loc1', 'scale1', 'c2', 'loc2', 'scale2',
        's4', 'loc4', 'scale4',
        'annual_results',
        'annual_results_df',
        'ci_results_df'
    ]
    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]
            
def clear_annual_results_table():
    if 'annual_results_df' in st.session_state:
        del st.session_state.annual_results_df
    if 'ci_results_df' in st.session_state:
        del st.session_state.ci_results_df

def handle_cal_method_change():
    # Löscht beide Tabellen bei Methodenwechsel
    if 'annual_results_df' in st.session_state:
        del st.session_state.annual_results_df
    if 'ci_results_df' in st.session_state:
        del st.session_state.ci_results_df
    
def clear_generated_blocks():
    """Clears the generated blocks and download button when input parameters change."""
    if 'generated_blocks_for_download' in st.session_state:
        st.session_state.generated_blocks_for_download = []
    if 'output_unit_for_download' in st.session_state:
        st.session_state.output_unit_for_download = None

# --- Streamlit App Layout ---
try:
    # Read an image and convert it to Base64
    with open(LOGO_PATH, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode()

    # Create HTML with a link and an embedded image
    st.markdown(
        f"""
        <a href="https://pi-geo.at/" target="_blank">
            <img src="data:image/png;base64,{encoded_string}" width="300" style="margin-bottom: 15px;">
        </a>
        """,
        unsafe_allow_html=True
    )
except FileNotFoundError:
    st.warning(f"Logo file not found: {LOGO_PATH}")

st.title("Chronos-BSD")
st.markdown("*An open-source tool for annuality calibration of rockfall block size distributions and synthetic blocklist generation for trajectory simulation*")
with st.expander("ℹ️ About This Project"):
    st.markdown("""
    Version 2.4, November 2026
    * This method was originally developed during the [doctoral thesis](https://repositum.tuwien.at/handle/20.500.12708/189867) of Mariella ILLEDITSCH at TU Wien (2023). 
    * Corresponding references: [Illeditsch & Preh (2020)](https://onlinelibrary.wiley.com/doi/abs/10.1002/geot.202000021), [Illeditsch & Preh (2024)](https://link.springer.com/article/10.1007/s11069-024-06432-4).
    ### 🧗‍♀️ Problem statement
    As demonstrated in the research above, designing rockfall protection measures based on a single *design block* often results in unreliable trajectories (i.e., kinetic energies, bounce heights, and runout distances). Furthermore, Block Size Distributions (BSDs) derived purely from debris fields are highly subjective. Linking the percentiles of such field-derived BSDs (e.g., the 95th-98th percentile according to ONR 24810) directly to the frequency of rockfall events is scientifically problematic and physically flawed.
    ### 💡 The Solution
    This application provides a more certain, accurate, verifiable, and objective workflow for holistic rockfall hazard assessment — even when based on a limited number of block size measurements (min. 65 blocks are recommended).
    * **Curve Fitting & Blocklists:** the app visualizes BSDs, fits advanced statistical distribution functions (like genexpon or weibull_min, also known as Rosin-Rammler), including goodness-of-fit-tests, and generates robust blocklists (intensity-frequency-relations) for rockfall simulations.
    * **Return Period Analysis (Annuality):** it bridges the gap between spatial geometry and time. A fitted distribution natively only provides the *relative* probability of block sizes. By defining a known worst-case anchor event (a specific block size and its estimated return period), the geometrical distribution is translated into temporal return periods. This allows for the calculation of yearly rockfall events (of any size) and of block sizes for specific annualities (e.g., 30, 100, 150 and 300-year events).
    ### ⚠️ Practical Application & Expert Judgment
    Fitted statistical distributions range mathematically from dust particles to infinite rock masses, which is not useful for numerical modeling. **Expert opinion is required** to define meaningful boundaries:
    * **Upper Cut-off (Worst-Case):** based on the annuality analysis, unrealistic extreme events with return periods far beyond the structure's lifespan can be neglected.
    * **Lower Cut-off:** simulation programs generally struggle to realistically calculate the trajectories of very small blocks. Therefore, a reasonable minimum block size should be defined by the user depending on the simulation tool.
    
    *This application is an open-source project by Mariella Illeditsch.*
    """)
    
    
# --- Sidebar for user input ---
with st.sidebar:
    st.header("Input")
    st.divider()
    # Initialise the uploader_key
    if 'uploader_key' not in st.session_state:
        st.session_state.uploader_key = 0

    # 1. Beispieldateien ganz oben (alle nativ in m³)
    st.subheader("Load Example File")
    for name, url in EXAMPLE_FILES.items():
        if st.button(f"Load sample file '{name}'"):
            st.session_state.uploader_key += 1
            clear_all_data()

            with st.spinner(f"Loading '{name}'..."):
                try:
                    response = requests.get(url)
                    response.raise_for_status()
                    example_file_content = response.content.decode("utf-8")
                    # Beispieldateien sind immer in m³
                    m_axes, volumes_m3, block_count = process_uploaded_data(example_file_content, "Volume in m³", None)
                    if m_axes is not None:
                        st.session_state.update({
                            'uploaded_file_content': example_file_content, 'uploaded_filename': f"sample_{name}.txt",
                            'm_achsen': m_axes, 'volumes_m3': volumes_m3, 'block_count': block_count,
                            'file_source': 'sample', 'einheit': "Volume in m³",
                            'success_message': f"The sample file '{name}' was loaded successfully."
                        })
                    else:
                        st.session_state['last_error_message'] = f"Error processing the sample file '{name}'."
                except requests.exceptions.RequestException as e:
                    st.session_state['last_error_message'] = f"Error loading file from URL: {e}"
            st.rerun()

    st.divider()

    # 2. Eigener Upload mit zugehöriger Einheitenauswahl
    st.subheader("Upload Your Own File")

    if 'einheit' not in st.session_state:
        st.session_state.einheit = "Volume in m³"

    selected_unit = st.selectbox("Select unit of your data:", ["Volume in m³", "Mass in t (density required)"])

    if st.session_state.einheit != selected_unit and st.session_state.get('file_source') == 'user':
        clear_all_data()
        st.session_state.einheit = selected_unit
        st.rerun()
    else:
        st.session_state.einheit = selected_unit

    density_input = None
    if selected_unit == "Mass in t (density required)":
        density_input = st.number_input("Enter density in kg/m³:", min_value=250, value=2650, step=50)

    # File-Uploader
    uploaded_user_file = st.file_uploader(
        f"Upload text file ({'m³' if selected_unit == 'Volume in m³' else 't'}):",
        type=["txt"],
        key=f"uploader_{st.session_state.uploader_key}"
    )
    st.info("Note: Please ensure that, in the uploaded text file, a full stop ('.') is used as the decimal separator for all numbers, rather than a comma (',').")

    if uploaded_user_file:
        if st.session_state.get('uploaded_filename') != uploaded_user_file.name:
            clear_all_data()
            st.session_state.uploaded_filename = uploaded_user_file.name
            st.session_state.file_source = 'user'

            with st.spinner("Processing uploaded file..."):
                file_content = uploaded_user_file.read().decode("utf-8")
                m_axes, volumes_m3, block_count = process_uploaded_data(file_content, selected_unit, density_input)

                if m_axes is not None:
                    st.session_state.m_achsen = m_axes
                    st.session_state.volumes_m3 = volumes_m3
                    st.session_state.block_count = block_count
                    st.session_state.uploaded_file_content = file_content
                    st.session_state.success_message = "Your file was processed successfully."
                else:
                    st.session_state.last_error_message = "File could not be processed. Please check format and content."
            st.rerun()

    elif st.session_state.get('file_source') == 'user':
        clear_all_data()
        st.info("File removed. Please upload a new file or select a sample file.")
        st.rerun()

    #st.subheader("Support this Project")
    #st.link_button("Buy me a coffee ☕", url='https://www.buymeacoffee.com//ztilleditsz')
    #st.markdown("Thank you for your support! ❤️")

# --- Main Content Area ---
if st.session_state.get('success_message'):
    st.success(st.session_state.get('success_message'))
    st.session_state.success_message = None

if st.session_state.get('last_error_message'):
    st.error(st.session_state.get('last_error_message'))
    st.session_state.last_error_message = None

if not st.session_state.get('m_achsen'):
    st.info("Please select a unit from the left-hand sidebar and upload a sample file or your own file to get started.")
else:
    # All subsequent calculations and displays
    m_achsen = st.session_state['m_achsen']

    # =========================================================================
    # STEP 1: EMPIRICAL DATA INPUT & EXPLORATORY BSD
    # =========================================================================
    st.header("Step 1: Empirical Data Input & Exploratory BSD")
    st.markdown(
        "Inspection of the uploaded empirical block population (sample overview, "
        "volumetric histogram, and empirical cumulative frequency) prior to theoretical model fitting."
    )

    # Display file information
    if st.session_state.get('uploaded_filename') and st.session_state.get('block_count') is not None:
        col_info1, col_info2 = st.columns(2)
        col_info1.write(f"**Filename:** `{st.session_state.uploaded_filename}`")
        col_info2.write(f"**Number of blocks:** `{st.session_state.block_count}`")
        
        # Display file content in a collapsible expander
        if st.session_state.get('uploaded_file_content'):
            with st.expander(f"Show Raw Data of {st.session_state.uploaded_filename}"):
                st.text_area("File content:", st.session_state.uploaded_file_content, height=150, disabled=True)

    st.subheader("Empirical Block Size Distribution (Histogram & Cumulative Frequency)")
    fig1 = calculate_and_visualize_percentiles(st.session_state.m_achsen)
    st.pyplot(fig1)

    # =========================================================================
    # STEP 2: THEORETICAL DISTRIBUTION FITTING & GOODNESS-OF-FIT
    # =========================================================================
    st.divider()
    st.header("Step 2: Theoretical Distribution Fitting & Goodness-of-Fit")
    st.markdown(
        "Parallel Maximum Likelihood Estimation (MLE) across candidate models, "
        "Kolmogorov-Smirnov (KS) testing, and geomechanical sorting metrics."
    )

    st.subheader("Fitted Probability Functions [PDF & CDF]")
    selected_dists = ['genexpon', 'weibull_min', 'lognorm'] 
    fig2 = fit_distributions_and_visualize(st.session_state.m_achsen, selected_dists)
    st.pyplot(fig2)

    st.subheader("Tabular Comparison of Percentiles")
    
    table_view = st.radio("Select table view:", ("Compact", "Full"), horizontal=True)
    percentiles_to_show = [0, 25, 50, 75, 95, 96, 97, 98, 100] if table_view == "Compact" else list(range(0, 95, 5)) + list(range(95, 101))
        
    required_params = ['a1', 'b1', 'c1', 'loc1', 'scale1', 'c2', 'loc2', 'scale2', 's4', 'loc4', 'scale4']
    if all(param in st.session_state for param in required_params):
        upload_perz = np.percentile(m_achsen, percentiles_to_show)
        L1s = np.array(calculate_distribution_percentiles(stats.genexpon, percentiles_to_show, st.session_state.a1, st.session_state.b1, st.session_state.c1, st.session_state.loc1, st.session_state.scale1))
        L2s = np.array(calculate_distribution_percentiles(stats.weibull_min, percentiles_to_show, st.session_state.c2, st.session_state.loc2, st.session_state.scale2))
        #L3s = np.array(calculate_distribution_percentiles(stats.expon, percentiles_to_show, st.session_state.loc3, st.session_state.scale3))
        L4s = np.array(calculate_distribution_percentiles(stats.lognorm, percentiles_to_show, st.session_state.s4, st.session_state.loc4, st.session_state.scale4))
        
        df1 = pd.DataFrame({
            "percentile": [str(p) for p in percentiles_to_show],
            "sample [m³]": upload_perz**3, "genexpon [m³]": L1s**3,
            "weibull_min [m³]": L2s**3,
            "lognorm [m³]": L4s**3
        })
        st.dataframe(df1.style.hide(axis="index"))
        
        # --- NEW: Expander for Fitted Parameters ---
        with st.expander("🛠️ Show Fitted Distribution Parameters"):
            df_params = pd.DataFrame({
                "Distribution": ["genexpon", "weibull_min", "lognorm"],
                "Parameters": [
                    f"a={st.session_state.a1:.6f}, b={st.session_state.b1:.6f}, c={st.session_state.c1:.6f}, scale={st.session_state.scale1:.6f}, loc={st.session_state.loc1:.6f}",
                    f"c={st.session_state.c2:.6f}, scale={st.session_state.scale2:.6f}, loc={st.session_state.loc2:.6f}",
                    f"s={st.session_state.s4:.6f}, scale={st.session_state.scale4:.6f}, loc={st.session_state.loc4:.6f}"
                ]
            })
            st.dataframe(df_params.style.hide(axis="index"), use_container_width=True)
            
        # --- Goodness-of-Fit (Kolmogorov-Smirnov Test and Information Criteria) ---
        st.subheader("📈 Goodness-of-Fit")

        # Aufklappbare Info zur Interpretation des KS-Tests
        with st.expander("ℹ️ How to interpret the KS and Information Criteria parameters", expanded=False):
            st.markdown("""
            * **$D$-Statistic ($D$):** Measures the maximum vertical distance between the empirical and theoretical CDFs. Lower values indicate a closer fit across the entire dataset.
            * **Asymptotic $p$-Value:** If $p > 0.05$, the null hypothesis (that the sample follows the distribution) **cannot be rejected** at the 95% confidence level.
              * *Note on Statistical Validity:* Because distribution parameters are estimated directly from the sample via MLE, these asymptotic p-values are conservatively biased (inflated) and should primarily be used as a comparative relative metric (Lilliefors, 1967).
            * **AIC & BIC (Akaike & Bayesian Information Criteria):** Evaluate the quality of each fit by balancing goodness-of-fit against model complexity (the number of fitted parameters, $k$).
              * **Lower (or more negative) values are superior.**
              * BIC imposes a stronger penalty on parameter redundancy than AIC, making it highly valuable for preventing "overfitting" in smaller samples (e.g., $n < 50$).
            """)
            
        # KS-Test für jedes angepasste Modell gegen die gemessenen Achsen (m_achsen)
        # scipy.stats.kstest(data, cdf_name, args=(params...))
        ks_res = {}

        # genexpon
        d_gen, p_gen = stats.kstest(m_achsen, stats.genexpon.cdf, args=(
            st.session_state.a1, st.session_state.b1, st.session_state.c1,
            st.session_state.loc1, st.session_state.scale1
        ))
        ks_res['genexpon'] = (d_gen, p_gen)

        # weibull_min
        d_wei, p_wei = stats.kstest(m_achsen, stats.weibull_min.cdf, args=(
            st.session_state.c2, st.session_state.loc2, st.session_state.scale2
        ))
        ks_res['weibull_min'] = (d_wei, p_wei)

        # expon
        #d_exp, p_exp = stats.kstest(m_achsen, stats.expon.cdf, args=(
        #    st.session_state.loc3, st.session_state.scale3
        #))
        #ks_res['expon'] = (d_exp, p_exp)

        # lognorm
        d_log, p_log = stats.kstest(m_achsen, stats.lognorm.cdf, args=(
            st.session_state.s4, st.session_state.loc4, st.session_state.scale4
        ))
        ks_res['lognorm'] = (d_log, p_log)

        # Calculate densities (PDF) first to safely handle numerical boundaries
        pdf_gen = stats.genexpon.pdf(m_achsen, st.session_state.a1, st.session_state.b1, st.session_state.c1, loc=st.session_state.loc1, scale=st.session_state.scale1)
        pdf_wei = stats.weibull_min.pdf(m_achsen, st.session_state.c2, loc=st.session_state.loc2, scale=st.session_state.scale2)
        pdf_log = stats.lognorm.pdf(m_achsen, st.session_state.s4, loc=st.session_state.loc4, scale=st.session_state.scale4)

        # Clip values slightly above 0 (e.g. 1e-12) to prevent taking log(0) which yields -inf
        pdf_gen = np.clip(pdf_gen, 1e-12, None)
        pdf_wei = np.clip(pdf_wei, 1e-12, None)
        pdf_log = np.clip(pdf_log, 1e-12, None)

        # Sum of log-densities (Log-Likelihood) without numerical failures
        ll_gen = np.sum(np.log(pdf_gen))
        ll_wei = np.sum(np.log(pdf_wei))
        ll_log = np.sum(np.log(pdf_log))

        # Number of parameters: genexpon has 3 if loc1=0 else 4. weibull_min & lognorm have 2 if loc=0 else 3.
        k_gen = 4 if st.session_state.loc1 == 0 else 5
        k_wei = 2 if st.session_state.loc2 == 0 else 3
        k_log = 2 if st.session_state.loc4 == 0 else 3

        n_samples = len(m_achsen)

        aic_gen, bic_gen = 2 * k_gen - 2 * ll_gen, k_gen * np.log(n_samples) - 2 * ll_gen
        aic_wei, bic_wei = 2 * k_wei - 2 * ll_wei, k_wei * np.log(n_samples) - 2 * ll_wei
        aic_log, bic_log = 2 * k_log - 2 * ll_log, k_log * np.log(n_samples) - 2 * ll_log
        st.session_state.aic_gen = aic_gen
        st.session_state.aic_wei = aic_wei
        st.session_state.aic_log = aic_log

        # Zusammenfassung in DataFrame
        df_ks = pd.DataFrame({
            "Metric": [
                "KS Statistic (D) ↓",
                "Asymptotic p-value (α = 0.05) ↑",
                "Hypothesis (fit rejected at 95%?)",
                "AIC (Akaike Info Criterion) ↓",
                "BIC (Bayesian Info Criterion) ↓"
            ],
            "genexpon": [f"{ks_res['genexpon'][0]:.4f}", f"{ks_res['genexpon'][1]:.4f}", "Rejected" if ks_res['genexpon'][1] < 0.05 else "Not rejected", f"{aic_gen:.1f}", f"{bic_gen:.1f}"],
            "weibull_min": [f"{ks_res['weibull_min'][0]:.4f}", f"{ks_res['weibull_min'][1]:.4f}", "Rejected" if ks_res['weibull_min'][1] < 0.05 else "Not rejected", f"{aic_wei:.1f}", f"{bic_wei:.1f}"],
            "lognorm": [f"{ks_res['lognorm'][0]:.4f}", f"{ks_res['lognorm'][1]:.4f}", "Rejected" if ks_res['lognorm'][1] < 0.05 else "Not rejected", f"{aic_log:.1f}", f"{bic_log:.1f}"]
        })

        # Styling-Funktion für rote und grüne Schrift
        def color_hypothesis(val):
            if val == "Rejected":
                return "color: #D32F2F; font-weight: bold;"  # Kräftiges Rot, fett
            elif val == "Not rejected":
                return "color: #388E3C; font-weight: bold;"  # Angenehmes Grün, fett
            return ""

        # Style auf das DataFrame anwenden und rendern
        styled_df_ks = df_ks.style.map(color_hypothesis).hide(axis="index")
        st.dataframe(styled_df_ks)

        # Dynamic Recommendation based on both AIC and BIC separately
        aic_dict = {
            "Generalized exponential (genexpon)": aic_gen,
            "Weibull minimum (weibull_min)": aic_wei,
            "Lognormal (lognorm)": aic_log
        }
        bic_dict = {
            "Generalized exponential (genexpon)": bic_gen,
            "Weibull minimum (weibull_min)": bic_wei,
            "Lognormal (lognorm)": bic_log
        }

        best_aic_model = min(aic_dict, key=aic_dict.get)
        best_bic_model = min(bic_dict, key=bic_dict.get)

        if best_aic_model == best_bic_model:
            st.info(f"🏆 **Best fit model:** {best_aic_model} (lowest AIC and BIC)")
        else:
            st.info(f"🏆 **Model Selection Recommendation:**\n"
                    f"*   **By AIC (emphasizes fit quality):** {best_aic_model}\n"
                    f"*   **By BIC (penalizes parameter complexity):** {best_bic_model}")


        # --- Sorting parameters ---        
        st.subheader("📈 Sorting & Dispersion Parameters")

        # Aufklappbare Infobox mit präzisen Quellen (Wannenmacher & Folk-Ward)
        with st.expander("ℹ️ View parameter definitions, mathematical derivation & references", expanded=False):
            st.markdown(r"""
            **1. Rock mass heterogeneity ($C_u$ & $C_c$):**
            These parameters adapt the classical soil mechanics grading coefficients to the block size distribution (BSD) to characterize rock mass heterogeneity:
            * **$C_u$ (Coefficient of uniformity, $d_{60}/d_{10}$):** measures the slope of the block distribution (a lower value indicates a more uniform (homogeneous) block size).
            * **$C_c$ (Coefficient of curvature, $d_{30}^2 / [d_{10} \cdot d_{60}]$):** evaluates the smoothness of the block distribution.

            > ⚠️ **Note on number- vs. volume-based percentiles:**
            > grading coefficients ($C_u$ and $C_c$) are derived from mass- or volume-weighted distributions ($Q_3$). In this tool, all parameters—including $C_u$ and $C_c$—are strictly calculated using **number-based percentiles ($Q_0$)**.

            **2. Linear axis sorting ratio ($d_{84} / d_{16}$):**
            * Adapted linear classification thresholds from Folk and Ward, 1957:
              * $d_{84} / d_{16} < 2.0$ (corresponds to $\sigma_\phi < 0.50$): **well sorted** → narrow block size range.
              * $2.0 \le d_{84} / d_{16} \le 4.0$ (corresponds to $0.50 \le \sigma_\phi \le 1.00$): **moderately sorted** → standard range for mixed natural talus deposits.
              * $d_{84} / d_{16} > 4.0$ (corresponds to $\sigma_\phi > 1.00$): **poorly sorted / unsorted** → wide, highly variable block size distribution.

            **3. Volumetric spread ($V_{90} / V_{10}$):**
            * A purely descriptive, scale-independent ratio indicating the volume span between the fine tail ($V_{10}$) and large blocks ($V_{90}$).
            * Comparing these numerical ratios between the sample and the fitted distributions highlights how tail extrapolation mathematically affects extreme block volumes.

            ---

            **📚 Scientific References:**
            * **Folk, R. L., & Ward, W. C. (1957).** *Brazos River bar: a study in the significance of grain size parameters.* Journal of Sedimentary Research, 27(1), 3–26.
            * **Wannenmacher, H. (2023).** *The Influence of Rock and Rock Mass Properties towards Prediction of TBM Penetration Rates.* Doctoral Dissertation, RWTH Aachen University (Introduction of $C_u$ and $C_c$ for rock mass heterogeneity, p. 37-38).
            """)

        # Hilfsberechnung für Perzentile (10, 16, 30, 60, 84, 90)
        p_sel = [10, 16, 30, 60, 84, 90]
        up_sel = np.percentile(m_achsen, p_sel)
        L1s_sel = np.array(calculate_distribution_percentiles(stats.genexpon, p_sel, st.session_state.a1, st.session_state.b1, st.session_state.c1, st.session_state.loc1, st.session_state.scale1))
        L2s_sel = np.array(calculate_distribution_percentiles(stats.weibull_min, p_sel, st.session_state.c2, st.session_state.loc2, st.session_state.scale2))
        #L3s_sel = np.array(calculate_distribution_percentiles(stats.expon, p_sel, st.session_state.loc3, st.session_state.scale3))
        L4s_sel = np.array(calculate_distribution_percentiles(stats.lognorm, p_sel, st.session_state.s4, st.session_state.loc4, st.session_state.scale4))

        # Berechnung der Kennwerte nach Wannenmacher (2023) und Folk & Ward (1957)
        def calc_all_ratios(p_arr):
            d10, d16, d30, d60, d84, d90 = p_arr
            v10, v90 = (p_arr**3)[[0, 5]]

            # Heterogenitätskoeffizienten nach Wannenmacher (2023)
            cu_bv = d60 / d10 if d10 > 0 else np.nan
            cc_bv = (d30**2) / (d10 * d60) if (d10 > 0 and d60 > 0) else np.nan

            # Kantenlängen-Sortierung nach Folk & Ward (1957)
            rd84_16 = d84 / d16 if d16 > 0 else np.nan

            # Volumenspanne (V = d³)
            rv90_10 = v90 / v10 if v10 > 0 else np.nan

            return (
                f"{cu_bv:.2f}" if not np.isnan(cu_bv) else "Error",
                f"{cc_bv:.2f}" if not np.isnan(cc_bv) else "Error",
                f"{rd84_16:.2f}" if not np.isnan(rd84_16) else "Error",
                f"{rv90_10:.2f}" if not np.isnan(rv90_10) else "Error"
            )

        r_sample = calc_all_ratios(up_sel)
        r_genexpon = calc_all_ratios(L1s_sel)
        r_weibull = calc_all_ratios(L2s_sel)
        #r_expon = calc_all_ratios(L3s_sel)
        r_lognorm = calc_all_ratios(L4s_sel)

        df_ratios = pd.DataFrame({
            "Parameter / ratio": [
                "Cu (Coefficient of uniformity: d60 / d10)",
                "Cc (Coefficient of curvature: d30² / [d10·d60])",
                "d84 / d16 (Axis sorting ratio)",
                "V90 / V10 (Volumetric uniformity ratio)"
            ],
            "sample": [r_sample[0], r_sample[1], r_sample[2], r_sample[3]],
            "genexpon": [r_genexpon[0], r_genexpon[1], r_genexpon[2], r_genexpon[3]],
            "weibull_min": [r_weibull[0], r_weibull[1], r_weibull[2], r_weibull[3]],
            #"expon": [r_expon[0], r_expon[1], r_expon[2], r_expon[3]],
            "lognorm": [r_lognorm[0], r_lognorm[1], r_lognorm[2], r_lognorm[3]]
        })
        st.dataframe(df_ratios.style.hide(axis="index"))
            
    else:
        st.info("Fitting parameters not yet available. Results will be shown after data processing.")
        
    # =========================================================================
    # STEP 3: TEMPORAL RETURN PERIOD ANALYSIS & UNCERTAINTY
    # =========================================================================
    st.divider()
    st.header("Step 3: Temporal Return Period Analysis & Uncertainty Calibration")
    st.markdown(
        "Grounding the geometric block population into a marked Poisson point process via an empirical anchor event "
        "(Option 1) or an annualized baseline frequency $\\lambda_0$ (Option 2). For anchor-calibrated models (Option 1), "
        "closed-form Poisson-Gamma (Garwood) confidence intervals are evaluated to quantify the statistical uncertainty of $T_{ref}$."
    )
    # 1. Set up a secure backup
    if 'saved_cal_method' not in st.session_state:
        st.session_state.saved_cal_method = "Option 1"
        
    # 2. Determining the correct index from the backup
    default_index = 0 if st.session_state.saved_cal_method.startswith("Option 1") else 1

    # 3. The radio button now uses this saved index and the new callback
    calibration_method = st.radio(
        "Choose Calibration Method:",
        ("Option 1: Anchor Event (estimated block volume & return period)", "Option 2: Event frequency (estimated total rockfalls per year λ₀)"),
        index=default_index,
        on_change=handle_cal_method_change,
        key="calibration_method_selector"
    )

    if calibration_method.startswith("Option 1"):
        st.info("Enter the size and return period of an estimated event (e.g., the largest observed block in a given timeframe). The app will calculate the total event frequency (λ₀) and the block sizes for several return periods.")
        col_anchor1, col_anchor2 = st.columns(2)
        anchor_block_volume = col_anchor1.number_input(
            "Block volume of the anchor event [m³]",
            min_value=0.001, value=0.5, step=0.1, format="%.3f",
            on_change=clear_annual_results_table
        )
        anchor_return_period = col_anchor2.number_input(
            "Return period of the anchor event [years]",
            min_value=0.1, value=30.0, step=1.0, format="%.1f",
            on_change=clear_annual_results_table
        )
        anchor_block_axis = anchor_block_volume ** (1/3)

        # --- Poisson-Gamma (Garwood) Uncertainty of the Anchor Event ---
        with st.expander("📈 Poisson-Gamma (Garwood) uncertainty of the anchor event"):
            # Create two columns: left for inputs/info, right for the clean table
            col_exp_left, col_exp_right = st.columns([2, 3])

            with col_exp_left:
                st.markdown("**Anchor observations**")
                k_observed = st.number_input(
                    "Number of observed events (k):",
                    min_value=1, value=1, step=1,
                    help="How many blocks of at least this size (or larger) were observed in the timeframe?",
                    on_change=clear_annual_results_table
                )
                st.markdown(
                    f"This analysis keeps the mean anchor at **{anchor_return_period:.1f} years**, "
                    f"but assumes it is statistically backed by **{k_observed}** observed event(s). "
                    f"This corresponds to an effective normalized observation period of **{k_observed * anchor_return_period:.1f} years**."
                )
                st.caption("The baseline rate bounds are $\lambda_{low} = 1/T_{high}$ and $\lambda_{high} = 1/T_{low}$.")

            with col_exp_right:
                st.markdown(f"**Confidence intervals for $T_{{ref}}$**")

                t_ref = anchor_return_period
                confidence_levels = [0.75, 0.80, 0.85, 0.90, 0.95]
                interval_data = []

                for conf in confidence_levels:
                    alpha = 1.0 - conf
                    # Garwood lower bound
                    t_low = (2 * k_observed * t_ref) / stats.chi2.ppf(1 - alpha/2, 2 * (k_observed + 1))

                    # Garwood upper bound
                    if k_observed == 0:
                        t_high = float('inf')
                    else:
                        t_high = (2 * k_observed * t_ref) / stats.chi2.ppf(alpha/2, 2 * k_observed)

                    interval_data.append({
                        "Confidence level": f"{conf*100:.0f}%",
                        "T_low [years]": f"{t_low:.1f}",
                        "T_high [years]": f"{t_high:.1f}"
                    })

                df_intervals = pd.DataFrame(interval_data)

                # Displaying a neat, narrow table on the right side
                st.dataframe(
                    df_intervals.style.hide(axis="index"),
                    use_container_width=True
                )

    else:
        st.info("Estimate how many blocks (of size >= Vmin in the sample!) fall per year on average. The app will calculate the block sizes for several return periods.")
        user_lambda_0 = st.number_input(
            "Estimated Total Rockfalls per Year (λ₀) [events/year]:", 
            min_value=0.001, value=1.0, step=0.1, format="%.3f",
            on_change=clear_annual_results_table
        )

    if st.button("Calculate Annualities"):
        results_data = []
        ci_data = []
        target_periods = [1, 5, 10, 25, 30, 50, 75, 100, 125, 150, 300, 500, 1000]

        distributions_dict = {
            'genexpon': (stats.genexpon, ['a1', 'b1', 'c1', 'loc1', 'scale1']),
            'weibull_min': (stats.weibull_min, ['c2', 'loc2', 'scale2']),
            'lognorm': (stats.lognorm, ['s4', 'loc4', 'scale4'])
        }

        # Calculate Poisson confidence limits for Option 1
        alpha_sig = 0.05
        # Gesamtbeobachtungszeit dt_obs = k * T_ref
        dt_obs = k_observed * anchor_return_period
        rate_low = stats.chi2.ppf(alpha_sig / 2, 2 * k_observed) / (2 * dt_obs)
        rate_high = stats.chi2.ppf(1 - alpha_sig / 2, 2 * (k_observed + 1)) / (2 * dt_obs)
        T_ref_low = 1.0 / rate_high
        T_ref_high = 1.0 / rate_low

        for dist_name, (dist_func, param_keys) in distributions_dict.items():
            if all(k in st.session_state for k in param_keys):
                params = tuple(st.session_state[k] for k in param_keys)

                try:
                    # Distinguishing where lambda_0 comes from
                    if calibration_method.startswith("Option 1"):
                        lambda_anchor = 1 / anchor_return_period
                        exceedance_prob_anchor = 1 - dist_func.cdf(anchor_block_axis, *params)

                        if exceedance_prob_anchor <= 1e-9:
                            row = {"Distribution": dist_name, "λ₀ [events/year]": "Error", "1-year [m³]": "Error", "5-year [m³]": "Error", "10-year [m³]": "Error", "25-year [m³]": "Error", "30-year [m³]": "Error", "50-year [m³]": "Error", "75-year [m³]": "Error", "100-year [m³]": "Error", "125-year [m³]": "Error", "150-year [m³]": "Error", "300-year [m³]": "Error", "500-year [m³]": "Error", "1000-year [m³]": "Error"}
                            results_data.append(row)
                            continue

                        lambda_0 = lambda_anchor / exceedance_prob_anchor

                        # --- Calculate V150 Confidence Limits ---
                        lambda_0_low = (1 / T_ref_high) / exceedance_prob_anchor
                        lambda_0_high = (1 / T_ref_low) / exceedance_prob_anchor

                        # V150 Point Estimate
                        if lambda_0 * 150 < 1.0:
                            v150_point_val = "n/a"
                        else:
                            q_point = 1.0 - (1.0 / 150) / lambda_0
                            v150_point_val = f"{(dist_func.ppf(q_point, *params)**3):.2f} m³"

                        # V150 Lower Bound
                        if lambda_0_low * 150 < 1.0:
                            # Das optimistische Ende fällt unter das Erfassungslimit der Kurve (V_min)
                            v150_low_val = "not defined (< V_min)"
                        else:
                            q_low = 1.0 - (1.0 / 150) / lambda_0_low
                            v150_low_val = f"{(dist_func.ppf(q_low, *params)**3):.2f} m³"

                        # V150 Upper Bound
                        if lambda_0_high * 150 < 1.0:
                            v150_high_val = "n/a"
                        else:
                            q_high = 1.0 - (1.0 / 150) / lambda_0_high
                            v150_high_val = f"{(dist_func.ppf(q_high, *params)**3):.2f} m³"

                        # Formatierung des Konfidenzintervalls
                        if v150_low_val == "not defined (< V_min)":
                            ci_interval_str = f"[< V_min – {v150_high_val}]"
                        else:
                            ci_interval_str = f"[{v150_low_val} – {v150_high_val}]"

                        ci_data.append({
                            "Distribution": dist_name,
                            "V₁₅₀ Point Estimate": v150_point_val,
                            "95% Confidence Interval [V₁₅₀,low - V₁₅₀,high]": ci_interval_str
                        })
                    else:
                        lambda_0 = user_lambda_0

                    row = {"Distribution": dist_name, "λ₀ [events/year]": f"{lambda_0:.3f}"}

                    for T_target in target_periods:
                        if lambda_0 * T_target < 1.0:
                            row[f"{T_target}-year [m³]"] = "n/a"
                        else:
                            target_exceedance_prob = (1 / T_target) / lambda_0
                            target_cdf = 1 - target_exceedance_prob
                            calc_val = dist_func.ppf(target_cdf, *params)
                            row[f"{T_target}-year [m³]"] = f"{(calc_val**3):.4f}"

                    results_data.append(row)
                except Exception as e:
                    row = {"Distribution": dist_name, "λ₀ [events/year]": "Error", "30-year [m³]": "Error", "100-year [m³]": "Error", "300-year [m³]": "Error"}
                    results_data.append(row)
                    
        # =========================================================================
        # SAVE VARIABLES PERSISTENTLY FOR THE PLOT
        # =========================================================================
        st.session_state.calibrated_lambda_0 = lambda_0
        if calibration_method.startswith("Option 1"):
            st.session_state.calibrated_lambda_low = rate_low / exceedance_prob_anchor
            st.session_state.calibrated_lambda_high = rate_high / exceedance_prob_anchor
            st.session_state.calibrated_v_anchor = anchor_block_volume
            st.session_state.calibrated_t_anchor = anchor_return_period
            st.session_state.calibrated_rate_low = rate_low
            st.session_state.calibrated_rate_high = rate_high
            st.session_state.calibrated_rate_low = rate_low
            st.session_state.calibrated_rate_high = rate_high
        else:
            st.session_state.calibrated_lambda_low = None
            st.session_state.calibrated_lambda_high = None
            st.session_state.calibrated_v_anchor = None
            st.session_state.calibrated_t_anchor = None

        if results_data:
            st.session_state.annual_results_df = pd.DataFrame(results_data)
        if ci_data:
            st.session_state.ci_results_df = pd.DataFrame(ci_data)
        else:
            if 'ci_results_df' in st.session_state:
                del st.session_state.ci_results_df

    if 'annual_results_df' in st.session_state:
        st.markdown("##### Annual Total Rockfall Frequencies (λ₀) & Calibrated Return Periods:")
        st.dataframe(st.session_state.annual_results_df.style.hide(axis="index"))

        # Notiz, falls n/a Werte vorkommen
        if "n/a" in st.session_state.annual_results_df.values:
            st.info("ℹ️ **Note on 'n/a' values:** return periods $T < 1/\\lambda_0$ are mathematically invalid because they are shorter than the mean recurrence interval of any rockfall event at this site (i.e., multiple events occur per year). For these periods, no unique extreme design block size can be defined.")

    if calibration_method.startswith("Option 1") and 'ci_results_df' in st.session_state:
        col_ci_table, col_ci_plot = st.columns([0.48, 0.52], gap="medium")
        
        with col_ci_table:
            st.markdown("##### 🎯 95% Confidence Intervals for the 150-Year Design Block ($V_{150}$):")
            st.dataframe(st.session_state.ci_results_df.style.hide(axis="index"), use_container_width=True)
            st.caption(
                "ℹ️ The confidence intervals propagate the statistical Poisson uncertainty "
                "of the historical anchor event ($T_{ref}$ based on $k$) into the 150-year design block."
            )

        with col_ci_plot:
            st.markdown("##### 📈 Calibrated Frequency-Magnitude Curve")
            try:
                # Determine best fit model from Step 2 using AIC
                dist_options = ["genexpon", "lognorm", "weibull_min"]
                best_dist_name = "genexpon"  # Default fallback
                
                aic_vals = {
                    "genexpon": st.session_state.get('aic_gen', float('inf')),
                    "lognorm": st.session_state.get('aic_log', float('inf')),
                    "weibull_min": st.session_state.get('aic_wei', float('inf'))
                }
                # Find key with minimum AIC
                best_dist_name = min(aic_vals, key=aic_vals.get)
                if aic_vals[best_dist_name] == float('inf'):
                    best_dist_name = "genexpon"
                
                default_idx = dist_options.index(best_dist_name) if best_dist_name in dist_options else 0
                
                # Selectbox with dynamic default
                selected_plot_dist = st.selectbox(
                    "Select Distribution to Plot:", 
                    options=dist_options,
                    index=default_idx,
                    key="fm_plot_dist_selector"
                )
                
                # Parameter mapping
                params_dict = {
                    "genexpon": (stats.genexpon, ['a1', 'b1', 'c1', 'loc1', 'scale1']),
                    "weibull_min": (stats.weibull_min, ['c2', 'loc2', 'scale2']),
                    "lognorm": (stats.lognorm, ['s4', 'loc4', 'scale4'])
                }
                
                dist_func, param_keys = params_dict[selected_plot_dist]
                
                if not all(pk in st.session_state for pk in param_keys):
                    st.warning("⚠️ Fit parameters not found. Please run Step 2 first.")
                else:
                    params = tuple(st.session_state[pk] for pk in param_keys)
                    
                    # Set up the Volume axis (x-axis)
                    v_min_emp = float(df1["sample [m³]"].dropna().min()) if 'df1' in locals() else 0.00528
                    v_max_calc = max(8.0, float(st.session_state.get('v_150_point_estimate', 5.0))) * 1.4
                    v_axis = np.geomspace(v_min_emp, v_max_calc, 200)
                    
                    # Convert Volume to equivalent axis length 'a'
                    a_axis = v_axis ** (1.0 / 3.0)
                    
                    # Calculate CCDF
                    ccdf = dist_func.sf(a_axis, *params)
                    
                    # Mathematically correct dynamic rates calculation for the selected distribution
                    st_lambda_0 = None
                    st_lambda_low = None
                    st_lambda_high = None
                    
                    if calibration_method.startswith("Option 1"):
                        v_anc = st.session_state.get('calibrated_v_anchor')
                        t_anc = st.session_state.get('calibrated_t_anchor')
                        r_low = st.session_state.get('calibrated_rate_low')
                        r_high = st.session_state.get('calibrated_rate_high')
                        if v_anc is not None and t_anc is not None:
                            anchor_block_axis = v_anc ** (1.0 / 3.0)
                            exceed_prob = 1.0 - dist_func.cdf(anchor_block_axis, *params)
                            st_lambda_0 = (1.0 / t_anc) / exceed_prob
                            if r_low is not None and r_high is not None:
                                st_lambda_low = r_low / exceed_prob
                                st_lambda_high = r_high / exceed_prob
                    else:
                        st_lambda_0 = user_lambda_0
                    
                    # Generate compact matplotlib figure (perfect for 2-column layout)
                    fig_fm, ax_fm = plt.subplots(figsize=(5.5, 3.8), dpi=300)
                    fig_fm.patch.set_facecolor('white')
                    ax_fm.set_facecolor('white')
                    
                    # Plot model curve
                    ax_fm.plot(
                        v_axis, 
                        st_lambda_0 * ccdf, 
                        color="#1f77b4", 
                        lw=2.0, 
                        label=f"Model ({selected_plot_dist})"
                    )
                    
                    # Plot confidence band if Option 1 bounds are present
                    if st_lambda_low is not None and st_lambda_high is not None:
                        ax_fm.fill_between(
                            v_axis, 
                            st_lambda_low * ccdf, 
                            st_lambda_high * ccdf, 
                            color="#1f77b4", 
                            alpha=0.15, 
                            label="95% Confidence Band"
                        )
                        
                        # Plot anchor point
                        v_anc = st.session_state.get('calibrated_v_anchor')
                        t_anc = st.session_state.get('calibrated_t_anchor')
                        if v_anc is not None and t_anc is not None:
                            ax_fm.scatter(
                                [v_anc], 
                                [1.0 / t_anc], 
                                color="#d62728", 
                                s=50, 
                                zorder=5, 
                                edgecolors='black', 
                                label=f"Anchor ({v_anc} m³, {int(t_anc)} a)"
                            )
                    
                    # Format Plot (Log-Log Scale)
                    ax_fm.set_xscale("log")
                    ax_fm.set_yscale("log")
                    ax_fm.set_xlabel("Volume $V$ [$\mathrm{m}^3$]", fontsize=9)
                    ax_fm.set_ylabel("Rate $\lambda(V)$ [$\mathrm{a}^{-1}$]", fontsize=9)
                    ax_fm.grid(True, which="both", ls="--", alpha=0.4, color="#cccccc")
                    ax_fm.tick_params(axis='both', which='major', labelsize=8)
                    
                    # Secondary y-axis for Return Period T
                    ax_fm_t = ax_fm.twinx()
                    ax_fm_t.set_yscale("log")
                    ax_fm_t.set_ylim(ax_fm.get_ylim())
                    
                    ticks_lambda = ax_fm.get_yticks()
                    ticks_t = []
                    for l in ticks_lambda:
                        if l > 0:
                            t_val = 1.0 / l
                            if t_val < 0.001:
                                exponent = int(np.floor(np.log10(t_val)))
                                ticks_t.append(f"10^{exponent}")
                            elif t_val < 0.1:
                                ticks_t.append(f"{t_val:.3f}".rstrip("0"))
                            elif t_val < 1.0:
                                ticks_t.append(f"{t_val:.1f}")
                            elif t_val <= 1000:
                                ticks_t.append(f"{int(np.round(t_val))}")
                            else:
                                exponent = int(np.round(np.log10(t_val)))
                                ticks_t.append(f"10^{exponent}")
                        else:
                            ticks_t.append("∞")
                    ax_fm_t.set_yticks(ticks_lambda)
                    ax_fm_t.set_yticklabels(ticks_t, color="#555555", fontsize=7)
                    ax_fm_t.set_ylabel("Return Period $T$ [years]", fontsize=8, color="#555555")
                    ax_fm_t.tick_params(axis='y', which='major', labelsize=7)
                    
                    ax_fm.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#e5e5e5", fontsize=7)
                    plt.tight_layout()
                    
                    st.pyplot(fig_fm)
                    plt.close(fig_fm)
                    
            except Exception as e:
                st.error(f"Plot could not be generated: {str(e)}")

    # =========================================================================
    # STEP 4: STOCHASTIC MONTE CARLO SAMPLING & BLOCKLIST EXPORT
    # =========================================================================
    st.divider()
    st.header("Step 4: Stochastic Monte Carlo Sampling & Blocklist Export")
    st.markdown(
        "Extract synthetic, truncated block populations from the validated best-fit distribution "
        "formatted for direct ingestion into 3D rockfall trajectory simulators (RAMMS, Rockyfor3D, and THROW)."
    )
    
    # Determine which distributions have fitted parameters and can be selected
    available_dists_for_download = []
    
    # Check if parameters for genexpon are available
    if 'a1' in st.session_state and 'b1' in st.session_state and 'c1' in st.session_state and 'loc1' in st.session_state and 'scale1' in st.session_state:
        available_dists_for_download.append('genexpon')
    # Check if parameters for weibull_min are available
    if 'c2' in st.session_state and 'loc2' in st.session_state and 'scale2' in st.session_state:
        available_dists_for_download.append('weibull_min')
    # Check if parameters for expon are available
    #if 'loc3' in st.session_state and 'scale3' in st.session_state:
    #    available_dists_for_download.append('expon')
    # Check if parameters for lognorm are available
    if 's4' in st.session_state and 'loc4' in st.session_state and 'scale4' in st.session_state:
        available_dists_for_download.append('lognorm')
    
    selected_download_distribution = None
    if not available_dists_for_download:
        st.info("Please load data and select one distribution in the 'Fitting Probability Functions' section to enable generating a filtered distribution.")
        generation_possible_overall = False # Flag to disable generation controls
    else:
        selected_download_distribution = st.selectbox(
            "Select Distribution for Generation:",
            options=available_dists_for_download,
            key="selected_download_dist",
            on_change=clear_generated_blocks
        )
        generation_possible_overall = True


    # Controls are only displayed if at least one distribution is available for generation
    if generation_possible_overall:
        st.info(f"Generating blocks from the fitted **{selected_download_distribution}** distribution.")

        # 2. Min/Max Block Axis Input (for block axis [m])
        st.markdown("Set the minimum and maximum **block volume** values for the generated distribution (values outside this range will be excluded).")
        
        st.info("""
* **Lower Cut-off:** Define a reasonable minimum block size based on the limitations of your target simulation tool.
* **Upper Cut-off:** Use the return period calibration above to neglect extreme, highly improbable events, depending on your specific protection goals.
        """)
        
        col1, col2 = st.columns(2)
        # Inputs are now in volume (m³)
        min_block_volume = col1.number_input(
            "Minimum Block Volume [m³]:", 
            min_value=0.000001, 
            value=0.025, 
            step=0.005, 
            format="%.6f", 
            on_change=clear_generated_blocks
        )
        max_block_volume = col2.number_input(
            "Maximum Block Volume [m³]:", 
            min_value=min_block_volume + 0.000001, 
            value=2.00, 
            step=0.05, 
            format="%.6f", 
            on_change=clear_generated_blocks
        )

        # In the background, convert back to edge length (m) for the filter logic
        min_block_axis = min_block_volume ** (1/3)
        max_block_axis = max_block_volume ** (1/3)

        if min_block_volume >= max_block_volume:
            st.error("Minimum block volume must be less than maximum block volume.")
            generation_possible_overall = False # Generation deaktivieren, wenn die Spanne ungültig ist

        # Number of samples to generate
        num_samples = st.slider(
            "Number of blocks to generate:", 
            min_value=500, 
            max_value=10000, 
            value=1000, 
            step=500, 
            key="num_samples_slider_download",
            help="Generate a larger number of samples to ensure sufficient blocks after filtering.",
            on_change=clear_generated_blocks
        )

        # 3. Output Type Selection
        st.markdown("Select the output unit for the generated block list (for THROW, the block mass [t] is required):")
        selected_output_unit = st.radio(
            "Output Unit:",
            ('Block Volume [m³]', 'Block Mass [t]'),
            key="output_unit_selector",
            on_change=clear_generated_blocks
        )

        download_density_kg_m3 = None
        if selected_output_unit == 'Block Mass [t]':
            download_density_kg_m3 = st.number_input(
                "Density for mass calculation [kg/m³]:", 
                min_value=250, 
                value=2650, 
                step=50, 
                key="download_density_input",
                on_change=clear_generated_blocks
            )
            if download_density_kg_m3 <= 0:
                st.error("Density must be greater than 0 for mass calculation.")
                generation_possible_overall = False # Disable generation if density is invalid

        # Generation Button
        if generation_possible_overall:
            if st.button("Generate Filtered Blocklist", key="generate_filtered_button"):
                with st.spinner("Generating and filtering distribution..."):
                    generated_raw_axes = []
                    params_for_rvs = ()
                    
                    # Get parameters based on selected distribution
                    if selected_download_distribution == 'genexpon':
                        params_for_rvs = (st.session_state.a1, st.session_state.b1, st.session_state.c1, 
                                          st.session_state.loc1, st.session_state.scale1)
                        dist_function = stats.genexpon
                    elif selected_download_distribution == 'weibull_min':
                        params_for_rvs = (st.session_state.c2, st.session_state.loc2, st.session_state.scale2)
                        dist_function = stats.weibull_min
                    #elif selected_download_distribution == 'expon':
                    #    params_for_rvs = (st.session_state.loc3, st.session_state.scale3)
                    #    dist_function = stats.expon
                    elif selected_download_distribution == 'lognorm':
                        params_for_rvs = (st.session_state.s4, st.session_state.loc4, st.session_state.scale4)
                        dist_function = stats.lognorm
                    
                    # Fester Seed für garantierte Reproduzierbarkeit
                    np.random.seed(42)

                    # Echte Inverse-Transform-Sampling-Methode über das begrenzte Intervall
                    u_min = dist_function.cdf(min_block_axis, *params_for_rvs)
                    u_max = dist_function.cdf(max_block_axis, *params_for_rvs)

                    # Ziehung gleichverteilter Wahrscheinlichkeiten im Intervall [u_min, u_max]
                    u = np.random.uniform(u_min, u_max, size=num_samples)

                    # Inverse CDF (Percent Point Function, PPF) liefert exakt num_samples
                    final_generated_blocks_m_axis = sorted(dist_function.ppf(u, *params_for_rvs))
                    
                    if final_generated_blocks_m_axis:
                        # Convert to desired output unit
                        final_output_blocks_converted = []
                        #if selected_output_unit == 'Block Axis (m)':
                        #    final_output_blocks_converted = final_generated_blocks_m_axis
                        #    st.session_state.output_unit_for_download = 'm'
                        if selected_output_unit == 'Block Volume [m³]':
                            final_output_blocks_converted = [x**3 for x in final_generated_blocks_m_axis]
                            st.session_state.output_unit_for_download = 'm3'
                        elif selected_output_unit == 'Block Mass [t]':
                            if download_density_kg_m3 and download_density_kg_m3 > 0:
                                final_output_blocks_converted = [(x**3 * download_density_kg_m3) / 1000 for x in final_generated_blocks_m_axis]
                                st.session_state.output_unit_for_download = 't'
                            else:
                                st.error("Invalid density for mass calculation. Please provide a positive density.")
                                final_output_blocks_converted = [] # Clear if density is invalid
                                st.session_state.output_unit_for_download = None

                        st.session_state.generated_blocks_for_download = final_output_blocks_converted
                        
                        if final_output_blocks_converted:
                            st.success(f"Generated {len(final_output_blocks_converted)} blocks for download in '{selected_output_unit}'.")
                            
                            # Optional: Display a small histogram of the generated blocks (in their final unit)
                            fig_gen, ax_gen = plt.subplots(figsize=(8, 4))
                            ax_gen.hist(final_output_blocks_converted, bins='auto', density=True, histtype='stepfilled', color='tab:blue', alpha=0.3)
                            ax_gen.set_title(f"Histogram of Generated Blocks ({len(final_output_blocks_converted)} blocks)")
                            ax_gen.set_xlabel(selected_output_unit)
                            ax_gen.set_ylabel("Probability density")
                            st.pyplot(fig_gen)
                            plt.close(fig_gen)
                        else:
                            st.warning("No blocks generated within the specified min/max range after unit conversion. Adjust parameters.")
                            st.session_state.generated_blocks_for_download = []
                            st.session_state.output_unit_for_download = None
                    else:
                        st.warning("No blocks generated within the specified min/max range. Try adjusting the range or increase the 'Number of blocks to generate'.")
                        st.session_state.generated_blocks_for_download = []
                        st.session_state.output_unit_for_download = None
        else: # generation_possible_overall is False (due to min/max error or density error)
            st.info("Adjust input values or ensure selected distribution parameters are available for generation.")


    # 4. Download Button (only display if blocks were successfully generated)
    if 'generated_blocks_for_download' in st.session_state and st.session_state.generated_blocks_for_download and st.session_state.output_unit_for_download:
        
        # Format the blocks as a string, each on a new line
        # Use different precision for volume (m³) vs mass (t)
        if st.session_state.output_unit_for_download == 'm3':
             output_string = "\n".join(f"{x:.6f}" for x in st.session_state.generated_blocks_for_download) # 6 decimal places for m³
             file_name = f"{selected_download_distribution}_filtered_{st.session_state.output_unit_for_download}.txt"
        else: # 't'
             output_string = "\n".join(f"{x:.6f}" for x in st.session_state.generated_blocks_for_download) # 6 decimal places for t
             file_name = f"{selected_download_distribution}_filtered_{st.session_state.output_unit_for_download}.txt"

        st.download_button(
            label=f"Download Generated Blocklist ({st.session_state.output_unit_for_download.upper()})",
            data=output_string,
            file_name=file_name,
            mime="text/plain",
            on_click="ignore",
            help=f"Download the list of generated block values in {st.session_state.output_unit_for_download.upper()}."
        )
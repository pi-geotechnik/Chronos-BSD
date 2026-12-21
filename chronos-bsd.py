# -*- coding: utf-8 -*-
# --------------------------------------------------------------
# Chronos-BSD ... an open-source tool for return period calibration of rockfall block size distributions
# by Mariella Illeditsch
# --------------------------------------------------------------
#
# Code and App Version 3.0 (see __version__ below)
# (c) Mariella Illeditsch, 2026
# mariella.illeditsch@pi-geo.at
# Version 1.0 Mar 2025
# Version 1.1 Mar 2026: line 67: Rounding of volumes removed
# Version 1.2 Jun 2026: adding Rosin-Rammler/Weibull_min
# Version 2.1 Jul 2026: replacing powerlaw by lognorm and adding annuality analysis
# Version 2.2 Oct 2026: adding return periods 500 and 1000
# Version 2.3 Nov 2026: adding KS-Test, sorting parameters and more sample files (later removed)
# Version 2.4 Nov 2026: adding Poisson-Gamma confindence interval (after Garwood, 1936), removing expon model
# Version 2.5 Nov 2026: determining best-fit, adding figure with confidence band
# Version 2.6 Nov 2026: review fixes - AIC/BIC count only free parameters, local seeded RNG
#                       for sampling, input validation, cached fits, unit tests (tests/), adding Patergassen sample
# Version 3.0 Nov 2026: faster reruns (Step 3/4 as fragments, cached figures), loc = 0.95*min(a)
#                       counted as estimated parameter (boundary rule with 1% tolerance),
#                       F-M plot for both options with all models, adding Obersee sample
# Version 3.0.1 Dec 2026: field anchors of the case studies preset in Step 3 (Patergassen scenario A;
#                       scenario B and sources in an info box); zt illeditsch logo hidden, version centered
# 
# --------------------------------------------------------------

__version__ = "3.0.1"

import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import base64
import os
import io
import threading
from scipy import stats

import core
plt.rcParams['mathtext.fontset'] = 'cm'

# --- Configuration and constants ---
# Set page configuration
st.set_page_config(
    page_title=f"Chronos-BSD {__version__} - Return period calibration of rockfall block size distributions",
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
        color: #495057; /* dark grey */
    }
    </style>
""", unsafe_allow_html=True)

# Path to the logo
LOGO_PATH = "pi-geotechnik-1-RGB-192-30-65.png"

# Example file URLs on GitHub
EXAMPLE_FILES = {
    "Dolomite_491": "https://github.com/pi-geotechnik/Chronos-BSD/raw/main/blocklist_obersee_dolomite_barriers_1988-2017_491_m3.txt",
    "Meta-Sandstone_32": "https://github.com/pi-geotechnik/Chronos-BSD/raw/main/blocklist_patergassen_metasandstone_RBSD_32_m3.txt"
}

# Field anchors of the case studies (preset in Step 3 when a sample file is loaded)
EXAMPLE_ANCHORS = {
    "Dolomite_491": dict(
        v=1.0, t=25.0, k=2,
        note="Field anchor (Obersee, ÖBB rail record, Laimer 2019): block volume 1.0 m³, "
             "return period 25 years, k = 2 (preset)."),
    "Meta-Sandstone_32": dict(
        v=0.38, t=29.0, k=1,
        note="Field anchors (Patergassen, WLV barrier observations 1995–2024): "
             "scenario A: largest observed block 0.38 m³ in 29 years, k = 1 (preset); "
             "scenario B: 0.11 m³ with a return period of 10 years, k = 3 "
             "(3 blocks > 0.1 m³ in 29 years)."),
}
ANCHOR_DEFAULTS = dict(v=0.5, t=30.0, k=1)

# matplotlib is not thread-safe; Streamlit runs overlapping script reruns in separate threads.
# Serialize all figure creation/rendering with one process-wide lock (st.cache_resource keeps
# the same lock object across reruns and sessions).
@st.cache_resource
def _matplotlib_lock():
    return threading.RLock()

MPL_LOCK = _matplotlib_lock()

# Minimum number of valid (finite, positive) block values required for fitting
MIN_VALID_BLOCKS = 10

# --- Help functions ---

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
    
def _fig_to_png(fig, dpi=110):
    """Render a matplotlib figure to PNG bytes and close it."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()

@st.cache_data(show_spinner=False)
def exploratory_png(m_axes: tuple) -> bytes:
    """Cached Step-1 figure (only re-rendered when the data change)."""
    with MPL_LOCK:
        return _fig_to_png(calculate_and_visualize_percentiles(list(m_axes)))

@st.cache_data(show_spinner=False)
def fits_png(m_axes: tuple) -> bytes:
    """Cached Step-2 figure (only re-rendered when the data change)."""
    with MPL_LOCK:
        return _fig_to_png(fit_distributions_and_visualize(list(m_axes), core.fit_all(m_axes)))

# Display settings and session-state parameter keys of the candidate models
# (order = fitting/plotting order of core.MODELS)
MODEL_SPECS = {
    'genexpon':    {'dist': core.MODELS['genexpon'],    'color': '#800020', 'keys': ['a1', 'b1', 'c1', 'loc1', 'scale1']},
    'lognorm':     {'dist': core.MODELS['lognorm'],     'color': '#006400', 'keys': ['s4', 'loc4', 'scale4']},
    'weibull_min': {'dist': core.MODELS['weibull_min'], 'color': '#C05A3E', 'keys': ['c2', 'loc2', 'scale2']},
}

@st.cache_data(show_spinner="Fitting distributions...")
def fit_all(m_axes: tuple) -> dict:
    """Cached wrapper around core.fit_all (fits are only recomputed when the data change)."""
    return core.fit_all(m_axes)

def fit_distributions_and_visualize(m_axes, fits):
    """
    Visualizes the fitted PDFs, CDFs, and Log-Survival (CCDF) curves for upper
    tail diagnostics. `fits` is the result of fit_all(); failed fits are skipped.
    """
    fig, (ax4, ax5, ax6) = plt.subplots(nrows=1, ncols=3, figsize=(18, 4))

    ax4.hist(m_axes, color='tab:blue', density=True, bins='auto', histtype='stepfilled', alpha=0.3, label='upload pdf')
    steps = np.linspace(0.01, 1.00, num=100)
    percentiles_m_axes = np.quantile(m_axes, steps)
    ax5.plot(percentiles_m_axes, steps, lw=8.0, color='tab:blue', alpha=0.3, label='upload cdf')
    ax6.plot(percentiles_m_axes, 1 - steps, lw=8.0, color='tab:blue', alpha=0.3, label='upload tail')

    for name, spec in MODEL_SPECS.items():
        params = fits.get(name, {}).get('params')
        if params is None:
            continue
        dist, color = spec['dist'], spec['color']
        X = np.linspace(dist.ppf(0.001, *params), dist.ppf(0.999, *params), len(m_axes))
        ax4.plot(X, dist.pdf(X, *params), color, lw=1.0, alpha=0.7, label=f'{name} pdf')
        ax5.plot(X, dist.cdf(X, *params), color, lw=1.0, alpha=0.7, label=f'{name} cdf')
        ax6.plot(X, 1 - dist.cdf(X, *params), color, lw=1.0, alpha=0.7, label=f'{name} tail')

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
    """Processes uploaded file content, converts units, and calculates m_axes."""
    try:
        values, n_non_finite, n_non_positive = core.parse_values(file_content)
        n_total = len(values) + n_non_finite + n_non_positive

        if n_non_finite or n_non_positive:
            st.session_state.data_notice = (
                f"{n_non_finite + n_non_positive} of {n_total} values were discarded "
                f"({n_non_finite} non-finite (inf/nan), {n_non_positive} ≤ 0)."
            )
        if len(values) < MIN_VALID_BLOCKS:
            st.error(f"Only {len(values)} valid block values found. At least {MIN_VALID_BLOCKS} valid "
                     "(finite, positive) values are required for distribution fitting.")
            st.stop()

        if unit_type == "Volume in m³":
            volumes_m3 = values
        elif unit_type == "Mass in t (density required)":
            if not density_kg_m3 or density_kg_m3 <= 0:
                st.error("Density must be a positive number for mass input.")
                return None, None, None
            volumes_m3 = [val * 1000 / density_kg_m3 for val in values]
        
        m_axes = core.volumes_to_axes(volumes_m3)
        return m_axes, volumes_m3, len(values)
    except (ValueError, TypeError) as e:
        st.error(f"Error processing data: {e}. Please ensure the file contains only valid numbers and uses a dot '.' as a decimal separator.")
        return None, None, None

def clear_all_data():
    """Clears all data-related session state variables."""
    keys_to_clear = [
        'm_axes', 'volumes_m3', 'uploaded_file_content', 'uploaded_filename',
        'block_count', 'file_source', 'sample_name', 'anchor_v_input', 'anchor_t_input', 'anchor_k_input', 'success_message', 'last_error_message', 'data_notice',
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
    # Clear both result tables when the calibration method changes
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
FIRM_NAME = "zt illeditsch"
FIRM_URL = "https://zt-illeditsch.at"


def _svg_data_uri(filename):
    """SVG file from assets/ as data URI (None if missing)."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", filename), "rb") as fh:
            return "data:image/svg+xml;base64," + base64.b64encode(fh.read()).decode()
    except FileNotFoundError:
        return None


st.title("Chronos-BSD: return period calibration of rockfall block size distributions")
with st.expander("ℹ️ About This Project"):
    st.markdown(f"""
    Version {__version__}, December 2026
    * This method was originally developed during the [doctoral thesis](https://repositum.tuwien.at/handle/20.500.12708/189867) of Mariella ILLEDITSCH at TU Wien (2023). 
    * Corresponding references: [Illeditsch & Preh (2020)](https://onlinelibrary.wiley.com/doi/abs/10.1002/geot.202000021), [Illeditsch & Preh (2024)](https://link.springer.com/article/10.1007/s11069-024-06432-4).
    ### 🧗‍♀️ Problem statement
    As demonstrated in the research above, designing rockfall protection measures based on a single *design block* often results in unreliable trajectories (i.e., kinetic energies, bounce heights, and runout distances). Furthermore, Block Size Distributions (BSDs) derived purely from debris fields are highly subjective. Linking the percentiles of such field-derived BSDs (e.g., the 95th-98th percentile according to ONR 24810) directly to the frequency of rockfall events is scientifically problematic and physically flawed.
    ### 💡 The Solution
    This application provides a workflow for holistic rockfall hazard assessment, also when only a limited number of block size measurements is available.
    * **Curve Fitting & Blocklists:** the app visualizes BSDs, fits advanced statistical distribution functions (like genexpon or weibull_min, also known as Rosin-Rammler), including goodness-of-fit-tests, and generates robust blocklists (intensity-frequency-relations) for rockfall simulations.
    * **Return Period Analysis:** it bridges the gap between spatial geometry and time. A fitted distribution natively only provides the *relative* probability of block sizes. By defining a known worst-case anchor event (a specific block size and its estimated return period), the geometrical distribution is translated into temporal return periods. This allows for the calculation of yearly rockfall events (of any size) and of block sizes for specific return periods (e.g., 30, 100, 150 and 300-year events).
    ### ⚠️ Practical Application & Expert Judgment
    Fitted statistical distributions range mathematically from dust particles to infinite rock masses, which is not useful for numerical modeling. **Expert opinion is required** to define meaningful boundaries:
    * **Upper Cut-off (Worst-Case):** based on the return period analysis, unrealistic extreme events with return periods far beyond the structure's lifespan can be neglected.
    * **Lower Cut-off:** simulation programs generally struggle to realistically calculate the trajectories of very small blocks. Therefore, a reasonable minimum block size should be defined by the user depending on the simulation tool.
    
    *This application is an open-source project by Mariella Illeditsch.*
    """)
    
    
# --- Sidebar for user input ---
with st.sidebar:
    chronos_logo = _svg_data_uri("chronos-bsd-logo.svg")
    if chronos_logo:
        st.markdown(
            f'<div style="margin:0.2rem 0 0.4rem 0"><img src="{chronos_logo}" alt="Chronos-BSD" width="230" '
            f'style="vertical-align:middle"></div>',
            unsafe_allow_html=True)
    else:
        st.title("Chronos-BSD")
    # zt illeditsch logo omitted for now (FIRM_NAME/FIRM_URL kept for later)
    st.markdown(
        f'<div style="width:230px;text-align:center;margin:-0.3rem 0 0.8rem 0;'
        f'font-size:0.875rem;color:rgba(49,51,63,0.6)">Version {__version__}</div>',
        unsafe_allow_html=True)
    st.header("Input")
    st.divider()
    # Initialise the uploader_key
    if 'uploader_key' not in st.session_state:
        st.session_state.uploader_key = 0

    # 1. Sample files at the top (all natively in m³)
    st.subheader("Load Example File")
    for name, url in EXAMPLE_FILES.items():
        if st.button(f"Load sample file '{name}'"):
            st.session_state.uploader_key += 1
            clear_all_data()

            with st.spinner(f"Loading '{name}'..."):
                try:
                    response = requests.get(url, timeout=10)
                    response.raise_for_status()
                    example_file_content = response.content.decode("utf-8")
                    # Sample files are always in m³
                    m_axes, volumes_m3, block_count = process_uploaded_data(example_file_content, "Volume in m³", None)
                    if m_axes is not None:
                        st.session_state.update({
                            'uploaded_file_content': example_file_content, 'uploaded_filename': f"sample_{name}.txt",
                            'm_axes': m_axes, 'volumes_m3': volumes_m3, 'block_count': block_count,
                            'file_source': 'sample', 'unit': "Volume in m³", 'sample_name': name,
                            'success_message': f"The sample file '{name}' was loaded successfully."
                        })
                    else:
                        st.session_state['last_error_message'] = f"Error processing the sample file '{name}'."
                except requests.exceptions.RequestException as e:
                    st.session_state['last_error_message'] = f"Error loading file from URL: {e}"
                except UnicodeDecodeError:
                    st.session_state['last_error_message'] = (
                        f"The sample file '{name}' is not valid UTF-8 text and could not be read."
                    )
            st.rerun()

    st.divider()

    # 2. Own upload with the corresponding unit selection
    st.subheader("Upload Your Own File")

    if 'unit' not in st.session_state:
        st.session_state.unit = "Volume in m³"

    selected_unit = st.selectbox("Select unit of your data:", ["Volume in m³", "Mass in t (density required)"])

    if st.session_state.unit != selected_unit and st.session_state.get('file_source') == 'user':
        clear_all_data()
        st.session_state.unit = selected_unit
        st.rerun()
    else:
        st.session_state.unit = selected_unit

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
                try:
                    file_content = uploaded_user_file.read().decode("utf-8")
                except UnicodeDecodeError:
                    st.session_state.last_error_message = (
                        f"The file '{uploaded_user_file.name}' could not be read: it is not a UTF-8 text file. "
                        "Please upload a plain text file (.txt) with one number per line."
                    )
                    st.rerun()
                m_axes, volumes_m3, block_count = process_uploaded_data(file_content, selected_unit, density_input)

                if m_axes is not None:
                    st.session_state.m_axes = m_axes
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

if st.session_state.get('data_notice'):
    st.warning(st.session_state.get('data_notice'))
    st.session_state.data_notice = None

if st.session_state.get('last_error_message'):
    st.error(st.session_state.get('last_error_message'))
    st.session_state.last_error_message = None

if not st.session_state.get('m_axes'):
    st.info("Please select a unit from the left-hand sidebar and upload a sample file or your own file to get started.")
else:
    # All subsequent calculations and displays
    m_axes = st.session_state['m_axes']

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
    st.image(exploratory_png(tuple(st.session_state.m_axes)), width="stretch")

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
    fits = fit_all(tuple(st.session_state.m_axes))
    for model_name, fit in fits.items():
        if fit['error'] is not None:
            st.error(f"Fitting the {model_name} model failed: {fit['error']}")
            continue
        for key, value in zip(MODEL_SPECS[model_name]['keys'], fit['params']):
            st.session_state[key] = value
    st.image(fits_png(tuple(st.session_state.m_axes)), width="stretch")

    st.subheader("Tabular Comparison of Percentiles")
    
    table_view = st.radio("Select table view:", ("Compact", "Full"), horizontal=True)
    percentiles_to_show = [0, 25, 50, 75, 95, 96, 97, 98, 100] if table_view == "Compact" else list(range(0, 95, 5)) + list(range(95, 101))
        
    required_params = ['a1', 'b1', 'c1', 'loc1', 'scale1', 'c2', 'loc2', 'scale2', 's4', 'loc4', 'scale4']
    if all(param in st.session_state for param in required_params):
        upload_perc = np.percentile(m_axes, percentiles_to_show)
        L1s = np.array(calculate_distribution_percentiles(stats.genexpon, percentiles_to_show, st.session_state.a1, st.session_state.b1, st.session_state.c1, st.session_state.loc1, st.session_state.scale1))
        L2s = np.array(calculate_distribution_percentiles(stats.weibull_min, percentiles_to_show, st.session_state.c2, st.session_state.loc2, st.session_state.scale2))
        L4s = np.array(calculate_distribution_percentiles(stats.lognorm, percentiles_to_show, st.session_state.s4, st.session_state.loc4, st.session_state.scale4))
        
        df1 = pd.DataFrame({
            "percentile": [str(p) for p in percentiles_to_show],
            "sample [m³]": upload_perc**3, "genexpon [m³]": L1s**3,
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
            st.dataframe(df_params.style.hide(axis="index"), width="stretch")
            
        # --- Goodness-of-Fit (Kolmogorov-Smirnov Test and Information Criteria) ---
        st.subheader("📈 Goodness-of-Fit")

        # Expandable info on interpreting the KS test
        with st.expander("ℹ️ How to interpret the KS and Information Criteria parameters", expanded=False):
            st.markdown("""
            * **$D$-Statistic ($D$):** Measures the maximum vertical distance between the empirical and theoretical CDFs. Lower values indicate a closer fit across the entire dataset.
            * **Asymptotic $p$-Value:** If $p > 0.05$, the null hypothesis (that the sample follows the distribution) **cannot be rejected** at the 95% confidence level.
              * *Note on Statistical Validity:* Because distribution parameters are estimated directly from the sample via MLE, these asymptotic p-values are conservatively biased (inflated) and should primarily be used as a comparative relative metric (Lilliefors, 1967).
            * **AIC & BIC (Akaike & Bayesian Information Criteria):** Evaluate the quality of each fit by balancing goodness-of-fit against model complexity (the number of fitted parameters, $k$).
              * **Lower (or more negative) values are superior.**
              * BIC imposes a stronger penalty on parameter redundancy than AIC, making it highly valuable for preventing "overfitting" in smaller samples (e.g., $n < 50$).
            """)
            
        # KS test of each fitted model against the measured axes (m_axes)
        # scipy.stats.kstest(data, cdf_name, args=(params...))
        ks_res = {}

        # genexpon
        d_gen, p_gen = stats.kstest(m_axes, stats.genexpon.cdf, args=(
            st.session_state.a1, st.session_state.b1, st.session_state.c1,
            st.session_state.loc1, st.session_state.scale1
        ))
        ks_res['genexpon'] = (d_gen, p_gen)

        # weibull_min
        d_wei, p_wei = stats.kstest(m_axes, stats.weibull_min.cdf, args=(
            st.session_state.c2, st.session_state.loc2, st.session_state.scale2
        ))
        ks_res['weibull_min'] = (d_wei, p_wei)

        # lognorm
        d_log, p_log = stats.kstest(m_axes, stats.lognorm.cdf, args=(
            st.session_state.s4, st.session_state.loc4, st.session_state.scale4
        ))
        ks_res['lognorm'] = (d_log, p_log)

        # Information criteria; a loc fixed via floc is not counted as a free parameter
        aic_gen, bic_gen = core.aic_bic(stats.genexpon, fits['genexpon']['params'], m_axes,
                                        core.n_free_params('genexpon', fits['genexpon']['loc_fixed']))
        aic_wei, bic_wei = core.aic_bic(stats.weibull_min, fits['weibull_min']['params'], m_axes,
                                        core.n_free_params('weibull_min', fits['weibull_min']['loc_fixed']))
        aic_log, bic_log = core.aic_bic(stats.lognorm, fits['lognorm']['params'], m_axes,
                                        core.n_free_params('lognorm', fits['lognorm']['loc_fixed']))
        st.session_state.aic_gen = aic_gen
        st.session_state.aic_wei = aic_wei
        st.session_state.aic_log = aic_log

        # Summary as DataFrame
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

        # Styling function for red and green text
        def color_hypothesis(val):
            if val == "Rejected":
                return "color: #D32F2F; font-weight: bold;"  # strong red, bold
            elif val == "Not rejected":
                return "color: #388E3C; font-weight: bold;"  # muted green, bold
            return ""

        # Apply the style to the DataFrame and render it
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

        selection_text = (f"🏆 **Lowest AIC:** {best_aic_model}, **lowest BIC:** {best_bic_model}")
        if best_aic_model != best_bic_model:
            selection_text += ("\n\nAIC and BIC disagree: BIC penalizes additional parameters more strongly "
                               "than AIC. Consider both criteria together with the KS test and the tail plot.")
        st.info(selection_text)


        # --- Sorting parameters ---        
        st.subheader("📈 Sorting & Dispersion Parameters")

        # Helper: percentiles (10, 16, 30, 60, 84, 90)
        p_sel = [10, 16, 30, 60, 84, 90]
        up_sel = np.percentile(m_axes, p_sel)
        L1s_sel = np.array(calculate_distribution_percentiles(stats.genexpon, p_sel, st.session_state.a1, st.session_state.b1, st.session_state.c1, st.session_state.loc1, st.session_state.scale1))
        L2s_sel = np.array(calculate_distribution_percentiles(stats.weibull_min, p_sel, st.session_state.c2, st.session_state.loc2, st.session_state.scale2))
        L4s_sel = np.array(calculate_distribution_percentiles(stats.lognorm, p_sel, st.session_state.s4, st.session_state.loc4, st.session_state.scale4))

        # Sorting parameters after Wannenmacher (2023) and Folk & Ward (1957)
        def calc_all_ratios(p_arr):
            d10, d16, d30, d60, d84, d90 = p_arr
            v10, v90 = (p_arr**3)[[0, 5]]

            # Heterogeneity coefficients after Wannenmacher (2023)
            cu_bv = d60 / d10 if d10 > 0 else np.nan
            cc_bv = (d30**2) / (d10 * d60) if (d10 > 0 and d60 > 0) else np.nan

            # Edge-length sorting after Folk & Ward (1957)
            rd84_16 = d84 / d16 if d16 > 0 else np.nan

            # Volume range (V = d³)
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
            "lognorm": [r_lognorm[0], r_lognorm[1], r_lognorm[2], r_lognorm[3]]
        })
        st.dataframe(df_ratios.style.hide(axis="index"))
            
    else:
        st.info("Fitting parameters not yet available. Results will be shown after data processing.")
        
    @st.fragment
    def step3_return_periods():
        """Step 3 runs as a fragment: changing anchor, k or λ₀ reruns only this section."""
        # =========================================================================
        # STEP 3: TEMPORAL RETURN PERIOD ANALYSIS & UNCERTAINTY
        # =========================================================================
        st.divider()
        st.header("Step 3: Temporal Return Period Analysis & Uncertainty Calibration")
        st.markdown(
            "Grounding the geometric block population into a marked Poisson point process via an empirical anchor event "
            r"(Option 1) or an annualized baseline frequency $\lambda_0$ (Option 2). For anchor-calibrated models (Option 1), "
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
            _anchor = EXAMPLE_ANCHORS.get(st.session_state.get("sample_name")) if st.session_state.get("file_source") == "sample" else None
            if _anchor:
                st.info("📍 " + _anchor["note"])
            _preset = _anchor or ANCHOR_DEFAULTS
            st.session_state.setdefault("anchor_v_input", float(_preset["v"]))
            st.session_state.setdefault("anchor_t_input", float(_preset["t"]))
            st.session_state.setdefault("anchor_k_input", int(_preset["k"]))
            col_anchor1, col_anchor2 = st.columns(2)
            anchor_block_volume = col_anchor1.number_input(
                "Block volume of the anchor event [m³]",
                min_value=0.001, step=0.1, format="%.3f", key="anchor_v_input",
                on_change=clear_annual_results_table
            )
            anchor_return_period = col_anchor2.number_input(
                "Return period of the anchor event [years]",
                min_value=0.1, step=1.0, format="%.1f", key="anchor_t_input",
                on_change=clear_annual_results_table
            )
            anchor_block_axis = anchor_block_volume ** (1/3)

            # Plausibility notes only (no effect on the calculation)
            v_sample_max = max(st.session_state.volumes_m3)
            if anchor_block_volume > v_sample_max:
                st.info(f"ℹ️ The anchor volume ({anchor_block_volume:g} m³) exceeds the largest sampled block "
                        f"({v_sample_max:g} m³). The calibration extrapolates the fitted tail beyond the data.")
            below_support = [
                f"{name} (loc³ = {st.session_state[loc_key]**3:.4g} m³)"
                for name, loc_key in [("genexpon", "loc1"), ("weibull_min", "loc2"), ("lognorm", "loc4")]
                if loc_key in st.session_state and anchor_block_axis <= st.session_state[loc_key]
            ]
            if below_support:
                st.info("ℹ️ The anchor volume lies below the lower support bound of: " + ", ".join(below_support)
                        + ". For these models every block exceeds the anchor, so λ₀ equals the anchor rate 1/T.")

            # --- Poisson-Gamma (Garwood) Uncertainty of the Anchor Event ---
            with st.expander("📈 Poisson-Gamma (Garwood) uncertainty of the anchor event"):
                # Create two columns: left for inputs/info, right for the clean table
                col_exp_left, col_exp_right = st.columns([2, 3])

                with col_exp_left:
                    st.markdown("**Anchor observations**")
                    k_observed = st.number_input(
                        "Number of observed events (k):",
                        min_value=1, step=1, key="anchor_k_input",
                        help="How many blocks of at least this size (or larger) were observed in the timeframe?",
                        on_change=clear_annual_results_table
                    )
                    st.markdown(
                        f"This analysis keeps the mean anchor at **{anchor_return_period:.1f} years**, "
                        f"but assumes it is statistically backed by **{k_observed}** observed event(s). "
                        f"This corresponds to an effective normalized observation period of **{k_observed * anchor_return_period:.1f} years**."
                    )
                    st.caption(r"The baseline rate bounds are $\lambda_{low} = 1/T_{high}$ and $\lambda_{high} = 1/T_{low}$.")

                with col_exp_right:
                    st.markdown(r"**Confidence intervals for $T_{ref}$**")

                    t_ref = anchor_return_period
                    confidence_levels = [0.75, 0.80, 0.85, 0.90, 0.95]
                    interval_data = []

                    for conf in confidence_levels:
                        rate_lo, rate_hi = core.garwood_rates(k_observed, t_ref, conf)
                        t_low = 1.0 / rate_hi
                        t_high = 1.0 / rate_lo if rate_lo > 0 else float('inf')

                        interval_data.append({
                            "Confidence level": f"{conf*100:.0f}%",
                            "T_low [years]": f"{t_low:.1f}",
                            "T_high [years]": f"{t_high:.1f}"
                        })

                    df_intervals = pd.DataFrame(interval_data)

                    # Displaying a neat, narrow table on the right side
                    st.dataframe(
                        df_intervals.style.hide(axis="index"),
                        width="stretch"
                    )

        else:
            st.info("Estimate how many blocks (of size >= Vmin in the sample!) fall per year on average. The app will calculate the block sizes for several return periods.")
            user_lambda_0 = st.number_input(
                "Estimated Total Rockfalls per Year (λ₀) [events/year]:", 
                min_value=0.001, value=1.0, step=0.1, format="%.3f",
                on_change=clear_annual_results_table
            )

        # Results update automatically whenever an input of this step changes (fragment rerun)
        if True:
            results_data = []
            ci_data = []
            target_periods = [1, 5, 10, 25, 30, 50, 75, 100, 125, 150, 300, 500, 1000]

            def error_row(dist_name):
                """Result row with every column set to 'Error' (keeps the table rectangular)."""
                row = {"Distribution": dist_name, "λ₀ [events/year]": "Error"}
                row.update({f"{T}-year [m³]": "Error" for T in target_periods})
                return row

            distributions_dict = {name: (MODEL_SPECS[name]['dist'], MODEL_SPECS[name]['keys'])
                                  for name in ('genexpon', 'weibull_min', 'lognorm')}

            # Poisson (Garwood) 95% confidence limits of the anchor rate (Option 1 only)
            rate_low = rate_high = None
            if calibration_method.startswith("Option 1"):
                rate_low, rate_high = core.garwood_rates(k_observed, anchor_return_period, 0.95)

            def fmt_volume(v, decimals):
                return "n/a" if v is None else f"{v:.{decimals}f}"

            for dist_name, (dist_func, param_keys) in distributions_dict.items():
                if all(k in st.session_state for k in param_keys):
                    params = tuple(st.session_state[k] for k in param_keys)

                    try:
                        # Distinguishing where lambda_0 comes from
                        if calibration_method.startswith("Option 1"):
                            exceedance_prob_anchor = core.anchor_exceedance(dist_func, params, anchor_block_volume)
                            if exceedance_prob_anchor <= core.MIN_EXCEEDANCE:
                                results_data.append(error_row(dist_name))
                                continue

                            lambda_0 = core.calibrate_lambda0(dist_func, params, anchor_block_volume, anchor_return_period)

                            # --- V150 point estimate and confidence limits ---
                            lambda_0_low = rate_low / exceedance_prob_anchor
                            lambda_0_high = rate_high / exceedance_prob_anchor
                            v150_point = core.design_volume(dist_func, params, lambda_0, 150)
                            v150_low = core.design_volume(dist_func, params, lambda_0_low, 150)
                            v150_high = core.design_volume(dist_func, params, lambda_0_high, 150)

                            v150_point_val = "n/a" if v150_point is None else f"{v150_point:.2f} m³"
                            v150_high_val = "n/a" if v150_high is None else f"{v150_high:.2f} m³"
                            if v150_low is None:
                                # The optimistic end falls below the lower limit of the curve (V_min)
                                ci_interval_str = f"[< V_min – {v150_high_val}]"
                            else:
                                ci_interval_str = f"[{v150_low:.2f} m³ – {v150_high_val}]"

                            ci_data.append({
                                "Distribution": dist_name,
                                "V₁₅₀ Point Estimate": v150_point_val,
                                "95% Confidence Interval [V₁₅₀,low - V₁₅₀,high]": ci_interval_str
                            })
                        else:
                            lambda_0 = user_lambda_0

                        row = {"Distribution": dist_name, "λ₀ [events/year]": f"{lambda_0:.3f}"}
                        for T_target in target_periods:
                            row[f"{T_target}-year [m³]"] = fmt_volume(
                                core.design_volume(dist_func, params, lambda_0, T_target), 4)

                        results_data.append(row)
                    except Exception as e:
                        st.warning(f"{dist_name}: {e}")
                        results_data.append(error_row(dist_name))
                    
            # =========================================================================
            # SAVE VARIABLES PERSISTENTLY FOR THE PLOT
            # =========================================================================
            # Only distribution-independent quantities are stored; the plot derives
            # lambda_0 and its bounds for the selected distribution from these.
            if calibration_method.startswith("Option 1"):
                st.session_state.calibrated_v_anchor = anchor_block_volume
                st.session_state.calibrated_t_anchor = anchor_return_period
                st.session_state.calibrated_rate_low = rate_low
                st.session_state.calibrated_rate_high = rate_high
            else:
                st.session_state.calibrated_lambda_user = user_lambda_0
                st.session_state.calibrated_v_anchor = None
                st.session_state.calibrated_t_anchor = None
                st.session_state.calibrated_rate_low = None
                st.session_state.calibrated_rate_high = None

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

            # Note if n/a values occur
            if "n/a" in st.session_state.annual_results_df.values:
                st.info(r"ℹ️ **Note on 'n/a' values:** return periods $T < 1/\lambda_0$ are mathematically invalid because they are shorter than the mean recurrence interval of any rockfall event at this site (i.e., multiple events occur per year). For these periods, no unique extreme design block size can be defined.")

        show_ci = calibration_method.startswith("Option 1") and 'ci_results_df' in st.session_state
        if 'annual_results_df' in st.session_state:
            col_ci_table, col_ci_plot = st.columns([0.48, 0.52], gap="medium")

            with col_ci_table:
              if show_ci:
                st.markdown("##### 🎯 95% Confidence Intervals for the 150-Year Design Block ($V_{150}$):")
                st.dataframe(st.session_state.ci_results_df.style.hide(axis="index"), width="stretch")
                st.caption(
                    "ℹ️ The confidence intervals propagate the statistical Poisson uncertainty "
                    "of the historical anchor event ($T_{ref}$ based on $k$) into the 150-year design block."
                )
              else:
                st.info("ℹ️ Option 2: no confidence interval is computed because λ₀ is entered directly. "
                        "The plot shows the frequency-magnitude curves for the entered λ₀.")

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
                        key="fm_plot_dist_selector",
                        help="Preselected: the model with the lowest AIC in Step 2. AIC and BIC measure the fit "
                             "to the sampled range, not to the design tail: compare the other models (thin lines)."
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
                        v_min_emp = float(min(st.session_state.volumes_m3))

                        # Upper limit: largest finite V150 upper CI bound of all models (fallback 10 m³)
                        def _ci_upper_bound(interval_str):
                            upper = str(interval_str).rsplit("–", 1)[-1].replace("m³", "").strip(" ]")
                            try:
                                return float(upper)
                            except ValueError:  # "n/a"
                                return np.nan
                        ci_col = "95% Confidence Interval [V₁₅₀,low - V₁₅₀,high]"
                        ci_strings = st.session_state.ci_results_df[ci_col] if show_ci else []
                        v150_highs = np.array([_ci_upper_bound(s) for s in ci_strings])
                        v150_highs = v150_highs[np.isfinite(v150_highs) & (v150_highs > 0)]
                        v_max_calc = float(v150_highs.max()) * 1.4 if v150_highs.size else 10.0
                        v_max_calc = max(v_max_calc, v_min_emp * 10.0)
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
                                exceed_prob = core.anchor_exceedance(dist_func, params, v_anc)
                                st_lambda_0 = core.calibrate_lambda0(dist_func, params, v_anc, t_anc)
                                if r_low is not None and r_high is not None:
                                    st_lambda_low = r_low / exceed_prob
                                    st_lambda_high = r_high / exceed_prob
                        else:
                            st_lambda_0 = st.session_state.get('calibrated_lambda_user', user_lambda_0)

                        def _lambda0_for(name):
                            """Central lambda_0 of another model, for the comparison curves."""
                            d, keys = params_dict[name]
                            p = tuple(st.session_state[k] for k in keys)
                            if calibration_method.startswith("Option 1"):
                                try:
                                    return d, p, core.calibrate_lambda0(d, p, st.session_state.get('calibrated_v_anchor'),
                                                                         st.session_state.get('calibrated_t_anchor'))
                                except (ValueError, TypeError):
                                    return d, p, None
                            return d, p, st_lambda_0
                    
                        # Generate compact matplotlib figure (perfect for 2-column layout)
                        with MPL_LOCK:
                            fig_fm, ax_fm = plt.subplots(figsize=(5.5, 3.8), dpi=150)
                            fig_fm.patch.set_facecolor('white')
                            ax_fm.set_facecolor('white')
                    
                            # Thin comparison curves of the other models
                            for other in dist_options:
                                if other == selected_plot_dist or not all(k in st.session_state for k in params_dict[other][1]):
                                    continue
                                d_o, p_o, lam_o = _lambda0_for(other)
                                if lam_o is not None:
                                    ax_fm.plot(v_axis, lam_o * d_o.sf(a_axis, *p_o), color=MODEL_SPECS[other]['color'],
                                               lw=0.9, alpha=0.8, label=other)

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
                                        label=f"Anchor ({v_anc} m³, {t_anc:g} a)"
                                    )
                    
                            # Format Plot (Log-Log Scale)
                            ax_fm.set_xscale("log")
                            ax_fm.set_yscale("log")
                            ax_fm.set_xlabel(r"Volume $V$ [$\mathrm{m}^3$]", fontsize=9)
                            ax_fm.set_ylabel(r"Rate $\lambda(V)$ [$\mathrm{a}^{-1}$]", fontsize=9)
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


    step3_return_periods()

    @st.fragment
    def step4_blocklist_export():
        """Step 4 runs as a fragment: changing export settings reruns only this section."""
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


            if min_block_volume >= max_block_volume:
                st.error("Minimum block volume must be less than maximum block volume.")
                generation_possible_overall = False # Disable generation if the range is invalid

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

            random_seed = st.number_input(
                "Random seed",
                min_value=0,
                value=42,
                step=1,
                key="random_seed_input",
                help="Seed of the random number generator. The same seed and inputs reproduce the same blocklist.",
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
                        spec = MODEL_SPECS[selected_download_distribution]
                        dist_function = spec['dist']
                        params_for_rvs = tuple(st.session_state[k] for k in spec['keys'])

                        # Inverse-transform sampling over the truncated interval with a local seeded generator
                        try:
                            generated_volumes = core.sample_blocks(dist_function, params_for_rvs, min_block_volume,
                                                                   max_block_volume, num_samples, random_seed)
                        except ValueError as e:
                            # Volume window has (numerically) zero probability mass under the fitted model
                            st.error(str(e))
                            generated_volumes = None

                        if generated_volumes is None:
                            st.session_state.generated_blocks_for_download = []
                            st.session_state.output_unit_for_download = None
                        elif generated_volumes:
                            # Convert to desired output unit
                            final_output_blocks_converted = []
                            if selected_output_unit == 'Block Volume [m³]':
                                final_output_blocks_converted = list(generated_volumes)
                                st.session_state.output_unit_for_download = 'm3'
                            elif selected_output_unit == 'Block Mass [t]':
                                if download_density_kg_m3 and download_density_kg_m3 > 0:
                                    final_output_blocks_converted = [(v * download_density_kg_m3) / 1000 for v in generated_volumes]
                                    st.session_state.output_unit_for_download = 't'
                                else:
                                    st.error("Invalid density for mass calculation. Please provide a positive density.")
                                    final_output_blocks_converted = [] # Clear if density is invalid
                                    st.session_state.output_unit_for_download = None

                            st.session_state.generated_blocks_for_download = final_output_blocks_converted
                        
                            if final_output_blocks_converted:
                                st.success(f"Generated {len(final_output_blocks_converted)} blocks for download in '{selected_output_unit}'.")
                            
                                # Optional: Display a small histogram of the generated blocks (in their final unit)
                                with MPL_LOCK:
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

    step4_blocklist_export()


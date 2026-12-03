"""
Industry groups for the "industry" feature, from the SIC code.

Copied from censere/preproc/parameters/parameters.py (INDUSTRIES), because that
package is not part of this repo and isn't available on Streamlit Cloud.
Keep the keys in sync with the training code: the model was trained on them.
"""

INDUSTRIES = {
    "software": {"label": "Software and IT services", "sic_ranges": [[7370, 7379]]},
    "tech_hardware": {"label": "Computers, chips and electronics", "sic_ranges": [[3570, 3579], [3660, 3679]]},
    "pharma_biotech": {"label": "Pharma and biotech", "sic_ranges": [[2830, 2836], [8731, 8731]]},
    "healthcare": {"label": "Medical devices and health services", "sic_ranges": [[3840, 3851], [8000, 8099]]},
    "banks": {"label": "Banks and credit", "sic_ranges": [[6000, 6199]]},
    "insurance": {"label": "Insurance", "sic_ranges": [[6300, 6411]]},
    "real_estate": {"label": "Real estate and REITs", "sic_ranges": [[6500, 6553], [6798, 6798]]},
    "other_finance": {"label": "Brokers, asset managers and holdings", "sic_ranges": [[6200, 6299], [6700, 6799]]},
    "energy": {"label": "Oil, gas and mining", "sic_ranges": [[1000, 1499], [2900, 2999]]},
    "utilities": {"label": "Utilities", "sic_ranges": [[4900, 4999]]},
    "telecom_media": {"label": "Telecom and media", "sic_ranges": [[2700, 2799], [4800, 4899], [7800, 7899]]},
    "consumer": {"label": "Retail, food and consumer", "sic_ranges": [[2000, 2399], [5000, 5999], [7000, 7099]]},
    "industrials": {"label": "Manufacturing, construction and transport",
                    "sic_ranges": [[1500, 1799], [2400, 3999], [4000, 4799]]},
    "other": {"label": "Other services", "sic_ranges": "all other SIC codes"},
}

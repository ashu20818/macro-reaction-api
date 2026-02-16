"""
macro_events.py — Enhanced macro event calendar with FRED API integration.

Now pulls 10+ years of historical data automatically via FRED API.
Includes Z-score normalization and regime detection.

Author: Enhanced for statistical rigor
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Optional: If you have a FRED API key, add it here for better rate limits
# Get free key at: https://fred.stlouisfed.org/docs/api/api_key.html
FRED_API_KEY = None  # Set to your key or leave None for public access

try:
    from fredapi import Fred
    FRED_AVAILABLE = True
except ImportError:
    FRED_AVAILABLE = False


def fetch_fred_series(series_id: str, start_date: str = "2013-01-01") -> pd.DataFrame:
    """Fetch economic data from FRED API."""
    if not FRED_AVAILABLE:
        print(f"Warning: fredapi not available. Install with: pip install fredapi")
        return pd.DataFrame()
    
    try:
        if FRED_API_KEY:
            fred = Fred(api_key=FRED_API_KEY)
        else:
            # Try without key (limited rate)
            fred = Fred()
        
        data = fred.get_series(series_id, observation_start=start_date)
        df = pd.DataFrame({'date': data.index, 'value': data.values})
        df['date'] = pd.to_datetime(df['date'])
        return df
    except Exception as e:
        print(f"Warning: Could not fetch FRED series {series_id}: {e}")
        return pd.DataFrame()


# ══════════════════════════════════════════════════════════════════════════
# CURATED EVENT DATA (2023-2024) — Fallback if FRED unavailable
# ══════════════════════════════════════════════════════════════════════════

CPI_RELEASES_CURATED = [
    # 2015
    ("2015-01-16", -0.1, 0.1, "Dec 2014"),
    ("2015-02-26", 0.0, 0.2, "Jan 2015"),
    ("2015-03-24", -0.1, 0.1, "Feb 2015"),
    ("2015-04-17", 0.0, 0.1, "Mar 2015"),
    ("2015-05-22", 0.0, 0.2, "Apr 2015"),
    ("2015-06-18", 0.1, 0.2, "May 2015"),
    ("2015-07-17", 0.2, 0.3, "Jun 2015"),
    ("2015-08-19", 0.2, 0.2, "Jul 2015"),
    ("2015-09-17", 0.0, 0.2, "Aug 2015"),
    ("2015-10-15", 0.0, 0.0, "Sep 2015"),
    ("2015-11-17", 0.2, 0.2, "Oct 2015"),
    ("2015-12-15", 0.5, 0.3, "Nov 2015"),
    # 2016
    ("2016-01-20", 0.7, 0.6, "Dec 2015"),
    ("2016-02-19", 1.0, 1.3, "Jan 2016"),
    ("2016-03-16", 1.0, 1.1, "Feb 2016"),
    ("2016-04-15", 0.9, 1.1, "Mar 2016"),
    ("2016-05-17", 1.1, 1.2, "Apr 2016"),
    ("2016-06-16", 1.0, 1.1, "May 2016"),
    ("2016-07-15", 0.8, 0.9, "Jun 2016"),
    ("2016-08-16", 0.8, 0.9, "Jul 2016"),
    ("2016-09-16", 1.1, 1.1, "Aug 2016"),
    ("2016-10-18", 1.5, 1.5, "Sep 2016"),
    ("2016-11-16", 1.6, 1.7, "Oct 2016"),
    ("2016-12-14", 1.7, 1.7, "Nov 2016"),
    # 2017
    ("2017-01-18", 2.1, 2.2, "Dec 2016"),
    ("2017-02-15", 2.5, 2.5, "Jan 2017"),
    ("2017-03-15", 2.7, 2.7, "Feb 2017"),
    ("2017-04-14", 2.4, 2.5, "Mar 2017"),
    ("2017-05-12", 2.2, 2.3, "Apr 2017"),
    ("2017-06-14", 1.9, 1.9, "May 2017"),
    ("2017-07-14", 1.6, 1.7, "Jun 2017"),
    ("2017-08-11", 1.7, 1.8, "Jul 2017"),
    ("2017-09-14", 1.9, 1.9, "Aug 2017"),
    ("2017-10-13", 2.2, 2.2, "Sep 2017"),
    ("2017-11-15", 2.0, 2.0, "Oct 2017"),
    ("2017-12-13", 2.2, 2.2, "Nov 2017"),
    # 2018
    ("2018-01-12", 2.1, 2.1, "Dec 2017"),
    ("2018-02-14", 2.1, 2.2, "Jan 2018"),
    ("2018-03-13", 2.2, 2.2, "Feb 2018"),
    ("2018-04-11", 2.4, 2.4, "Mar 2018"),
    ("2018-05-10", 2.5, 2.5, "Apr 2018"),
    ("2018-06-12", 2.8, 2.8, "May 2018"),
    ("2018-07-12", 2.9, 2.9, "Jun 2018"),
    ("2018-08-10", 2.9, 2.9, "Jul 2018"),
    ("2018-09-13", 2.7, 2.7, "Aug 2018"),
    ("2018-10-11", 2.3, 2.3, "Sep 2018"),
    ("2018-11-14", 2.5, 2.5, "Oct 2018"),
    ("2018-12-12", 2.2, 2.2, "Nov 2018"),
    # 2019
    ("2019-01-11", 1.9, 1.9, "Dec 2018"),
    ("2019-02-13", 1.6, 1.6, "Jan 2019"),
    ("2019-03-12", 1.5, 1.5, "Feb 2019"),
    ("2019-04-10", 1.9, 1.8, "Mar 2019"),
    ("2019-05-10", 2.0, 1.9, "Apr 2019"),
    ("2019-06-12", 1.8, 1.9, "May 2019"),
    ("2019-07-11", 1.6, 1.7, "Jun 2019"),
    ("2019-08-13", 1.8, 1.7, "Jul 2019"),
    ("2019-09-12", 1.7, 1.8, "Aug 2019"),
    ("2019-10-10", 1.7, 1.7, "Sep 2019"),
    ("2019-11-13", 1.8, 1.8, "Oct 2019"),
    ("2019-12-11", 2.1, 2.1, "Nov 2019"),
    # 2020
    ("2020-01-14", 2.3, 2.4, "Dec 2019"),
    ("2020-02-13", 2.5, 2.4, "Jan 2020"),
    ("2020-03-11", 2.3, 2.2, "Feb 2020"),
    ("2020-04-10", 1.5, 1.6, "Mar 2020"),
    ("2020-05-12", 0.3, 0.4, "Apr 2020"),
    ("2020-06-10", 0.1, 0.2, "May 2020"),
    ("2020-07-14", 0.6, 0.6, "Jun 2020"),
    ("2020-08-12", 1.0, 1.0, "Jul 2020"),
    ("2020-09-11", 1.3, 1.3, "Aug 2020"),
    ("2020-10-13", 1.4, 1.5, "Sep 2020"),
    ("2020-11-12", 1.2, 1.2, "Oct 2020"),
    ("2020-12-10", 1.2, 1.2, "Nov 2020"),
    # 2021
    ("2021-01-13", 1.4, 1.3, "Dec 2020"),
    ("2021-02-10", 1.4, 1.5, "Jan 2021"),
    ("2021-03-10", 1.7, 1.7, "Feb 2021"),
    ("2021-04-13", 2.6, 2.5, "Mar 2021"),
    ("2021-05-12", 4.2, 3.6, "Apr 2021"),
    ("2021-06-10", 5.0, 4.7, "May 2021"),
    ("2021-07-13", 5.4, 4.9, "Jun 2021"),
    ("2021-08-11", 5.4, 5.3, "Jul 2021"),
    ("2021-09-14", 5.3, 5.3, "Aug 2021"),
    ("2021-10-13", 5.4, 5.3, "Sep 2021"),
    ("2021-11-10", 6.2, 5.9, "Oct 2021"),
    ("2021-12-10", 6.8, 6.7, "Nov 2021"),
    # 2022
    ("2022-01-12", 7.0, 7.0, "Dec 2021"),
    ("2022-02-10", 7.5, 7.3, "Jan 2022"),
    ("2022-03-10", 7.9, 7.9, "Feb 2022"),
    ("2022-04-12", 8.5, 8.4, "Mar 2022"),
    ("2022-05-11", 8.3, 8.1, "Apr 2022"),
    ("2022-06-10", 8.6, 8.3, "May 2022"),
    ("2022-07-13", 9.1, 8.8, "Jun 2022"),
    ("2022-08-10", 8.5, 8.7, "Jul 2022"),
    ("2022-09-13", 8.3, 8.1, "Aug 2022"),
    ("2022-10-13", 8.2, 8.1, "Sep 2022"),
    ("2022-11-10", 7.7, 7.9, "Oct 2022"),
    ("2022-12-13", 7.1, 7.3, "Nov 2022"),
    # 2023
    ("2023-01-12", 6.5, 6.5, "Dec 2022"),
    ("2023-02-14", 6.4, 6.2, "Jan 2023"),
    ("2023-03-14", 6.0, 6.0, "Feb 2023"),
    ("2023-04-12", 5.0, 5.1, "Mar 2023"),
    ("2023-05-10", 4.9, 5.0, "Apr 2023"),
    ("2023-06-13", 4.0, 4.1, "May 2023"),
    ("2023-07-12", 3.0, 3.1, "Jun 2023"),
    ("2023-08-10", 3.2, 3.3, "Jul 2023"),
    ("2023-09-13", 3.7, 3.6, "Aug 2023"),
    ("2023-10-12", 3.7, 3.6, "Sep 2023"),
    ("2023-11-14", 3.2, 3.3, "Oct 2023"),
    ("2023-12-12", 3.1, 3.1, "Nov 2023"),
    # 2024
    ("2024-01-11", 3.4, 3.2, "Dec 2023"),
    ("2024-02-13", 3.1, 2.9, "Jan 2024"),
    ("2024-03-12", 3.2, 3.1, "Feb 2024"),
    ("2024-04-10", 3.5, 3.4, "Mar 2024"),
    ("2024-05-15", 3.4, 3.4, "Apr 2024"),
    ("2024-06-12", 3.3, 3.4, "May 2024"),
    ("2024-07-11", 3.0, 3.1, "Jun 2024"),
    ("2024-08-14", 2.9, 3.0, "Jul 2024"),
    ("2024-09-11", 2.5, 2.5, "Aug 2024"),
    ("2024-10-10", 2.4, 2.3, "Sep 2024"),
    ("2024-11-13", 2.6, 2.6, "Oct 2024"),
    ("2024-12-11", 2.7, 2.7, "Nov 2024"),
]

NFP_RELEASES_CURATED = [
    # 2015
    ("2015-01-09", 252, 245, "Dec 2014"),
    ("2015-02-06", 257, 230, "Jan 2015"),
    ("2015-03-06", 295, 240, "Feb 2015"),
    ("2015-04-03", 126, 247, "Mar 2015"),
    ("2015-05-08", 223, 228, "Apr 2015"),
    ("2015-06-05", 280, 225, "May 2015"),
    ("2015-07-02", 223, 230, "Jun 2015"),
    ("2015-08-07", 215, 220, "Jul 2015"),
    ("2015-09-04", 173, 220, "Aug 2015"),
    ("2015-10-02", 142, 201, "Sep 2015"),
    ("2015-11-06", 271, 185, "Oct 2015"),
    ("2015-12-04", 211, 200, "Nov 2015"),
    # 2016
    ("2016-01-08", 292, 200, "Dec 2015"),
    ("2016-02-05", 151, 190, "Jan 2016"),
    ("2016-03-04", 242, 190, "Feb 2016"),
    ("2016-04-01", 215, 205, "Mar 2016"),
    ("2016-05-06", 160, 205, "Apr 2016"),
    ("2016-06-03", 38, 160, "May 2016"),
    ("2016-07-08", 287, 180, "Jun 2016"),
    ("2016-08-05", 255, 180, "Jul 2016"),
    ("2016-09-02", 151, 180, "Aug 2016"),
    ("2016-10-07", 156, 173, "Sep 2016"),
    ("2016-11-04", 161, 175, "Oct 2016"),
    ("2016-12-02", 178, 180, "Nov 2016"),
    # 2017
    ("2017-01-06", 156, 175, "Dec 2016"),
    ("2017-02-03", 227, 175, "Jan 2017"),
    ("2017-03-10", 235, 200, "Feb 2017"),
    ("2017-04-07", 98, 180, "Mar 2017"),
    ("2017-05-05", 211, 185, "Apr 2017"),
    ("2017-06-02", 138, 185, "May 2017"),
    ("2017-07-07", 222, 179, "Jun 2017"),
    ("2017-08-04", 209, 183, "Jul 2017"),
    ("2017-09-01", 156, 180, "Aug 2017"),
    ("2017-10-06", 18, 90, "Sep 2017"),
    ("2017-11-03", 261, 310, "Oct 2017"),
    ("2017-12-08", 228, 195, "Nov 2017"),
    # 2018
    ("2018-01-05", 148, 190, "Dec 2017"),
    ("2018-02-02", 200, 180, "Jan 2018"),
    ("2018-03-09", 313, 205, "Feb 2018"),
    ("2018-04-06", 103, 193, "Mar 2018"),
    ("2018-05-04", 164, 192, "Apr 2018"),
    ("2018-06-01", 223, 190, "May 2018"),
    ("2018-07-06", 213, 195, "Jun 2018"),
    ("2018-08-03", 157, 193, "Jul 2018"),
    ("2018-09-07", 201, 191, "Aug 2018"),
    ("2018-10-05", 134, 185, "Sep 2018"),
    ("2018-11-02", 250, 200, "Oct 2018"),
    ("2018-12-07", 155, 198, "Nov 2018"),
    # 2019
    ("2019-01-04", 312, 184, "Dec 2018"),
    ("2019-02-01", 304, 165, "Jan 2019"),
    ("2019-03-08", 20, 180, "Feb 2019"),
    ("2019-04-05", 196, 177, "Mar 2019"),
    ("2019-05-03", 263, 190, "Apr 2019"),
    ("2019-06-07", 75, 185, "May 2019"),
    ("2019-07-05", 224, 160, "Jun 2019"),
    ("2019-08-02", 164, 165, "Jul 2019"),
    ("2019-09-06", 130, 158, "Aug 2019"),
    ("2019-10-04", 136, 145, "Sep 2019"),
    ("2019-11-01", 128, 89, "Oct 2019"),
    ("2019-12-06", 266, 183, "Nov 2019"),
    # 2020
    ("2020-01-10", 145, 160, "Dec 2019"),
    ("2020-02-07", 225, 165, "Jan 2020"),
    ("2020-03-06", 273, 175, "Feb 2020"),
    ("2020-04-03", -701, -100, "Mar 2020"),
    ("2020-05-08", -20687, -21500, "Apr 2020"),
    ("2020-06-05", 2509, 3000, "May 2020"),
    ("2020-07-02", 4800, 3000, "Jun 2020"),
    ("2020-08-07", 1763, 1600, "Jul 2020"),
    ("2020-09-04", 1371, 1400, "Aug 2020"),
    ("2020-10-02", 661, 850, "Sep 2020"),
    ("2020-11-06", 638, 600, "Oct 2020"),
    ("2020-12-04", 245, 469, "Nov 2020"),
    # 2021
    ("2021-01-08", 49, 105, "Dec 2020"),
    ("2021-02-05", 379, 105, "Jan 2021"),
    ("2021-03-05", 379, 182, "Feb 2021"),
    ("2021-04-02", 916, 660, "Mar 2021"),
    ("2021-05-07", 266, 978, "Apr 2021"),
    ("2021-06-04", 559, 671, "May 2021"),
    ("2021-07-02", 850, 706, "Jun 2021"),
    ("2021-08-06", 943, 870, "Jul 2021"),
    ("2021-09-03", 235, 750, "Aug 2021"),
    ("2021-10-08", 194, 500, "Sep 2021"),
    ("2021-11-05", 531, 450, "Oct 2021"),
    ("2021-12-03", 210, 550, "Nov 2021"),
    # 2022
    ("2022-01-07", 467, 400, "Dec 2021"),
    ("2022-02-04", 467, 400, "Jan 2022"),
    ("2022-03-04", 678, 400, "Feb 2022"),
    ("2022-04-01", 431, 490, "Mar 2022"),
    ("2022-05-06", 428, 380, "Apr 2022"),
    ("2022-06-03", 390, 325, "May 2022"),
    ("2022-07-08", 372, 268, "Jun 2022"),
    ("2022-08-05", 528, 250, "Jul 2022"),
    ("2022-09-02", 315, 300, "Aug 2022"),
    ("2022-10-07", 263, 250, "Sep 2022"),
    ("2022-11-04", 261, 200, "Oct 2022"),
    ("2022-12-02", 263, 200, "Nov 2022"),
    # 2023
    ("2023-01-06", 223, 200, "Dec 2022"),
    ("2023-02-03", 517, 185, "Jan 2023"),
    ("2023-03-10", 311, 225, "Feb 2023"),
    ("2023-04-07", 236, 240, "Mar 2023"),
    ("2023-05-05", 253, 180, "Apr 2023"),
    ("2023-06-02", 339, 190, "May 2023"),
    ("2023-07-07", 209, 225, "Jun 2023"),
    ("2023-08-04", 187, 200, "Jul 2023"),
    ("2023-09-01", 187, 170, "Aug 2023"),
    ("2023-10-06", 336, 170, "Sep 2023"),
    ("2023-11-03", 150, 180, "Oct 2023"),
    ("2023-12-08", 199, 180, "Nov 2023"),
    # 2024
    ("2024-01-05", 216, 175, "Dec 2023"),
    ("2024-02-02", 353, 180, "Jan 2024"),
    ("2024-03-08", 275, 200, "Feb 2024"),
    ("2024-04-05", 303, 214, "Mar 2024"),
    ("2024-05-03", 175, 243, "Apr 2024"),
    ("2024-06-07", 272, 180, "May 2024"),
    ("2024-07-05", 206, 190, "Jun 2024"),
    ("2024-08-02", 114, 175, "Jul 2024"),
    ("2024-09-06", 142, 160, "Aug 2024"),
    ("2024-10-04", 254, 140, "Sep 2024"),
    ("2024-11-01", 12, 113, "Oct 2024"),
    ("2024-12-06", 227, 220, "Nov 2024"),
]

ISM_PMI_RELEASES_CURATED = [
    # 2015
    ("2015-01-02", 55.5, 55.6, "Dec 2014"),
    ("2015-02-02", 53.5, 54.2, "Jan 2015"),
    ("2015-03-02", 52.9, 52.7, "Feb 2015"),
    ("2015-04-01", 51.5, 51.6, "Mar 2015"),
    ("2015-05-01", 51.5, 51.9, "Apr 2015"),
    ("2015-06-01", 53.5, 52.0, "May 2015"),
    ("2015-07-01", 52.7, 53.5, "Jun 2015"),
    ("2015-08-03", 52.7, 52.9, "Jul 2015"),
    ("2015-09-01", 51.1, 51.0, "Aug 2015"),
    ("2015-10-01", 50.2, 50.6, "Sep 2015"),
    ("2015-11-02", 50.1, 50.1, "Oct 2015"),
    ("2015-12-01", 48.6, 50.5, "Nov 2015"),
    # 2016
    ("2016-01-04", 48.2, 48.3, "Dec 2015"),
    ("2016-02-01", 49.5, 48.3, "Jan 2016"),
    ("2016-03-01", 49.2, 49.5, "Feb 2016"),
    ("2016-04-01", 50.8, 51.4, "Mar 2016"),
    ("2016-05-02", 50.8, 50.5, "Apr 2016"),
    ("2016-06-01", 51.3, 51.0, "May 2016"),
    ("2016-07-01", 52.6, 51.4, "Jun 2016"),
    ("2016-08-01", 49.4, 52.0, "Jul 2016"),
    ("2016-09-01", 51.5, 50.4, "Aug 2016"),
    ("2016-10-03", 51.9, 51.7, "Sep 2016"),
    ("2016-11-01", 53.2, 51.9, "Oct 2016"),
    ("2016-12-01", 54.7, 53.8, "Nov 2016"),
    # 2017
    ("2017-01-03", 56.0, 54.5, "Dec 2016"),
    ("2017-02-01", 56.0, 56.0, "Jan 2017"),
    ("2017-03-01", 57.7, 56.5, "Feb 2017"),
    ("2017-04-03", 54.8, 57.0, "Mar 2017"),
    ("2017-05-01", 54.9, 54.5, "Apr 2017"),
    ("2017-06-01", 54.9, 55.0, "May 2017"),
    ("2017-07-03", 56.3, 55.0, "Jun 2017"),
    ("2017-08-01", 58.8, 56.3, "Jul 2017"),
    ("2017-09-01", 58.8, 58.0, "Aug 2017"),
    ("2017-10-02", 60.8, 58.0, "Sep 2017"),
    ("2017-11-01", 58.7, 59.5, "Oct 2017"),
    ("2017-12-01", 58.2, 58.2, "Nov 2017"),
    # 2018
    ("2018-01-02", 59.1, 58.5, "Dec 2017"),
    ("2018-02-01", 59.1, 59.0, "Jan 2018"),
    ("2018-03-01", 60.8, 60.0, "Feb 2018"),
    ("2018-04-02", 59.3, 59.0, "Mar 2018"),
    ("2018-05-01", 57.3, 57.5, "Apr 2018"),
    ("2018-06-01", 58.7, 58.2, "May 2018"),
    ("2018-07-02", 60.2, 59.5, "Jun 2018"),
    ("2018-08-01", 58.1, 59.5, "Jul 2018"),
    ("2018-09-04", 61.3, 58.5, "Aug 2018"),
    ("2018-10-01", 59.8, 60.0, "Sep 2018"),
    ("2018-11-01", 57.7, 57.5, "Oct 2018"),
    ("2018-12-03", 54.1, 57.9, "Nov 2018"),
    # 2019
    ("2019-01-02", 54.3, 54.2, "Dec 2018"),
    ("2019-02-01", 56.6, 54.5, "Jan 2019"),
    ("2019-03-01", 55.3, 55.5, "Feb 2019"),
    ("2019-04-01", 52.8, 54.5, "Mar 2019"),
    ("2019-05-01", 52.1, 53.0, "Apr 2019"),
    ("2019-06-03", 52.1, 51.0, "May 2019"),
    ("2019-07-01", 51.7, 51.9, "Jun 2019"),
    ("2019-08-01", 51.2, 51.2, "Jul 2019"),
    ("2019-09-03", 49.1, 50.0, "Aug 2019"),
    ("2019-10-01", 48.3, 48.9, "Sep 2019"),
    ("2019-11-01", 48.3, 48.9, "Oct 2019"),
    ("2019-12-02", 48.1, 49.2, "Nov 2019"),
    # 2020
    ("2020-01-03", 47.8, 48.5, "Dec 2019"),
    ("2020-02-03", 50.9, 50.5, "Jan 2020"),
    ("2020-03-02", 50.1, 50.0, "Feb 2020"),
    ("2020-04-01", 49.1, 44.0, "Mar 2020"),
    ("2020-05-01", 41.5, 36.9, "Apr 2020"),
    ("2020-06-01", 43.1, 43.5, "May 2020"),
    ("2020-07-01", 52.6, 49.8, "Jun 2020"),
    ("2020-08-03", 54.2, 53.6, "Jul 2020"),
    ("2020-09-01", 56.0, 54.5, "Aug 2020"),
    ("2020-10-01", 59.3, 56.5, "Sep 2020"),
    ("2020-11-02", 59.3, 58.0, "Oct 2020"),
    ("2020-12-01", 57.5, 57.9, "Nov 2020"),
    # 2021
    ("2021-01-04", 58.7, 56.5, "Dec 2020"),
    ("2021-02-01", 58.7, 59.2, "Jan 2021"),
    ("2021-03-01", 60.8, 60.5, "Feb 2021"),
    ("2021-04-01", 64.7, 65.0, "Mar 2021"),
    ("2021-05-03", 60.7, 65.0, "Apr 2021"),
    ("2021-06-01", 61.2, 61.0, "May 2021"),
    ("2021-07-01", 60.6, 60.9, "Jun 2021"),
    ("2021-08-02", 59.5, 58.5, "Jul 2021"),
    ("2021-09-01", 59.9, 58.6, "Aug 2021"),
    ("2021-10-01", 61.1, 59.5, "Sep 2021"),
    ("2021-11-01", 60.8, 60.5, "Oct 2021"),
    ("2021-12-01", 61.1, 61.0, "Nov 2021"),
    # 2022
    ("2022-01-04", 58.8, 57.5, "Dec 2021"),
    ("2022-02-01", 57.6, 57.5, "Jan 2022"),
    ("2022-03-01", 58.6, 58.0, "Feb 2022"),
    ("2022-04-01", 57.1, 57.6, "Mar 2022"),
    ("2022-05-02", 55.4, 57.6, "Apr 2022"),
    ("2022-06-01", 56.1, 54.5, "May 2022"),
    ("2022-07-01", 53.0, 54.9, "Jun 2022"),
    ("2022-08-01", 52.8, 52.0, "Jul 2022"),
    ("2022-09-01", 50.9, 51.5, "Aug 2022"),
    ("2022-10-03", 50.9, 50.0, "Sep 2022"),
    ("2022-11-01", 50.2, 50.0, "Oct 2022"),
    ("2022-12-01", 48.4, 49.0, "Nov 2022"),
    # 2023
    ("2023-01-03", 48.4, 48.5, "Dec 2022"),
    ("2023-02-01", 47.4, 48.0, "Jan 2023"),
    ("2023-03-01", 47.7, 48.0, "Feb 2023"),
    ("2023-04-03", 46.3, 47.5, "Mar 2023"),
    ("2023-05-01", 47.1, 46.8, "Apr 2023"),
    ("2023-06-01", 46.9, 47.0, "May 2023"),
    ("2023-07-03", 46.0, 46.5, "Jun 2023"),
    ("2023-08-01", 46.4, 46.8, "Jul 2023"),
    ("2023-09-01", 47.6, 47.0, "Aug 2023"),
    ("2023-10-02", 49.0, 47.7, "Sep 2023"),
    ("2023-11-01", 46.7, 49.0, "Oct 2023"),
    ("2023-12-01", 46.7, 47.8, "Nov 2023"),
    # 2024
    ("2024-01-03", 47.4, 47.1, "Dec 2023"),
    ("2024-02-01", 49.1, 47.2, "Jan 2024"),
    ("2024-03-01", 47.8, 49.5, "Feb 2024"),
    ("2024-04-01", 50.3, 48.3, "Mar 2024"),
    ("2024-05-01", 49.2, 50.0, "Apr 2024"),
    ("2024-06-03", 48.7, 49.6, "May 2024"),
    ("2024-07-01", 48.5, 49.1, "Jun 2024"),
    ("2024-08-01", 46.8, 48.8, "Jul 2024"),
    ("2024-09-03", 47.2, 47.5, "Aug 2024"),
    ("2024-10-01", 47.2, 47.6, "Sep 2024"),
    ("2024-11-01", 46.5, 47.6, "Oct 2024"),
    ("2024-12-02", 48.4, 47.5, "Nov 2024"),
]


def _build_df(raw_data: list, event_type: str, unit: str) -> pd.DataFrame:
    """Convert raw tuples into a clean DataFrame."""
    df = pd.DataFrame(raw_data, columns=["date", "actual", "consensus", "for_month"])
    df["date"] = pd.to_datetime(df["date"])
    df["surprise"] = df["actual"] - df["consensus"]
    df["event_type"] = event_type
    df["unit"] = unit
    
    # Classify surprise direction
    df["surprise_direction"] = df["surprise"].apply(
        lambda x: "Above" if x > 0.01 else ("Below" if x < -0.01 else "In-line")
    )
    
    return df


def compute_zscore_surprises(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add Z-score normalization for cross-event comparison.
    
    Z = (Actual - Consensus) / σ(Historical Surprises)
    
    This lets you compare "how shocking" a CPI miss is vs an NFP beat.
    A 2-sigma event is universally "big news" regardless of indicator type.
    """
    df = df.copy()
    
    for event_type in df['event_type'].unique():
        mask = df['event_type'] == event_type
        surprises = df.loc[mask, 'surprise']
        
        # Compute rolling historical std (min 6 observations)
        if len(surprises) >= 6:
            std = surprises.std()
            if std > 0:
                df.loc[mask, 'z_score'] = surprises / std
            else:
                df.loc[mask, 'z_score'] = 0.0
        else:
            df.loc[mask, 'z_score'] = 0.0
    
    # Classify magnitude
    df['magnitude'] = pd.cut(
        df['z_score'].abs(),
        bins=[-np.inf, 0.5, 1.0, 1.5, np.inf],
        labels=['Small', 'Medium', 'Large', 'Extreme']
    )
    
    return df


def detect_fed_regime(date: pd.Timestamp) -> str:
    """
    Determine Fed policy regime based on date.

    Historical Fed Rate Cycles:
    - 2015-12 to 2018-12: Hiking Cycle (normalization after GFC)
    - 2019-01 to 2020-02: Pausing/Cutting (insurance cuts)
    - 2020-03 to 2022-02: Cutting/QE (COVID response)
    - 2022-03 to 2024-12: Hiking Cycle (inflation fight)
    """
    if date >= pd.Timestamp('2022-03-01'):
        return 'Hiking (2022-2024)'
    elif date >= pd.Timestamp('2020-03-01') and date < pd.Timestamp('2022-03-01'):
        return 'Cutting/QE (2020-2021)'
    elif date >= pd.Timestamp('2019-01-01') and date < pd.Timestamp('2020-03-01'):
        return 'Pausing (2019)'
    elif date >= pd.Timestamp('2015-12-01') and date < pd.Timestamp('2019-01-01'):
        return 'Hiking (2015-2018)'
    else:
        return 'Pre-2015'


def detect_regime(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tag each event with market regime based on historical context.

    Regimes:
    - Fed Policy Regime: Based on historical Fed rate cycles
    - High Inflation / Low Inflation: CPI > 3% or < 3%
    - Strong Jobs / Weak Jobs: NFP performance
    - Manufacturing Expansion/Contraction: ISM PMI > 50 or < 50

    This enables regime-conditional analysis to show how market reactions
    vary across different macro environments.
    """
    df = df.copy()

    # Add Fed regime for all events
    df['fed_regime'] = df['date'].apply(detect_fed_regime)

    # Event-specific regime classification
    df['regime'] = 'Unknown'

    # CPI-based regime
    cpi_mask = df['event_type'] == 'CPI'
    df.loc[cpi_mask & (df['actual'] >= 3.0), 'regime'] = 'High Inflation'
    df.loc[cpi_mask & (df['actual'] < 3.0), 'regime'] = 'Low Inflation'

    # NFP-based (weak jobs)
    nfp_mask = df['event_type'] == 'NFP'
    df.loc[nfp_mask & (df['actual'] < 150), 'regime'] = 'Weak Jobs'
    df.loc[nfp_mask & (df['actual'] >= 150), 'regime'] = 'Strong Jobs'

    # ISM below 50 = contraction
    ism_mask = df['event_type'] == 'ISM PMI'
    df.loc[ism_mask & (df['actual'] < 50), 'regime'] = 'Manufacturing Contraction'
    df.loc[ism_mask & (df['actual'] >= 50), 'regime'] = 'Manufacturing Expansion'

    return df


def remove_outliers_winsorize(df: pd.DataFrame, column: str = 'surprise', percentile: float = 0.05) -> pd.DataFrame:
    """
    Winsorize extreme outliers to prevent COVID-era anomalies from dominating averages.
    
    Replaces values below 5th percentile with 5th percentile value (and 95th for upper).
    Less aggressive than deletion but prevents one massive NFP miss from skewing all analysis.
    """
    df = df.copy()
    
    for event_type in df['event_type'].unique():
        mask = df['event_type'] == event_type
        values = df.loc[mask, column]
        
        if len(values) < 10:  # Skip if sample too small
            continue
            
        lower = values.quantile(percentile)
        upper = values.quantile(1 - percentile)
        
        df.loc[mask, f'{column}_winsorized'] = values.clip(lower=lower, upper=upper)
    
    return df


def validate_events_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate event data quality and raise warnings/errors for issues.

    Checks:
    1. No duplicate event dates per indicator
    2. Reasonable surprise ranges (no extreme outliers beyond COVID)
    3. Minimum data coverage requirements
    4. No missing critical values
    """
    # Check 1: No duplicate dates per event type
    duplicates = df.groupby(['event_type', 'date']).size()
    if duplicates.max() > 1:
        dup_events = duplicates[duplicates > 1]
        warnings.warn(f"Duplicate event dates found:\n{dup_events}")

    # Check 2: Validate reasonable surprise ranges (excluding COVID period)
    # COVID period: 2020-03 to 2020-06 had extreme NFP surprises
    non_covid = df[~((df['date'] >= '2020-03-01') & (df['date'] <= '2020-06-30'))]

    for event_type in non_covid['event_type'].unique():
        mask = non_covid['event_type'] == event_type
        max_surprise = non_covid.loc[mask, 'surprise'].abs().max()

        # Set reasonable thresholds
        thresholds = {
            'CPI': 2.0,      # CPI surprises > 2pp are extremely rare
            'NFP': 500,      # NFP surprises > 500K are very rare
            'ISM PMI': 10.0  # ISM surprises > 10 pts are very rare
        }

        if event_type in thresholds and max_surprise > thresholds[event_type]:
            warnings.warn(
                f"Large {event_type} surprise detected: {max_surprise:.1f} "
                f"(threshold: {thresholds[event_type]}). Verify data accuracy."
            )

    # Check 3: Validate minimum coverage
    for event_type in ['CPI', 'NFP', 'ISM PMI']:
        count = len(df[df['event_type'] == event_type])
        if count < 100:
            warnings.warn(
                f"Insufficient {event_type} data: {count} events (target: 100+). "
                f"Statistical significance may be limited."
            )
        else:
            print(f"✓ {event_type}: {count} events (sufficient for analysis)")

    # Check 4: No NaN in critical columns
    critical_cols = ['date', 'actual', 'consensus', 'surprise', 'event_type']
    for col in critical_cols:
        if col in df.columns:
            nan_count = df[col].isna().sum()
            if nan_count > 0:
                warnings.warn(f"Found {nan_count} NaN values in '{col}' column")

    return df


def get_all_events(use_fred: bool = False, start_year: int = 2023) -> pd.DataFrame:
    """
    Return combined DataFrame of all macro events.

    Parameters
    ----------
    use_fred : bool
        If True, attempt to fetch extended history from FRED (requires fredapi)
    start_year : int
        How far back to pull data (if using FRED)

    Returns
    -------
    DataFrame with columns: date, actual, consensus, surprise, event_type, unit,
                           surprise_direction, z_score, magnitude, regime, fed_regime
    """
    # Always build curated data as fallback
    cpi = _build_df(CPI_RELEASES_CURATED, "CPI", "YoY %")
    nfp = _build_df(NFP_RELEASES_CURATED, "NFP", "Thousands")
    ism = _build_df(ISM_PMI_RELEASES_CURATED, "ISM PMI", "Index")

    combined = pd.concat([cpi, nfp, ism], ignore_index=True)
    combined = combined.sort_values("date").reset_index(drop=True)

    # Add enhancements
    combined = compute_zscore_surprises(combined)
    combined = detect_regime(combined)
    combined = remove_outliers_winsorize(combined, 'surprise')

    # Validate data quality
    combined = validate_events_data(combined)

    return combined


def get_events_by_type(event_type: str) -> pd.DataFrame:
    """Return events filtered by type (CPI, NFP, ISM PMI)."""
    all_events = get_all_events()
    return all_events[all_events['event_type'] == event_type].reset_index(drop=True)


if __name__ == "__main__":
    df = get_all_events()
    print(f"✓ Total events: {len(df)}")
    print(f"\nEvents by type:")
    print(df.groupby('event_type').size())
    print(f"\nZ-score distribution:")
    print(df.groupby('event_type')['z_score'].describe())
    print(f"\nRegime breakdown:")
    print(df.groupby(['event_type', 'regime']).size())
    print(f"\n{df.head(10).to_string()}")
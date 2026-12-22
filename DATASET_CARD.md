# Dataset card

## Identity and provenance

- **Name:** Default of Credit Card Clients
- **Repository:** UCI Machine Learning Repository
- **UCI dataset ID:** 350
- **Creator:** I-Cheng Yeh
- **Citation:** Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H.
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0). Attribution is required; indicate modifications.
- **Official source:** https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

## Dataset facts reported by UCI

UCI describes 30,000 instances and 23 features, with a binary default-payment target. The dataset concerns credit-card clients in Taiwan and historical repayment/billing information from 2005. UCI reports no missing values.

## Target

`default.payment.next.month`: 0 = no default, 1 = default.

## Important caveats

- This is historical data from a specific population and period; it is not representative of all current borrowers or geographies.
- Some encoded values in education, marital-status and repayment-status variables may be undocumented or require domain review. Preserve raw values initially and document any recoding.
- Demographic variables can raise fairness and legal concerns. This portfolio project must not be used to make real lending decisions.
- The project may derive aggregate features from the original columns. Any such transformations must be documented and must not use target or future information.

## Acquisition

The project downloader uses the official UCI dataset API (`ucimlrepo`, dataset ID 350) and records a local metadata file. Do not substitute third-party mirrors or fabricated observations.
